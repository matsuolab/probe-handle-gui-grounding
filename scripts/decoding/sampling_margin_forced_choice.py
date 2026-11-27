"""Output-side tests: sampling, sequence log-probability margins, and forced choice.

Three cells that use no probe and no hidden states (no hooks, no routing bundle):

    bestofn      draw n generations per task by sampling from the model's own
                 predictive distribution (default n=8, temperature 1.0, top-p 0.95;
                 VLM_GS_BESTOFN_N / _TEMP / _TOP_P) and record every parsed click.
    margin       teacher-forced sequence log-probability of the canonical rendering
                 of the target coordinate minus that of the canonical rendering of
                 the parsed generated point (not the raw output string).
    forcedchoice four-way discrimination: the same crop and instruction with four
                 lettered candidate points listed as coordinates (the target, the
                 generated point when it parsed and missed, and random
                 distractors); chance is 0.25.

The failure set is that of the collection run, re-derived from its stored
generation error at 3/24. Reads the collection npz written by
scripts/collection/collect_states_and_probe.py.

Environment: VLM_GS_MODEL_ID / VLM_GS_TAG / VLM_GS_COORD_MODE / VLM_GS_MODEL_KIND as
in the collection script; VLM_GS_SEED (sampling and distractor seed, default 0);
VLM_GS_LIMIT (smoke test on the first N samples; the cell files and --aggregate then
use names ending in _limit{N}).

Usage:
    uv run python scripts/decoding/sampling_margin_forced_choice.py cuda:0 bestofn margin forcedchoice
    uv run python scripts/decoding/sampling_margin_forced_choice.py cuda:0 --aggregate
Output: <RESULTS_DIR>/artifacts/probe/behavioral_triangulation_{TAG}_{cell}[_limit{N}].json
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from probe_handle import model_registry as registry

# --- paths / env ---
from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "probe"

BASE_MODEL_ID = os.environ.get("VLM_GS_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
TAG = os.environ.get("VLM_GS_TAG", "qwen25vl_base")
COORD_MODE = os.environ.get("VLM_GS_COORD_MODE", "point")  # point | bbox (OS-Atlas)
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID
MAX_NEW_TOKENS = registry.max_new_tokens(64)

BESTOFN_N = int(os.environ.get("VLM_GS_BESTOFN_N", "8"))
BESTOFN_TEMP = float(os.environ.get("VLM_GS_BESTOFN_TEMP", "1.0"))
BESTOFN_TOP_P = float(os.environ.get("VLM_GS_BESTOFN_TOP_P", "0.95"))
FC_N_OPTIONS = 4
FC_MIN_SEP = 2 * OK_THRESHOLD  # distractors at least this far from GT
SEED = int(os.environ.get("VLM_GS_SEED", "0"))
# a truncated test run (VLM_GS_LIMIT) writes and reads files of its own
LIMIT_SFX = (
    f"_limit{os.environ['VLM_GS_LIMIT']}" if int(os.environ.get("VLM_GS_LIMIT", "0")) > 0 else ""
)

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")
LETTER_RE = re.compile(r"\b([ABCD])\b")


# --------------------------------------------------------------------------
# data prep
# --------------------------------------------------------------------------
def load_action_lookup() -> dict[str, str]:
    """Map AgentNet task_id -> first-action text."""
    lookup: dict[str, str] = {}
    with TRAJ_FILE.open() as fh:
        for line in fh:
            row = json.loads(line)
            traj = row.get("traj") or []
            if not traj:
                continue
            action = (traj[0].get("value", {}) or {}).get("action") or ""
            if action:
                lookup[row["task_id"]] = action
    return lookup


def click_aware_crop(img: Image.Image, xn: float, yn: float) -> tuple[Image.Image, float, float]:
    """Square crop centred on (xn, yn)."""
    w, h = img.size
    if w == h:
        return img, xn, yn
    side = min(w, h)
    tx, ty = xn * w, yn * h
    x0 = max(0.0, min(float(w - side), tx - side / 2.0))
    y0 = max(0.0, min(float(h - side), ty - side / 2.0))
    return (
        img.crop((int(x0), int(y0), int(x0) + side, int(y0) + side)),
        (tx - x0) / side,
        (ty - y0) / side,
    )


def build_prompt(action: str) -> str:
    """Grounding prompt — point (Qwen), bbox (OS-Atlas), or Molmo2 XML."""
    if COORD_MODE == "xmlpoint":
        return registry.prompt_xmlpoint(action)
    if COORD_MODE == "bbox":
        return (
            "In this UI screenshot, what is the position of the element "
            f'corresponding to the command "{action}" (with bbox)?'
        )
    return (
        "Look at this UI screenshot. Find the element described below and "
        "output ONLY the click coordinates as a single point (x, y), where x "
        "and y are integers from 0 to 1000 normalised to the image. Do not "
        "include any other text. Example output: (354, 678)\n\n"
        f"Target element: {action}"
    )


def parse_xy(text: str) -> tuple[float, float] | None:
    """Parse the click point — point '(x,y)', bbox centre, or XML point."""
    if COORD_MODE == "xmlpoint":
        return registry.parse_xmlpoint(text)
    if COORD_MODE == "bbox":
        m = BBOX_RE.search(text)
        if not m:
            return None
        x1, y1, x2, y2 = (int(v) for v in m.groups())
        return (x1 + x2) / 2000.0, (y1 + y2) / 2000.0
    m = POINT_RE.search(text)
    if not m:
        return None
    return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0


def coord_str(xy: list[float]) -> str:
    """Format a coordinate as a string (point, bbox, or XML point)."""
    x = round(min(1.0, max(0.0, xy[0])) * 1000)
    y = round(min(1.0, max(0.0, xy[1])) * 1000)
    if COORD_MODE == "xmlpoint":
        return registry.coord_str_xmlpoint(x, y)
    if COORD_MODE == "bbox":
        return (
            "<|object_ref_start|>target<|object_ref_end|>"
            f"<|box_start|>({x},{y}),({x},{y})<|box_end|>"
        )
    return f"({x}, {y})"


def load_eval_set() -> list[dict[str, Any]]:
    """Collection rows resolved to images/actions, with baseline ok."""
    cands = sorted(OUT_DIR.glob(f"failure_conditional_probe_{TAG}_centered_n*.npz"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    if not cands:
        raise SystemExit(f"no collection npz under {OUT_DIR}")
    npz = cands[-1]
    print(f"loading collection: {npz}", flush=True)
    d = np.load(npz, allow_pickle=True)
    rows = [dict(r) for r in d["rows"]]

    actions = load_action_lookup()
    by_id: dict[str, dict[str, Any]] = {}
    for line in AGENTNET_SAMPLES.read_text().splitlines():
        r = json.loads(line)
        by_id.setdefault(r["task_id"], r)

    eval_set: list[dict[str, Any]] = []
    for row in rows:
        tid = row["task_id"]
        rec = by_id.get(tid)
        act = actions.get(tid)
        if rec is None or not act:
            raise SystemExit(f"cannot re-resolve task_id {tid}")
        eval_set.append(
            {
                "task_id": tid,
                "image": rec["image"],
                "click_xy_norm": rec["click_xy_norm"],
                "action": act,
                "xy_true": [float(v) for v in row["xy_true"]],
                # re-derive the failure flag from the stored error at the current
                # OK_THRESHOLD instead of using the npz `ok` flag.
                "baseline_ok": bool(
                    np.isfinite(float(row.get("err_gen", float("nan"))))
                    and float(row["err_gen"]) <= OK_THRESHOLD
                ),
                "gen_parsed": row["gen_parsed"],
            }
        )
    n_fail = sum(1 for s in eval_set if not s["baseline_ok"])
    print(f"resolved {len(eval_set)} samples, failures={n_fail}", flush=True)
    return eval_set


def build_inputs(processor: Any, sample: dict[str, Any], prompt: str, device: str) -> Any:
    """Chat-template inputs for the sample's cropped image + a prompt."""
    img = Image.open(AGENTNET_IMG_DIR / sample["image"]).convert("RGB")
    xn, yn = sample["click_xy_norm"]
    cropped, _, _ = click_aware_crop(img, xn, yn)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": cropped},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[cropped], return_tensors="pt", padding=True).to(device)


# --------------------------------------------------------------------------
# cells
# --------------------------------------------------------------------------
def run_bestofn(eval_set: list[dict[str, Any]], model: Any, processor: Any, device: str) -> None:
    print(f"\n=== cell 'bestofn' (n={BESTOFN_N}, T={BESTOFN_TEMP}) ===", flush=True)
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(eval_set):
        inputs = build_inputs(processor, s, build_prompt(s["action"]), device)
        torch.manual_seed(SEED * 100003 + i)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=BESTOFN_TEMP,
                top_p=BESTOFN_TOP_P,
                num_return_sequences=BESTOFN_N,
            )
        plen = inputs["input_ids"].shape[1]
        parsed = [
            parse_xy(processor.tokenizer.decode(out[j, plen:], skip_special_tokens=True))
            for j in range(out.shape[0])
        ]
        errs = [
            float(np.linalg.norm(np.array(p) - np.array(s["xy_true"]))) if p else float("nan")
            for p in parsed
        ]
        hits = [e <= OK_THRESHOLD for e in errs if not np.isnan(e)]
        uniq = {(round(p[0], 3), round(p[1], 3)) for p in parsed if p}
        rows.append(
            {
                "idx": i,
                "task_id": s["task_id"],
                "baseline_ok": s["baseline_ok"],
                "n_parsed": sum(1 for p in parsed if p),
                "n_unique": len(uniq),
                "any_hit": bool(any(hits)),
                "hit_frac": float(np.mean(hits)) if hits else 0.0,
                "best_err": float(np.nanmin(errs)) if not all(np.isnan(errs)) else None,
                "samples": [list(p) if p else None for p in parsed],
            }
        )
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(eval_set)} in {time.time() - t0:.0f}s", flush=True)

    fail = [r for r in rows if not r["baseline_ok"]]
    ok = [r for r in rows if r["baseline_ok"]]
    cell = {
        "spec": "bestofn",
        "n_samples": BESTOFN_N,
        "temperature": BESTOFN_TEMP,
        "top_p": BESTOFN_TOP_P,
        "n": len(rows),
        "n_fail": len(fail),
        "recovery_at_n_fail": float(np.mean([r["any_hit"] for r in fail])),
        "hit_frac_fail_mean": float(np.mean([r["hit_frac"] for r in fail])),
        "retain_at_n_ok": float(np.mean([r["any_hit"] for r in ok])),
        "hit_frac_ok_mean": float(np.mean([r["hit_frac"] for r in ok])),
        "n_unique_fail_median": float(np.median([r["n_unique"] for r in fail])),
        "best_err_fail_median": float(
            np.median([r["best_err"] for r in fail if r["best_err"] is not None])
        ),
        "per_sample": rows,
    }
    out_path = OUT_DIR / f"behavioral_triangulation_{TAG}_bestofn{LIMIT_SFX}.json"
    out_path.write_text(json.dumps(cell, indent=2))
    print(
        f"bestofn done in {time.time() - t0:.0f}s: recovery@{BESTOFN_N}(fail)="
        f"{cell['recovery_at_n_fail']:.3f} hit_frac(fail)={cell['hit_frac_fail_mean']:.3f} "
        f"retain@{BESTOFN_N}(ok)={cell['retain_at_n_ok']:.3f} -> {out_path}",
        flush=True,
    )


def tf_logprob(
    model: Any, processor: Any, sample: dict[str, Any], target_str: str, device: str
) -> tuple[float, int]:
    """Teacher-forced total log-prob of `target_str` after the prompt."""
    inputs = build_inputs(processor, sample, build_prompt(sample["action"]), device)
    target_ids = processor.tokenizer(target_str, return_tensors="pt", add_special_tokens=False)[
        "input_ids"
    ].to(device)
    input_ids = torch.cat([inputs["input_ids"], target_ids], dim=1)
    full = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }
    # vision keys are model-specific (Qwen: pixel_values/image_grid_thw;
    # Molmo2: pixel_values/image_* ) — pass through everything else as-is.
    # Per-token keys (Molmo2 token_type_ids) are padded to the extended length.
    extra_len = int(target_ids.shape[1])
    for key, val in inputs.items():
        if key not in ("input_ids", "attention_mask"):
            full[key] = registry.extend_tf_key(key, val, extra_len)
    p_len = int(inputs["input_ids"].shape[1])
    f_len = int(input_ids.shape[1])
    with torch.no_grad():
        out = model(**full, use_cache=False)
    logits = out.logits[0, p_len - 1 : f_len - 1, :].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    tgt = input_ids[0, p_len:f_len]
    lp = float(logprobs[torch.arange(len(tgt)), tgt].sum())
    return lp, len(tgt)


def _opt(v: float | None, digits: int) -> str:
    """A statistic, or 'n/a' when its group is empty."""
    return "n/a" if v is None else f"{v:.{digits}f}"


def run_margin(eval_set: list[dict[str, Any]], model: Any, processor: Any, device: str) -> None:
    print("\n=== cell 'margin' (TF logprob GT vs emitted) ===", flush=True)
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(eval_set):
        if s["gen_parsed"] is None:
            continue
        lp_true, n_true = tf_logprob(model, processor, s, coord_str(s["xy_true"]), device)
        lp_emit, n_emit = tf_logprob(
            model, processor, s, coord_str([float(v) for v in s["gen_parsed"]]), device
        )
        rows.append(
            {
                "idx": i,
                "task_id": s["task_id"],
                "baseline_ok": s["baseline_ok"],
                "lp_true": lp_true,
                "lp_emit": lp_emit,
                "n_tok_true": n_true,
                "n_tok_emit": n_emit,
                "margin": lp_true - lp_emit,
            }
        )
        if len(rows) % 100 == 0:
            print(f"  ... {len(rows)} in {time.time() - t0:.0f}s", flush=True)

    fail = [r for r in rows if not r["baseline_ok"]]
    ok = [r for r in rows if r["baseline_ok"]]
    m_fail = np.array([r["margin"] for r in fail])
    has_fail = len(m_fail) > 0  # a truncated run may hold no baseline failure: no statistics then
    cell = {
        "spec": "margin",
        "n": len(rows),
        "n_fail": len(fail),
        "margin_fail_median": float(np.median(m_fail)) if has_fail else None,
        "margin_fail_q": (
            [float(np.percentile(m_fail, q)) for q in (10, 25, 50, 75, 90)] if has_fail else None
        ),
        "frac_fail_margin_gt_m1": float((m_fail > -1.0).mean()) if has_fail else None,
        "frac_fail_margin_gt_m3": float((m_fail > -3.0).mean()) if has_fail else None,
        "frac_fail_gt_preferred": float((m_fail > 0).mean()) if has_fail else None,
        "margin_ok_median": float(np.median([r["margin"] for r in ok])) if ok else None,
        "per_sample": rows,
    }
    out_path = OUT_DIR / f"behavioral_triangulation_{TAG}_margin{LIMIT_SFX}.json"
    out_path.write_text(json.dumps(cell, indent=2))
    print(
        f"margin done in {time.time() - t0:.0f}s: median(fail)="
        f"{_opt(cell['margin_fail_median'], 2)} nats, "
        f"P(margin>-1)={_opt(cell['frac_fail_margin_gt_m1'], 3)}, "
        f"P(GT preferred)={_opt(cell['frac_fail_gt_preferred'], 3)} -> {out_path}",
        flush=True,
    )


def fc_prompt(action: str, options: list[list[float]]) -> str:
    """Forced-choice prompt: lettered candidate points, answer with a letter."""
    letters = "ABCD"
    opts = "\n".join(
        f"{letters[j]}: ({round(o[0] * 1000)}, {round(o[1] * 1000)})" for j, o in enumerate(options)
    )
    return (
        "Look at this UI screenshot. Exactly one of the following points "
        f'(x, y integers 0-1000) is the location of: "{action}".\n'
        f"{opts}\n"
        "Answer with ONLY the letter of the correct option."
    )


def run_forcedchoice(
    eval_set: list[dict[str, Any]], model: Any, processor: Any, device: str
) -> None:
    print("\n=== cell 'forcedchoice' (4-way discrimination) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(SEED + 51)
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(eval_set):
        xy_t = np.array(s["xy_true"])
        options: list[list[float]] = [list(map(float, xy_t))]
        # the generated point as a hard distractor (failures only)
        if (
            s["gen_parsed"] is not None
            and float(np.linalg.norm(np.array(s["gen_parsed"]) - xy_t)) > OK_THRESHOLD
        ):
            options.append([float(v) for v in s["gen_parsed"]])
        while len(options) < FC_N_OPTIONS:
            cand = rng.uniform(0.05, 0.95, size=2)
            if all(np.linalg.norm(cand - np.array(o)) >= FC_MIN_SEP for o in options):
                options.append([float(cand[0]), float(cand[1])])
        order = rng.permutation(len(options))
        options = [options[j] for j in order]
        correct_letter = "ABCD"[int(np.where(order == 0)[0][0])]

        inputs = build_inputs(processor, s, fc_prompt(s["action"], options), device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        ans = processor.tokenizer.decode(
            out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        m = LETTER_RE.search(ans.strip().upper())
        choice = m.group(1) if m else None
        emit_letter = None
        if s["gen_parsed"] is not None and len(options) == FC_N_OPTIONS:
            for j, o in enumerate(options):
                if o == [float(v) for v in s["gen_parsed"]]:
                    emit_letter = "ABCD"[j]
        rows.append(
            {
                "idx": i,
                "task_id": s["task_id"],
                "baseline_ok": s["baseline_ok"],
                "options": options,
                "correct_letter": correct_letter,
                "emit_letter": emit_letter,
                "choice": choice,
                "answer_raw": ans[:40],
                "correct": choice == correct_letter,
                "chose_emitted": choice is not None and choice == emit_letter,
            }
        )
        if (i + 1) % 100 == 0:
            print(f"  ... {i + 1}/{len(eval_set)} in {time.time() - t0:.0f}s", flush=True)

    fail = [r for r in rows if not r["baseline_ok"]]
    ok = [r for r in rows if r["baseline_ok"]]
    ans_fail = [r for r in fail if r["choice"] is not None]
    cell = {
        "spec": "forcedchoice",
        "n": len(rows),
        "n_fail": len(fail),
        "answer_rate_fail": float(np.mean([r["choice"] is not None for r in fail])),
        "acc_fail": float(np.mean([r["correct"] for r in fail])),
        "acc_fail_answered": (
            float(np.mean([r["correct"] for r in ans_fail])) if ans_fail else None
        ),
        "chose_emitted_fail": float(np.mean([r["chose_emitted"] for r in fail])),
        "acc_ok": float(np.mean([r["correct"] for r in ok])),
        "chance": 1.0 / FC_N_OPTIONS,
        "per_sample": rows,
    }
    out_path = OUT_DIR / f"behavioral_triangulation_{TAG}_forcedchoice{LIMIT_SFX}.json"
    out_path.write_text(json.dumps(cell, indent=2))
    print(
        f"forcedchoice done in {time.time() - t0:.0f}s: acc(fail)={cell['acc_fail']:.3f} "
        f"(chance 0.25, answered {cell['answer_rate_fail']:.3f}) "
        f"chose_emitted={cell['chose_emitted_fail']:.3f} acc(ok)={cell['acc_ok']:.3f} "
        f"-> {out_path}",
        flush=True,
    )


def aggregate() -> None:
    print(f"=== behavioral triangulation summary ({TAG}) ===")
    for spec in ("bestofn", "margin", "forcedchoice"):
        p = OUT_DIR / f"behavioral_triangulation_{TAG}_{spec}{LIMIT_SFX}.json"
        if not p.exists():
            print(f"  {spec}: missing")
            continue
        c = json.loads(p.read_text())
        if spec == "bestofn":
            print(
                f"  bestofn:      recovery@{c['n_samples']}(fail)={c['recovery_at_n_fail']:.3f}"
                f"  hit_frac(fail)={c['hit_frac_fail_mean']:.3f}"
                f"  retain(ok)={c['retain_at_n_ok']:.3f}"
            )
        elif spec == "margin":
            print(
                f"  margin:       median(fail)={_opt(c['margin_fail_median'], 2)} nats"
                f"  P(>-1)={_opt(c['frac_fail_margin_gt_m1'], 3)}"
                f"  P(GT preferred)={_opt(c['frac_fail_gt_preferred'], 3)}"
            )
        else:
            print(
                f"  forcedchoice: acc(fail)={c['acc_fail']:.3f} (chance {c['chance']:.2f})"
                f"  chose_emitted={c['chose_emitted_fail']:.3f}  acc(ok)={c['acc_ok']:.3f}"
            )


# --------------------------------------------------------------------------
def main() -> None:
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if "--aggregate" in args:
        aggregate()
        return

    device = args[0]
    cells = args[1:]
    if not cells:
        raise SystemExit("no cells specified")

    eval_set = load_eval_set()
    limit = int(os.environ.get("VLM_GS_LIMIT", "0"))
    if limit > 0:
        eval_set = eval_set[:limit]
        print(f"VLM_GS_LIMIT={limit} — truncated eval_set to {len(eval_set)}", flush=True)

    print(f"loading {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, **registry.processor_pixel_kwargs(MIN_PIXELS, MAX_PIXELS)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        dtype=DTYPE,
        device_map=device,
        attn_implementation="sdpa",
        **registry.extra_model_kwargs(),
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    for spec in cells:
        if spec == "bestofn":
            run_bestofn(eval_set, model, processor, device)
        elif spec == "margin":
            run_margin(eval_set, model, processor, device)
        elif spec == "forcedchoice":
            run_forcedchoice(eval_set, model, processor, device)
        else:
            raise SystemExit(f"unknown cell: {spec}")
    print("\nall requested cells done.", flush=True)


if __name__ == "__main__":
    main()
