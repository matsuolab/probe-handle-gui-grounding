"""Greedy decoding with and without the repetition penalty, and beam search.

Reruns the generation of the collection run (same prompt, centred crop, eager
attention, token cap) under a chosen decoding and stores every returned sequence:

    text, parsed click, error to the target, the sum of the per-token transition
    scores (after the logits processors; log-softmax normalised under greedy), the
    length-normalised score beam search ranks by, and the generated length.

Decoding knobs (env):
    VLM_GS_BEAMS        1 = greedy, B > 1 = beam search with num_beams=B,
                        num_return_sequences=B, length_penalty=1.0,
                        early_stopping=True, no sampling.
    VLM_GS_REP_PENALTY  "native" (default) keeps the checkpoint's generation_config.
                        Qwen2.5-VL ships repetition_penalty=1.05, which lowers the
                        logit of every token already present in the prompt or the
                        output, coordinate digits included; OS-Atlas ships none.
                        A number such as 1.0 overrides it.
    Greedy applies the penalty to raw logits before the argmax; HF beam search applies
    it to log-probabilities. The 1.0 runs remove the difference.

With VLM_GS_BEAMS=1 the script also stores, at the position that predicts the first
coordinate token (pre-x; the first digit of x, or of x1 in the bbox format, in the
first parse-regex match) and at the position that predicts the first token of y (pre-y), the
log-probabilities of the ten digit tokens under the raw logits and under the
processed scores, plus the five most probable processed tokens. The sequence
log-prob under the raw logits is stored as `logp_sum_raw`.

Reading: the top sequence is what the decoding emits; an "any-beam" hit means a
target-hit sequence is among the B hypotheses this finite search returned. Beams
that differ only outside the coordinate span but parse to the same click count as
one distinct click. The failure labels of the collection run (its json) and of the
greedy rerun of scripts/collection/collect_preemission_states.py are copied into the
rows when those files are present. CPU analysis:
scripts/analysis/aggregate_records.py, section Q.

Usage:
    VLM_GS_TAG=qwen25vl_base VLM_GS_BEAMS=4 VLM_GS_REP_PENALTY=1.0 \
        uv run python scripts/decoding/greedy_beam_search.py 1000 cuda:0
    env VLM_GS_MODEL_ID / VLM_GS_TAG / VLM_GS_COORD_MODE (point | bbox) as in the collection
    script, VLM_GS_LIMIT (smoke test on the first N samples; adds _limit{N} to the file
    name; the greedy reference is then preemission_states_{TAG}_n{N}.json if present)
Output:
    <RESULTS_DIR>/artifacts/probe/beam_search_{TAG}_b{B}_rp{native|value}_n{N}.json
"""

from __future__ import annotations

import json
import math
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
from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "probe"

BASE_MODEL_ID = os.environ.get("VLM_GS_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
TAG = os.environ.get("VLM_GS_TAG", "qwen25vl_base")
COORD_MODE = os.environ.get("VLM_GS_COORD_MODE", "point")  # point | bbox (OS-Atlas)
N_BEAMS = int(os.environ.get("VLM_GS_BEAMS", "1"))
REP_PENALTY = os.environ.get("VLM_GS_REP_PENALTY", "native")  # native | float
LENGTH_PENALTY = 1.0
TOP_K_TOKENS = 5
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID
MAX_NEW_TOKENS = registry.max_new_tokens(64)

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")


# --------------------------------------------------------------------------
# data prep (as in the collection scripts)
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
    """Grounding prompt — point (Qwen) or bbox (OS-Atlas); as in the collection run."""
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


def coord_match(text: str) -> re.Match[str] | None:
    return (BBOX_RE if COORD_MODE == "bbox" else POINT_RE).search(text)


def parse_xy(text: str) -> tuple[float, float] | None:
    """Parse the click — point '(x, y)' or bbox centre."""
    m = coord_match(text)
    if not m:
        return None
    if COORD_MODE == "bbox":
        x1, y1, x2, y2 = (int(v) for v in m.groups())
        return (x1 + x2) / 2000.0, (y1 + y2) / 2000.0
    return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0


def span_tokens(token_strs: list[str]) -> tuple[int, int] | None:
    """Indices of the generated tokens holding the first digit of x (x1) and of y (y1)."""
    starts = np.cumsum([0] + [len(t) for t in token_strs])  # char offset of every token
    m = coord_match("".join(token_strs))
    if not m:
        return None
    t_x, t_y = (int(np.searchsorted(starts, m.start(g), side="right")) - 1 for g in (1, 2))
    return t_x, t_y


def load_reference(pattern: str) -> dict[str, dict[str, Any]]:
    """task_id -> per-sample row of an earlier run (largest n matching `pattern`), or {}."""
    cands = sorted(OUT_DIR.glob(pattern), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))
    if not cands:
        return {}
    print(f"reference labels: {cands[-1].name}", flush=True)
    return {r["task_id"]: r for r in json.loads(cands[-1].read_text())["per_sample"]}


def is_ok(parsed: Any, err: Any) -> bool:
    return bool(parsed) and err is not None and not math.isnan(err) and err <= OK_THRESHOLD


def main() -> None:
    n_samples = int(sys.argv[1]) if len(sys.argv) >= 2 else 1000
    device = sys.argv[2] if len(sys.argv) >= 3 else "cuda:0"
    if COORD_MODE not in ("point", "bbox"):
        raise SystemExit(f"unsupported VLM_GS_COORD_MODE={COORD_MODE}")
    if N_BEAMS < 1:
        raise SystemExit("VLM_GS_BEAMS must be >= 1")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    canonical = load_reference(f"failure_conditional_probe_{TAG}_centered_n*.json")
    greedy = load_reference(f"preemission_states_{TAG}_n1000.json")  # greedy rerun, own labels

    print(f"Loading base {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, **registry.processor_pixel_kwargs(MIN_PIXELS, MAX_PIXELS)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        dtype=DTYPE,
        device_map=device,
        attn_implementation="eager",
        **registry.extra_model_kwargs(),
    )
    model.eval()
    tok = processor.tokenizer
    native_rp = getattr(model.generation_config, "repetition_penalty", None)
    digit_ids = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    if REP_PENALTY != "native":
        gen_kwargs["repetition_penalty"] = float(REP_PENALTY)
    if N_BEAMS > 1:
        gen_kwargs.update(
            num_beams=N_BEAMS,
            num_return_sequences=N_BEAMS,
            length_penalty=LENGTH_PENALTY,
            early_stopping=True,
        )
    else:
        gen_kwargs["output_logits"] = True

    actions = load_action_lookup()
    raw = [json.loads(s) for s in AGENTNET_SAMPLES.read_text().splitlines()]
    raw = raw[: n_samples * 4]  # buffer for filtering
    eval_samples = [
        r for r in raw if actions.get(r["task_id"]) and (AGENTNET_IMG_DIR / r["image"]).exists()
    ][:n_samples]
    limit = int(os.environ.get("VLM_GS_LIMIT", "0"))
    if limit > 0:
        eval_samples = eval_samples[:limit]
    # greedy reference of the evaluated size when there is one (a truncated pre-emission
    # run of the same tag); otherwise the full-size file loaded above, joined by task id
    exact = f"preemission_states_{TAG}_n{len(eval_samples)}.json"
    if exact != f"preemission_states_{TAG}_n1000.json" and (OUT_DIR / exact).exists():
        greedy = load_reference(exact)
    print(
        f"prepared {len(eval_samples)} eval samples, beams={N_BEAMS}, "
        f"repetition_penalty={REP_PENALTY} (native={native_rp})",
        flush=True,
    )

    def digit_dist(t: int, token_strs: list[str], scores: Any, logits: Any) -> dict[str, Any]:
        proc = torch.log_softmax(scores[t][0].float(), dim=-1)
        rawlp = torch.log_softmax(logits[t][0].float(), dim=-1)
        top = torch.topk(proc, TOP_K_TOKENS)
        return {
            "t": t,
            "token": token_strs[t],
            "digits_raw": [round(float(rawlp[i]), 4) for i in digit_ids],
            "digits_processed": [round(float(proc[i]), 4) for i in digit_ids],
            "top_processed": [
                [tok.decode([int(i)]), round(float(v), 4)]
                for v, i in zip(top.values, top.indices, strict=True)
            ],
        }

    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for s_idx, r in enumerate(eval_samples):
        img = Image.open(AGENTNET_IMG_DIR / r["image"]).convert("RGB")
        xn, yn = r["click_xy_norm"]
        cropped, xn_c, yn_c = click_aware_crop(img, xn, yn)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": cropped},
                    {"type": "text", "text": build_prompt(actions[r["task_id"]])},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[cropped], return_tensors="pt", padding=True).to(
            device
        )
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        plen = inputs["input_ids"].shape[1]
        gen = out.sequences[:, plen:]
        beam_idx = getattr(out, "beam_indices", None)
        if N_BEAMS > 1:
            trans = model.compute_transition_scores(
                out.sequences, out.scores, beam_idx, normalize_logits=False
            )
        else:
            trans = model.compute_transition_scores(
                out.sequences, out.scores, normalize_logits=True
            )

        beams: list[dict[str, Any]] = []
        dist: dict[str, Any] | None = None
        for j in range(gen.shape[0]):
            ids = gen[j]
            if beam_idx is not None:
                n_tok = int((beam_idx[j] >= 0).sum())
            else:
                n_tok = len(out.scores)  # greedy: one score per generated token (incl. EOS)
            ids = ids[:n_tok]
            text_j = tok.decode(ids, skip_special_tokens=True)
            parsed = parse_xy(text_j)
            err = (
                float(np.linalg.norm(np.array(parsed) - np.array([xn_c, yn_c])))
                if parsed is not None
                else None
            )
            logp = float(trans[j, :n_tok].float().sum())
            score = (
                float(out.sequences_scores[j])
                if getattr(out, "sequences_scores", None) is not None
                else logp / max(n_tok, 1) ** LENGTH_PENALTY
            )
            beam = {
                "rank": j,
                "text": text_j[:160],
                "parsed": list(parsed) if parsed is not None else None,
                "err": err,
                "ok": is_ok(parsed, err),
                "logp_sum": round(logp, 4),
                "score": round(score, 4),
                "n_tokens": n_tok,
            }
            if N_BEAMS == 1:
                token_strs = [tok.decode([t], skip_special_tokens=False) for t in ids]
                rawlp = [torch.log_softmax(lg[0].float(), dim=-1) for lg in out.logits]
                beam["logp_sum_raw"] = round(
                    float(sum(rawlp[t][int(ids[t])] for t in range(n_tok))), 4
                )
                span = span_tokens(token_strs)
                if span is not None:
                    dist = {
                        "pre_x": digit_dist(span[0], token_strs, out.scores, out.logits),
                        "pre_y": digit_dist(span[1], token_strs, out.scores, out.logits),
                    }
            beams.append(beam)
        clicks = {tuple(round(v, 3) for v in b["parsed"]) for b in beams if b["parsed"]}
        oks = [b["ok"] for b in beams]
        row: dict[str, Any] = {
            "task_id": r["task_id"],
            "xy_true": [float(xn_c), float(yn_c)],
            "beams": beams,
            "n_parsed": sum(1 for b in beams if b["parsed"]),
            "n_distinct_clicks": len(clicks),
            "top_ok": bool(oks[0]),
            "any_ok": bool(any(oks)),
            "best_rank_ok": next((j for j, o in enumerate(oks) if o), None),
            "score_check_abs": (
                round(
                    abs(
                        beams[0]["logp_sum"] / max(beams[0]["n_tokens"], 1) ** LENGTH_PENALTY
                        - beams[0]["score"]
                    ),
                    4,
                )
                if N_BEAMS > 1
                else None
            ),
        }
        if dist is not None:
            row["digit_dist"] = dist
        if r["task_id"] in canonical:
            c = canonical[r["task_id"]]
            row["canon"] = {
                "ok": is_ok(c.get("gen_parsed"), c.get("err_gen")),
                "gen_parsed": c.get("gen_parsed"),
                "err_gen": c.get("err_gen"),
            }
        if r["task_id"] in greedy:
            g = greedy[r["task_id"]]
            top = beams[0]["parsed"]
            row["greedy_rerun"] = {
                "ok": is_ok(g.get("gen_parsed"), g.get("err_gen")),
                "gen_parsed": g.get("gen_parsed"),
                "err_gen": g.get("err_gen"),
                "same_click_as_top_beam": bool(
                    top is not None
                    and g.get("gen_parsed") is not None
                    and np.allclose(top, g["gen_parsed"], atol=1e-6)
                ),
            }
        rows.append(row)
        del out
        if (s_idx + 1) % 20 == 0:
            print(f"  ... {s_idx + 1}/{len(eval_samples)} in {time.time() - t0:.0f}s", flush=True)

    def frac(key: str, sel: list[dict[str, Any]]) -> float | None:
        return round(float(np.mean([r[key] for r in sel])), 4) if sel else None

    canon_fail = [r for r in rows if "canon" in r and not r["canon"]["ok"]]
    canon_ok = [r for r in rows if "canon" in r and r["canon"]["ok"]]
    with_greedy = [r for r in rows if "greedy_rerun" in r]
    summary = {
        "tag": TAG,
        "model_id": BASE_MODEL_ID,
        "coord_mode": COORD_MODE,
        "n": len(rows),
        "num_beams": N_BEAMS,
        "repetition_penalty": REP_PENALTY,
        "native_repetition_penalty": native_rp,
        "length_penalty": LENGTH_PENALTY if N_BEAMS > 1 else None,
        "early_stopping": N_BEAMS > 1,
        "max_new_tokens": MAX_NEW_TOKENS,
        "eos_token_id": model.generation_config.eos_token_id,
        "attn_implementation": "eager",
        "top_ok_overall": frac("top_ok", rows),
        "any_ok_overall": frac("any_ok", rows),
        "n_canon_fail": len(canon_fail),
        "top_ok_canon_fail": frac("top_ok", canon_fail),
        "any_ok_canon_fail": frac("any_ok", canon_fail),
        "top_ok_canon_ok": frac("top_ok", canon_ok),
        "n_with_digit_dist": sum(1 for r in rows if "digit_dist" in r),
        "n_distinct_clicks_median": float(np.median([r["n_distinct_clicks"] for r in rows])),
        "greedy_rerun_same_click_as_top_beam": (
            round(
                float(np.mean([r["greedy_rerun"]["same_click_as_top_beam"] for r in with_greedy])),
                4,
            )
            if with_greedy
            else None
        ),
        "score_check_abs_max": max((r["score_check_abs"] or 0.0) for r in rows),
        "seconds": round(time.time() - t0, 1),
    }
    stem = f"beam_search_{TAG}_b{N_BEAMS}_rp{REP_PENALTY}_n{len(rows)}" + (
        f"_limit{limit}" if limit > 0 else ""
    )
    out_path = OUT_DIR / f"{stem}.json"
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps({"summary": summary, "per_sample": rows}, indent=2))
    tmp_path.replace(out_path)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
