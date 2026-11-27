"""Hidden states before the first coordinate token is emitted.

collect_states_and_probe.py averages the last-position state over the forward
passes that consume a digit-bearing token, so every state it stores already follows
an emitted digit. This script reruns that greedy generation (same prompt, centred
crop, eager attention, generation arguments) and additionally stores, for every layer,

    H_pre_x   the last-position state of the forward pass that predicts the first
              token of the coordinate span: no coordinate digit has been consumed
              (point format: the first digit of x; OS-Atlas bbox format: the first
              digit of x1);
    H_pre_y   the state that predicts the first token of y (y1): x is already emitted;
    H_digit   the digit-averaged state, recomputed in this run,

plus the log-probabilities of the ten single-digit tokens at the pre-x position.
The coordinate span is located by running the parse regex over the concatenated
per-token strings and mapping character offsets back to token indices.

"First coordinate token" means the token holding the first digit of the first span
the parse regex matches; an output that restarts its answer is scored on that first
match. Rows record whether the first 120 characters of the regenerated text equal the
collection run and how far H_digit is from the collected H. The decoders of
scripts/analysis/aggregate_records.py (section P) take states, failure labels and
clicks all from this rerun.

Usage:
    VLM_GS_TAG=qwen25vl_base uv run python scripts/collection/collect_preemission_states.py 1000 cuda:0
    env VLM_GS_MODEL_ID / VLM_GS_TAG / VLM_GS_COORD_MODE (point | bbox) as in the collection script
Output:
    <RESULTS_DIR>/artifacts/probe/preemission_states_{TAG}_n{N}.npz  (H_pre_x, H_pre_y, H_digit, rows)
    <RESULTS_DIR>/artifacts/probe/preemission_states_{TAG}_n{N}.json (rows + reproduction summary)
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

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")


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
    """Square crop centred on (xn, yn) (the centered mode of the collection run)."""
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
    """Grounding prompt of the collection run (point, or OS-Atlas bbox)."""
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
    """Click point — '(x,y)' or the bbox centre."""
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


def load_canonical() -> tuple[dict[str, int], np.ndarray, list[dict[str, Any]]] | None:
    """Collection run (task_id -> row index, H, rows), if present."""
    cands = sorted(OUT_DIR.glob(f"failure_conditional_probe_{TAG}_centered_n*.npz"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    if not cands:
        return None
    d = np.load(cands[-1], allow_pickle=True)
    rows = [dict(r) for r in d["rows"]]
    print(f"canonical collection: {cands[-1].name} (n={len(rows)})", flush=True)
    return {r["task_id"]: i for i, r in enumerate(rows)}, d["H"], rows


def main() -> None:
    n_samples = int(sys.argv[1]) if len(sys.argv) >= 2 else 1000
    device = sys.argv[2] if len(sys.argv) >= 3 else "cuda:0"
    if COORD_MODE not in ("point", "bbox"):
        raise SystemExit(f"unsupported VLM_GS_COORD_MODE={COORD_MODE}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    canonical = load_canonical()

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
    digit_ids = [processor.tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)]

    actions = load_action_lookup()
    raw = [json.loads(s) for s in AGENTNET_SAMPLES.read_text().splitlines()]
    raw = raw[: n_samples * 4]  # buffer for filtering
    eval_samples = [
        r for r in raw if actions.get(r["task_id"]) and (AGENTNET_IMG_DIR / r["image"]).exists()
    ][:n_samples]
    print(f"prepared {len(eval_samples)} eval samples", flush=True)

    rows: list[dict[str, Any]] = []
    h_pre_x: list[np.ndarray] = []
    h_pre_y: list[np.ndarray] = []
    h_digit: list[np.ndarray] = []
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
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                output_hidden_states=True,
                output_logits=True,
                return_dict_in_generate=True,
            )

        gen_ids = output.sequences[0, inputs["input_ids"].shape[1] :]
        token_strs = [processor.tokenizer.decode([t], skip_special_tokens=False) for t in gen_ids]
        gen_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        parsed = parse_xy(gen_text)
        err_gen = (
            float(np.linalg.norm(np.array(parsed) - np.array([xn_c, yn_c])))
            if parsed is not None
            else float("nan")
        )

        # hidden_states[t] is the forward pass that PREDICTS generated token t
        # (t = 0 is the prefill); [layer + 1][0, -1] is its last position at `layer`.
        hs = output.hidden_states
        n_layers = len(hs[0]) - 1

        def state(t: int, hs: Any = hs, n_layers: int = n_layers) -> np.ndarray:
            layers = [hs[t][layer + 1][0, -1, :] for layer in range(n_layers)]
            return torch.stack(layers).float().cpu().numpy()

        span = span_tokens(token_strs)
        zeros = np.zeros((n_layers, hs[0][0].shape[-1]), dtype=np.float32)
        digit_lp: list[float] | None = None
        if span is not None:
            h_pre_x.append(state(span[0]))
            h_pre_y.append(state(span[1]))
            logp = torch.log_softmax(output.logits[span[0]][0].float(), dim=-1)
            digit_lp = [round(float(logp[i]), 4) for i in digit_ids]
        else:
            h_pre_x.append(zeros)
            h_pre_y.append(zeros)

        # the digit-averaged state: forward passes that consume a digit token
        digit_steps = [
            i
            for i, t in enumerate(token_strs)
            if any(c.isdigit() for c in t) and i + 1 <= len(hs) - 1
        ]
        digit_steps = registry.filter_digit_steps(token_strs, digit_steps)
        h_digit.append(
            np.mean([state(i + 1) for i in digit_steps], axis=0).astype(np.float32)
            if digit_steps
            else zeros
        )

        row: dict[str, Any] = {
            "task_id": r["task_id"],
            "xy_true": [float(xn_c), float(yn_c)],
            "gen_parsed": list(parsed) if parsed is not None else None,
            "err_gen": err_gen,
            "ok": bool(parsed is not None and err_gen <= OK_THRESHOLD),
            "gen_text": gen_text[:120],
            "n_gen_tokens": len(token_strs),
            "n_digit_steps": len(digit_steps),
            "has_span": span is not None,
            "t_pre_x": span[0] if span else None,
            "t_pre_y": span[1] if span else None,
            "prefix_text": "".join(token_strs[: span[0]]) if span else None,
            "x_token": token_strs[span[0]] if span else None,
            "y_token": token_strs[span[1]] if span else None,
            "digit_logprobs_pre_x": digit_lp,
        }
        if canonical is not None and r["task_id"] in canonical[0]:
            ci = canonical[0][r["task_id"]]
            ref = canonical[1][ci].astype(np.float64)
            row["canon_text_match"] = canonical[2][ci].get("gen_text") == gen_text[:120]
            if digit_steps:
                num = np.linalg.norm(h_digit[-1].astype(np.float64) - ref, axis=1)
                row["canon_h_digit_relerr_max"] = float((num / np.linalg.norm(ref, axis=1)).max())
        rows.append(row)
        del output

        if (s_idx + 1) % 20 == 0:
            print(f"  ... {s_idx + 1}/{len(eval_samples)} in {time.time() - t0:.0f}s", flush=True)

    stem = f"preemission_states_{TAG}_n{len(rows)}"
    np.savez_compressed(
        OUT_DIR / f"{stem}.npz",
        H_pre_x=np.stack(h_pre_x),
        H_pre_y=np.stack(h_pre_y),
        H_digit=np.stack(h_digit),
        rows=np.array(rows, dtype=object),
    )
    matched = [r for r in rows if "canon_text_match" in r]
    relerr = [r["canon_h_digit_relerr_max"] for r in matched if "canon_h_digit_relerr_max" in r]
    summary = {
        "tag": TAG,
        "model_id": BASE_MODEL_ID,
        "coord_mode": COORD_MODE,
        "n": len(rows),
        "n_with_span": int(sum(r["has_span"] for r in rows)),
        "t_pre_x_counts": {
            str(t): int(sum(r["t_pre_x"] == t for r in rows))
            for t in sorted({r["t_pre_x"] for r in rows if r["t_pre_x"] is not None})
        },
        "n_in_canonical": len(matched),
        "canon_text_match_rate": (
            float(np.mean([r["canon_text_match"] for r in matched])) if matched else None
        ),
        "canon_h_digit_relerr_max_median": float(np.median(relerr)) if relerr else None,
        "canon_h_digit_relerr_max_q99": float(np.percentile(relerr, 99)) if relerr else None,
    }
    (OUT_DIR / f"{stem}.json").write_text(
        json.dumps({"summary": summary, "per_sample": rows}, indent=2)
    )
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {OUT_DIR / stem}.npz / .json", flush=True)


if __name__ == "__main__":
    main()
