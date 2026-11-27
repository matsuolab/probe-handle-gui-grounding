"""Collection run and failure-conditional linear probe.

For each sample, greedy-generate the click with output_hidden_states=True and record
  - generation : the parsed click, its error to the target (Euclidean, normalised crop
    coordinates) and the hit flag (error <= NEAR_RADIUS / GRID = 3/24); an output that
    does not parse is a failure;
  - hidden     : at every forward pass that consumes a digit-bearing output token, the
    last-position hidden state of every decoder layer, averaged over those passes
    -> H[sample, layer, :] (the digit-averaged state). Samples whose output has no
    such token are dropped.
Then, per layer, fit a 5-fold out-of-fold ridge probe (alpha=1.0; KFold shuffle,
random_state=42) from H to the target coordinate, and report probe error and the
fraction of samples the probe localises within the hit radius, overall and split by
the generation outcome (hits / failures). The probe-best layer maximises the mean
out-of-fold R^2 over x and y. A mean-target predictor on the same folds is reported
as a reference.

Environment:
    VLM_GS_MODEL_ID    checkpoint repository id (default Qwen/Qwen2.5-VL-7B-Instruct)
    VLM_GS_TAG         tag used in output file names (default qwen25vl_base)
    VLM_GS_COORD_MODE  point (default) | bbox (OS-Atlas) | xmlpoint (Molmo2)
    VLM_GS_MODEL_KIND  qwen (default) | molmo2
    VLM_GS_CROP_MODE   centered (default) | randomized (random target offset in the crop)

Usage:
    uv run python scripts/collection/collect_states_and_probe.py [n_samples=200] [device=cuda:0]

Output, under <RESULTS_DIR>/artifacts/probe/:
    failure_conditional_probe_{TAG}_{CROP_MODE}_n{requested}.npz   H and per-sample rows
    failure_conditional_probe_{TAG}_{CROP_MODE}_n{usable}.json     summary and per-sample rows
The npz is named by the requested sample count and the json by the number of usable
samples; an existing npz is reused, so the probe can be refitted without a GPU.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transformers import AutoModelForImageTextToText, AutoProcessor

# --- paths / env ---
from probe_handle import model_registry as registry
from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "probe"

BASE_MODEL_ID = os.environ.get("VLM_GS_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
TAG = os.environ.get("VLM_GS_TAG", "qwen25vl_base")
COORD_MODE = os.environ.get("VLM_GS_COORD_MODE", "point")  # point | bbox (OS-Atlas)
CROP_MODE = os.environ.get("VLM_GS_CROP_MODE", "centered")  # centered | randomized
CROP_SEED = 1000
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID  # Euclidean, cropped frame
# Randomized-crop keep-in margin in patch units; independent of NEAR_RADIUS.
RANDOM_CROP_MARGIN_PATCHES = 2
MAX_NEW_TOKENS = registry.max_new_tokens(64)
PROBE_ALPHA = 1.0
N_SPLITS = 5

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
            v = traj[0].get("value", {})
            action = v.get("action") or ""
            if action:
                lookup[row["task_id"]] = action
    return lookup


def click_aware_crop(
    img: Image.Image,
    xn: float,
    yn: float,
    rng: random.Random | None = None,
) -> tuple[Image.Image, float, float]:
    """Square crop containing the target (xn, yn).

    centered   — crop centred on the target, shifted inward at a screen edge.
    randomized — target placed at a uniformly random in-crop position with a
                 RANDOM_CROP_MARGIN_PATCHES-patch keep-in margin (default 2),
                 independent of NEAR_RADIUS. Falls back to centred when the
                 target is too close to an image edge for the margin to fit.
    """
    w, h = img.size
    if w == h:
        return img, xn, yn
    side = min(w, h)
    tx, ty = xn * w, yn * h
    if CROP_MODE == "randomized" and rng is not None:
        margin = side * (RANDOM_CROP_MARGIN_PATCHES / GRID)

        def origin(t: float, span: int) -> float:
            lo = max(0.0, t - side + margin)
            hi = min(float(span - side), t - margin)
            if lo <= hi:
                return rng.uniform(lo, hi)
            return max(0.0, min(float(span - side), t - side / 2.0))

        x0, y0 = origin(tx, w), origin(ty, h)
    else:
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


def collect(n_samples: int, device: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Single pass: greedy generate + per-layer digit-step hidden states."""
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

    actions = load_action_lookup()
    raw = [json.loads(s) for s in AGENTNET_SAMPLES.read_text().splitlines()]
    raw = raw[: n_samples * 4]  # buffer for filtering
    eval_samples: list[dict[str, Any]] = []
    for r in raw:
        if not actions.get(r["task_id"]):
            continue
        if not (AGENTNET_IMG_DIR / r["image"]).exists():
            continue
        eval_samples.append(r)
        if len(eval_samples) >= n_samples:
            break
    print(f"prepared {len(eval_samples)} eval samples", flush=True)

    rows: list[dict[str, Any]] = []
    h_list: list[np.ndarray] = []
    n_layers_global = -1
    t0 = time.time()

    for s_idx, r in enumerate(eval_samples):
        action = actions[r["task_id"]]
        img = Image.open(AGENTNET_IMG_DIR / r["image"]).convert("RGB")
        xn, yn = r["click_xy_norm"]
        cropped, xn_c, yn_c = click_aware_crop(img, xn, yn, random.Random(CROP_SEED + s_idx))

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": cropped},
                    {"type": "text", "text": build_prompt(action)},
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
                return_dict_in_generate=True,
            )

        gen_ids = output.sequences[0, inputs["input_ids"].shape[1] :]
        token_strs = [processor.tokenizer.decode([t], skip_special_tokens=False) for t in gen_ids]
        gen_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        parsed = parse_xy(gen_text)
        if parsed is not None:
            err_gen = float(np.linalg.norm(np.array(parsed) - np.array([xn_c, yn_c])))
            ok = err_gen <= OK_THRESHOLD
        else:
            err_gen = float("nan")
            ok = False

        # --- per-layer hidden at digit-emission steps ---
        hs_per_step = output.hidden_states
        if not hs_per_step:
            del output
            continue
        max_idx = len(hs_per_step) - 1
        digit_steps = [
            i for i, t in enumerate(token_strs) if any(c.isdigit() for c in t) and i + 1 <= max_idx
        ]
        digit_steps = registry.filter_digit_steps(token_strs, digit_steps)
        if not digit_steps:
            del output
            continue
        n_layers = len(hs_per_step[1]) - 1
        if n_layers_global < 0:
            n_layers_global = n_layers
        per_layer: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
        for si in digit_steps:
            step_hs = hs_per_step[si + 1]
            for layer in range(n_layers):
                per_layer[layer].append(step_hs[layer + 1][0, -1, :].float().cpu().numpy())
        avg_h = np.stack(
            [np.stack(per_layer[layer]).mean(axis=0) for layer in range(n_layers)]
        ).astype(np.float32)
        del output

        h_list.append(avg_h)
        rows.append(
            {
                "task_id": r["task_id"],
                "domain": r.get("domain"),
                "xy_true": [float(xn_c), float(yn_c)],
                "gen_parsed": list(parsed) if parsed is not None else None,
                "err_gen": err_gen,
                "ok": bool(ok),
                "n_digit_steps": len(digit_steps),
                "gen_text": gen_text[:120],
            }
        )

        if (s_idx + 1) % 20 == 0:
            dt = time.time() - t0
            print(
                f"  ... {s_idx + 1}/{len(eval_samples)} ({len(rows)} usable) in {dt:.0f}s",
                flush=True,
            )

    if not h_list:
        raise SystemExit("no usable samples collected")
    h_arr = np.stack(h_list)  # (N, n_layers, hidden_dim)
    print(f"collected N={len(rows)} usable samples, H={h_arr.shape}", flush=True)
    return rows, h_arr


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Mean per-coordinate R^2."""
    if len(y_true) < 2:
        return None
    ss_res = ((y_true - y_pred) ** 2).sum(axis=0)
    ss_tot = ((y_true - y_true.mean(axis=0, keepdims=True)) ** 2).sum(axis=0)
    ss_tot = ss_tot + 1e-12
    return float((1.0 - ss_res / ss_tot).mean())


def analyze(
    rows: list[dict[str, Any]], h_arr: np.ndarray
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray, dict[str, Any]]:
    """OOF ridge per layer + conditional split by generation outcome."""
    n, n_layers, _ = h_arr.shape
    y = np.array([r["xy_true"] for r in rows], dtype=np.float64)
    gen_ok = np.array([r["ok"] for r in rows], dtype=bool)
    gen_err = np.array([r["err_gen"] for r in rows], dtype=np.float64)
    gen_fail = ~gen_ok
    gen_finite = np.isfinite(gen_err)

    # Marginal baseline: a predictor that ignores the hidden state and uses
    # only the coordinate prior (per-fold train-set mean), OOF on the same
    # KFold splits as the probe.
    kf0 = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    y_base = np.zeros_like(y)
    for tr, te in kf0.split(y):
        y_base[te] = y[tr].mean(axis=0)
    base_err = np.sqrt(((y_base - y) ** 2).sum(axis=1))
    base_ok = base_err <= OK_THRESHOLD

    def base_subset(mask: np.ndarray) -> dict[str, Any]:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return {"n": 0}
        return {
            "n": int(mask.sum()),
            "ok_rate": float(base_ok[mask].mean()),
            "err_median": float(np.median(base_err[mask])),
        }

    baseline = {
        "kind": "prior_mean_predictor",
        "overall": base_subset(np.ones(n, dtype=bool)),
        "gen_ok": base_subset(gen_ok),
        "gen_fail": base_subset(gen_fail),
    }

    per_layer: list[dict[str, Any]] = []
    for layer in range(n_layers):
        x = h_arr[:, layer, :].astype(np.float64)
        kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
        y_pred = np.zeros_like(y)
        for tr, te in kf.split(x):
            m = Ridge(alpha=PROBE_ALPHA).fit(x[tr], y[tr])
            y_pred[te] = m.predict(x[te])
        y_pred = np.clip(y_pred, 0.0, 1.0)
        probe_err = np.sqrt(((y_pred - y) ** 2).sum(axis=1))
        probe_ok = probe_err <= OK_THRESHOLD

        def subset(
            mask: np.ndarray,
            probe_ok: np.ndarray = probe_ok,
            probe_err: np.ndarray = probe_err,
            y_pred: np.ndarray = y_pred,
        ) -> dict[str, Any]:
            mask = np.asarray(mask, dtype=bool)
            if not mask.any():
                return {"n": 0}
            return {
                "n": int(mask.sum()),
                "probe_ok_rate": float(probe_ok[mask].mean()),
                "probe_err_median": float(np.median(probe_err[mask])),
                "probe_err_mean": float(probe_err[mask].mean()),
                "probe_r2": _r2(y[mask], y_pred[mask]),
            }

        gf_parsed = gen_fail & gen_finite  # parsed but wrong
        parsefail = ~gen_finite  # generation did not parse at all
        rec: dict[str, Any] = {
            "layer": layer,
            "r2_all": _r2(y, y_pred),
            "overall": subset(np.ones(n, dtype=bool)),
            "gen_ok": subset(gen_ok),
            "gen_fail": subset(gen_fail),
            "gen_fail_parsed": subset(gf_parsed),
            "gen_parsefail": subset(parsefail),
            "gen_err_median_fail": (
                float(np.median(gen_err[gf_parsed])) if gf_parsed.any() else None
            ),
        }
        if gen_finite.sum() >= 3:
            rec["pearson_probe_gen_err"] = float(
                np.corrcoef(probe_err[gen_finite], gen_err[gen_finite])[0, 1]
            )
        else:
            rec["pearson_probe_gen_err"] = None
        per_layer.append(rec)

    best = max(
        per_layer,
        key=lambda d: d["r2_all"] if d["r2_all"] is not None else -1e9,
    )
    return per_layer, best, gen_ok, baseline


def main() -> None:
    """Collect, fit conditional probe, write JSON, print report."""
    n_samples = int(sys.argv[1]) if len(sys.argv) >= 2 else 200
    device = sys.argv[2] if len(sys.argv) >= 3 else "cuda:0"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = OUT_DIR / f"failure_conditional_probe_{TAG}_{CROP_MODE}_n{n_samples}.npz"

    if npz_path.exists():
        print(f"reusing cached collection: {npz_path}", flush=True)
        d = np.load(npz_path, allow_pickle=True)
        rows = [dict(r) for r in d["rows"]]
        h_arr = d["H"]
    else:
        rows, h_arr = collect(n_samples, device)
        np.savez_compressed(npz_path, H=h_arr, rows=np.array(rows, dtype=object))
        print(f"wrote {npz_path}", flush=True)

    per_layer, best, gen_ok, baseline = analyze(rows, h_arr)

    summary = {
        "tag": TAG,
        "model_id": BASE_MODEL_ID,
        "crop_mode": CROP_MODE,
        "n_samples": len(rows),
        "n_gen_ok": int(gen_ok.sum()),
        "n_gen_fail": int((~gen_ok).sum()),
        "ok_rate": float(gen_ok.mean()),
        "ok_threshold": OK_THRESHOLD,
        "probe_alpha": PROBE_ALPHA,
        "n_splits": N_SPLITS,
        "best_layer": best["layer"],
        "best_r2_all": best["r2_all"],
        "baseline": baseline,
        "per_layer": per_layer,
    }
    out_json = OUT_DIR / f"failure_conditional_probe_{TAG}_{CROP_MODE}_n{len(rows)}.json"
    out_json.write_text(json.dumps({"summary": summary, "per_sample": rows}, indent=2))
    print(f"\nwrote {out_json}", flush=True)

    # --- printed report ---
    print()
    print(
        f"N={len(rows)}  generation OK rate={gen_ok.mean():.3f}  "
        f"(n_ok={int(gen_ok.sum())}, n_fail={int((~gen_ok).sum())})"
    )
    print()

    def fmt(v: float | None, nd: int = 3) -> str:
        return f"{v:.{nd}f}" if v is not None else "-"

    header = (
        f"{'layer':<6}{'r2_all':<9}{'pOK_all':<10}"
        f"{'pOK|genOK':<12}{'pOK|genFAIL':<13}"
        f"{'pErrMed|FAIL':<14}{'r(pErr,gErr)':<13}"
    )
    print(header)
    print("-" * len(header))
    for rec in per_layer:
        mark = "  <- best" if rec["layer"] == best["layer"] else ""
        print(
            f"{rec['layer']:<6}"
            f"{fmt(rec['r2_all']):<9}"
            f"{fmt(rec['overall'].get('probe_ok_rate')):<10}"
            f"{fmt(rec['gen_ok'].get('probe_ok_rate')):<12}"
            f"{fmt(rec['gen_fail'].get('probe_ok_rate')):<13}"
            f"{fmt(rec['gen_fail'].get('probe_err_median'), 4):<14}"
            f"{fmt(rec['pearson_probe_gen_err']):<13}"
            f"{mark}"
        )

    b = best
    gf = b["gen_fail"]
    print()
    print(f"=== best layer L{b['layer']} (overall R^2={b['r2_all']:.3f}) ===")
    if gf.get("n", 0) > 0:
        ge = b["gen_err_median_fail"]
        ge_s = f"{ge:.4f}" if ge is not None else "n/a"
        print(f"on {gf['n']} generation-FAILURE samples (model got the click wrong):")
        print(
            f"  probe_ok_rate    = {gf['probe_ok_rate']:.3f}  "
            f"(probe alone recovers a correct click on "
            f"{gf['probe_ok_rate'] * 100:.0f}% of them)"
        )
        bf = baseline["gen_fail"]
        if bf.get("n", 0) > 0:
            print(
                f"  baseline ok_rate = {bf['ok_rate']:.3f}  (prior-mean predictor, no hidden state)"
            )
        print(f"  probe_err median = {gf['probe_err_median']:.4f}   vs gen_err median = {ge_s}")


if __name__ == "__main__":
    main()
