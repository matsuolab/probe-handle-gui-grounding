"""Writes into the handle: no edit, rank-2 oracle, probe-coord, and wide routing.

Each cell regenerates every sample while a forward hook sets the handle component
of the last-position residual at VLM_GS_LAYER,

    h' = h + P (z - P^T h),

with P and the linear map g loaded from the routing bundle of
scripts/routing/fit_routing_basis.py (same tag / layer / seed). No DAS training
happens here. The cells differ in the written value z:

    baseline      no hook: unmodified regeneration.
    oracle        z = g(c*), the ground-truth coordinate through the linear map
                  (rank-2 oracle; uses test-time ground truth).
    probecoord    z = g(c_hat), where c_hat is the 5-fold out-of-fold prediction
                  of a ridge probe on the readout-layer state (VLM_GS_PROBE_LAYER),
                  cross-fitted on all samples. The version with the probe fitted
                  inside the routing training half is the `probecoordot` cell of
                  routing_controls.py.
    directhidden  wide routing: z = g'(P^T h_readout), where g' is a ridge map
                  (alpha=1.0) from the k=32 projection of the readout-layer state
                  to the handle-layer projection, fitted on the routing training half.

Every per-sample row records `in_train_split`; held-out rates use the rows outside
the routing training half. The failure set is re-derived from the collection run's
stored generation error at 3/24.

Environment: VLM_GS_MODEL_ID / VLM_GS_TAG / VLM_GS_COORD_MODE / VLM_GS_MODEL_KIND,
VLM_GS_LAYER (handle layer), VLM_GS_PROBE_LAYER (readout layer), VLM_GS_SEED (routing
seed), VLM_GS_LIMIT (smoke test on the first N rows: the split and every fitted input
stay those of the full collection). With VLM_GS_COORD_MODE=bbox the prompt and
the parser use the bounding-box format and the click is the box centre.

Output: <RESULTS_DIR>/artifacts/probe/nonoracle_correction_{TAG}_{cell}{suffix}.json with
suffix = [_L{layer} unless 19][_bbox][_seed{S} unless 0][_limit{N}].

Usage:
    uv run python scripts/routing/routing_writes.py cuda:0 baseline oracle probecoord directhidden
    uv run python scripts/routing/routing_writes.py cuda:0 --aggregate
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transformers import AutoModelForImageTextToText, AutoProcessor

from probe_handle import model_registry as registry

# --- paths / env ---
from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "probe"

BASE_MODEL_ID = os.environ.get("VLM_GS_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
# label of the --aggregate summary: the checkpoint is named only when it is given
# explicitly, not by the default of the aggregating process
MODEL_LABEL = (
    {"model_id": os.environ["VLM_GS_MODEL_ID"]} if "VLM_GS_MODEL_ID" in os.environ else {}
)
TAG = os.environ.get("VLM_GS_TAG", "qwen25vl_base")
COORD_MODE = os.environ.get("VLM_GS_COORD_MODE", "point")  # point | bbox (OS-Atlas) | xmlpoint
DTYPE = torch.bfloat16
# attention backend of the model ("sdpa" or "eager")
ATTN_IMPL = os.environ.get("VLM_GS_ATTN", "sdpa")
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID  # Euclidean, cropped frame
MAX_NEW_TOKENS = registry.max_new_tokens(64)
PROBE_ALPHA = 1.0
N_SPLITS = 5

LAYER = int(os.environ.get("VLM_GS_LAYER", "19"))  # DAS subspace layer
K = 32  # DAS subspace dim — must match the routing bundle
PROBE_LAYER = int(os.environ.get("VLM_GS_PROBE_LAYER", "25"))  # readout layer
TEST_FRAC = 0.50  # must match fit_routing_basis.py (the bundle's train split)
SPLIT_SEED = int(os.environ.get("VLM_GS_SEED", "0"))

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")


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
    """Parse the click — point '(x, y)', bbox centre, or XML point."""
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


def load_eval_set() -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Load the collection rows + hidden states + per-sample baseline ok flag."""
    # collection files are named ..._{crop}_n{N}.npz; the centered-crop set is used.
    cands = sorted(OUT_DIR.glob(f"failure_conditional_probe_{TAG}_centered_n*.npz"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    if not cands:
        raise SystemExit(f"no collection npz under {OUT_DIR}")
    npz = cands[-1]
    print(f"loading collection: {npz}", flush=True)
    d = np.load(npz, allow_pickle=True)
    rows = [dict(r) for r in d["rows"]]
    h_arr = d["H"]

    actions = load_action_lookup()
    by_id: dict[str, dict[str, Any]] = {}
    for line in AGENTNET_SAMPLES.read_text().splitlines():
        r = json.loads(line)
        by_id.setdefault(r["task_id"], r)

    eval_set: list[dict[str, Any]] = []
    baseline_ok: list[bool] = []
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
            }
        )
        # re-derive the failure flag from the stored error at the current OK_THRESHOLD
        # instead of using the npz `ok` flag. NaN (parse fail) = fail.
        err_gen = float(row.get("err_gen", float("nan")))
        baseline_ok.append(bool(np.isfinite(err_gen) and err_gen <= OK_THRESHOLD))
    print(
        f"resolved {len(eval_set)} samples, H={h_arr.shape}, "
        f"baseline failures={int((~np.array(baseline_ok)).sum())}",
        flush=True,
    )
    return eval_set, h_arr, np.array(baseline_ok, dtype=bool)


def make_split(n: int) -> np.ndarray:
    """Deterministic training-split indices (must match fit_routing_basis.py)."""
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    n_test = round(n * TEST_FRAC)
    return np.sort(perm[n_test:])


def oof_probe_predict(h_layer: np.ndarray, y: np.ndarray) -> np.ndarray:
    """5-fold OOF ridge readout of the coordinate (leak-free, clipped)."""
    pred = np.zeros_like(y)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    for tr, te in kf.split(h_layer):
        m = Ridge(alpha=PROBE_ALPHA).fit(h_layer[tr], y[tr])
        pred[te] = m.predict(h_layer[te])
    return np.clip(pred, 0.0, 1.0)


def subspace_path() -> Path:
    """Path of the routing bundle saved by fit_routing_basis.py --train-p."""
    if SPLIT_SEED == 0:
        return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}.npz"
    return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}_seed{SPLIT_SEED}.npz"


def out_suffix() -> str:
    """Filename suffix: layer 19 and seed 0 add nothing.

    Order: _L{layer} _bbox _seed{seed} _limit{N} — routing_controls.py builds the
    same names.
    """
    suffix = ""
    if LAYER != 19:
        suffix += f"_L{LAYER}"
    if COORD_MODE == "bbox":
        suffix += "_bbox"  # OS-Atlas bounding-box protocol; point-prompt cells keep their names
    if SPLIT_SEED != 0:
        suffix += f"_seed{SPLIT_SEED}"
    if int(os.environ.get("VLM_GS_LIMIT", "0")) > 0:
        suffix += f"_limit{os.environ['VLM_GS_LIMIT']}"  # a truncated run never shadows a full cell
    return suffix


# --------------------------------------------------------------------------
# subspace hook
# --------------------------------------------------------------------------
class SubspaceHook:
    """Forward hook that sets the layer-L subspace component to a target.

    h' = h + P (target_sub - P^T h). Only the 'ar' (last-position) mode is
    used here, during autoregressive generation.
    """

    def __init__(self) -> None:
        self.proj: torch.Tensor | None = None
        self.target_sub: torch.Tensor | None = None
        self.mode = "ar"
        self.enabled = False

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        if not self.enabled:
            return None
        hs = output[0]
        idx = [hs.shape[1] - 1]
        h_orig = hs[0, idx, :].float()
        diff = self.target_sub.unsqueeze(0) - h_orig @ self.proj  # type: ignore
        h_new = h_orig + diff @ self.proj.t()  # type: ignore[union-attr]
        new_hs = hs.clone()
        new_hs[0, idx, :] = h_new.to(hs.dtype)
        return (new_hs, *output[1:])


def get_decoder_layers(model: Any) -> Any:
    """Locate the LLM decoder-layer ModuleList of Qwen2.5-VL."""
    for path in (
        "model.language_model.layers",
        "model.model.language_model.layers",
        "model.model.layers",
        *registry.DECODER_PATHS_EXTRA,
    ):
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "__len__") and len(obj) > 0:
            print(f"decoder layers at: {path}  (n={len(obj)})", flush=True)
            return obj
    raise RuntimeError("could not locate decoder layers")


def generate(
    processor: Any, model: Any, sample: dict[str, Any], device: str
) -> tuple[float, float] | None:
    """Autoregressive generation of `sample` (hook decides if/how to patch)."""
    img = Image.open(AGENTNET_IMG_DIR / sample["image"]).convert("RGB")
    xn, yn = sample["click_xy_norm"]
    cropped, _, _ = click_aware_crop(img, xn, yn)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": cropped},
                {"type": "text", "text": build_prompt(sample["action"])},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[cropped], return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    return parse_xy(processor.tokenizer.decode(gen_ids, skip_special_tokens=True))


# --------------------------------------------------------------------------
# cell runner
# --------------------------------------------------------------------------
def limit_rows(
    eval_set: list[dict[str, Any]], baseline_ok: np.ndarray, in_train: np.ndarray
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """The first VLM_GS_LIMIT rows of the per-sample inputs (all rows when it is unset).

    A truncated run is a smoke test: the split membership `in_train`, like every fitted
    input, is that of the full collection and is cut here, not redrawn.
    """
    limit = int(os.environ.get("VLM_GS_LIMIT", "0"))
    if limit <= 0:
        return eval_set, baseline_ok, in_train
    print(f"VLM_GS_LIMIT={limit} — evaluating the first {limit} rows", flush=True)
    return eval_set[:limit], baseline_ok[:limit], in_train[:limit]


def run_cell(
    spec: str,
    eval_set: list[dict[str, Any]],
    baseline_ok: np.ndarray,
    train_idx: np.ndarray,
    probe_pred: np.ndarray,
    probe_ok: np.ndarray,
    direct_target: np.ndarray | None,
    model: Any,
    processor: Any,
    hook: SubspaceHook,
    layers: Any,
    device: str,
) -> None:
    """Run one correction cell (baseline / oracle / probecoord / directhidden) over all samples."""
    print(f"\n=== cell '{spec}' ===", flush=True)
    t0 = time.time()
    handle = None

    if spec == "baseline":
        method = "baseline"
        g_coef = g_intercept = None
    elif spec in ("oracle", "probecoord", "directhidden"):
        method = spec
        bundle = np.load(subspace_path())
        proj = torch.tensor(bundle["P"], dtype=torch.float32, device=device)
        g_coef = bundle["g_coef"]  # (K, 2)
        g_intercept = bundle["g_intercept"]  # (K,)
        if method == "directhidden" and direct_target is None:
            raise SystemExit("directhidden requires precomputed g'(hidden) target — see main()")
        handle = layers[LAYER].register_forward_hook(hook)
    else:
        raise SystemExit(f"unknown cell: {spec}")

    def g_predict(xy: list[float]) -> np.ndarray:
        return g_coef @ np.asarray(xy, dtype=np.float64) + g_intercept  # type: ignore

    in_train = np.zeros(len(eval_set), dtype=bool)
    in_train[train_idx] = True
    eval_set, baseline_ok, in_train = limit_rows(eval_set, baseline_ok, in_train)

    rows: list[dict[str, Any]] = []
    for i, s in enumerate(eval_set):
        if method == "baseline":
            hook.enabled = False
        else:
            if method == "directhidden":
                target_np = direct_target[i].astype(np.float64)  # type: ignore[index]
            else:
                coord = s["xy_true"] if method == "oracle" else [float(v) for v in probe_pred[i]]
                target_np = g_predict(coord)
            hook.proj = proj
            hook.target_sub = torch.tensor(target_np, dtype=torch.float32, device=device)
            hook.mode = "ar"
            hook.enabled = True
        parsed = generate(processor, model, s, device)
        hook.enabled = False

        if parsed is not None:
            err = float(np.linalg.norm(np.array(parsed) - np.array(s["xy_true"])))
            ok = err <= OK_THRESHOLD
        else:
            err = float("nan")
            ok = False
        rows.append(
            {
                "idx": i,
                "task_id": s["task_id"],
                "baseline_ok": bool(baseline_ok[i]),
                "in_train_split": bool(in_train[i]),
                "probe_ok": bool(probe_ok[i]),
                "probe_pred": [float(v) for v in probe_pred[i]],
                "gen": list(parsed) if parsed is not None else None,
                "err": err,
                "ok": bool(ok),
                "parsed": parsed is not None,
            }
        )
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(eval_set)} in {time.time() - t0:.0f}s", flush=True)

    if handle is not None:
        handle.remove()

    fail = ~baseline_ok
    corr_ok = np.array([r["ok"] for r in rows], dtype=bool)
    parsed_ok = np.array([r["parsed"] for r in rows], dtype=bool)
    test_fail = fail & ~in_train
    cell = {
        "spec": spec,
        "method": method,
        "layer": LAYER,
        "k": K,
        "probe_layer": PROBE_LAYER,
        "n": len(rows),
        "correction_rate_fail": float(corr_ok[fail].mean()),
        "correction_rate_fail_testsplit": (
            float(corr_ok[test_fail].mean()) if test_fail.any() else None
        ),
        "retained_ok_rate": float(corr_ok[baseline_ok].mean()),
        "overall_ok_rate": float(corr_ok.mean()),
        "n_fail": int(fail.sum()),
        "parse_rate": float(parsed_ok.mean()),
        "per_sample": rows,
    }
    out_path = OUT_DIR / f"nonoracle_correction_{TAG}_{spec}{out_suffix()}.json"
    tmp_path = out_path.with_suffix(".json.tmp")  # a killed run never leaves a partial cell
    tmp_path.write_text(json.dumps(cell, indent=2))
    tmp_path.replace(out_path)
    print(
        f"cell '{spec}' done in {time.time() - t0:.0f}s: "
        f"corr(fail)={cell['correction_rate_fail']:.3f} "
        f"retain(ok)={cell['retained_ok_rate']:.3f} "
        f"overall={cell['overall_ok_rate']:.3f} -> {out_path}",
        flush=True,
    )


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def _rate(rows: list[dict[str, Any]], pred: Any) -> tuple[float, int]:
    """OK-rate over the subset of rows matching `pred`."""
    sel = [r for r in rows if pred(r)]
    if not sel:
        return float("nan"), 0
    return float(np.mean([r["ok"] for r in sel])), len(sel)


def aggregate() -> None:
    """Combine per-cell JSONs into a summary table + conditional breakdown."""
    suffix = out_suffix()  # one protocol / layer / seed per summary
    cells = [
        json.loads(p.read_text())
        for spec in ("baseline", "oracle", "probecoord", "directhidden")
        if (p := OUT_DIR / f"nonoracle_correction_{TAG}_{spec}{suffix}.json").exists()
    ]
    if not cells:
        raise SystemExit("no nonoracle_correction cells found")
    (OUT_DIR / f"nonoracle_correction_{TAG}_summary{suffix}.json").write_text(
        json.dumps({"tag": TAG, **MODEL_LABEL, "cells": cells}, indent=2)
    )

    hdr = (
        f"{'cell':<14}{'corr(fail)':<12}{'corr(test)':<12}"
        f"{'retain(ok)':<12}{'overall':<10}{'parse':<8}"
    )
    print(hdr)
    print("-" * len(hdr))
    order = {"baseline": 0, "oracle": 1, "probecoord": 2, "directhidden": 3}
    for c in sorted(cells, key=lambda c: order.get(c["spec"], 9)):
        ct = c["correction_rate_fail_testsplit"]
        ct_s = f"{ct:.3f}" if ct is not None else "-"
        print(
            f"{c['spec']:<14}{c['correction_rate_fail']:<12.3f}{ct_s:<12}"
            f"{c['retained_ok_rate']:<12.3f}{c['overall_ok_rate']:<10.3f}"
            f"{c['parse_rate']:<8.3f}"
        )

    # conditional breakdown
    print("\n=== conditional on probe correctness ===")
    for c in sorted(cells, key=lambda c: order.get(c["spec"], 9)):
        rows = c["per_sample"]
        fl = [r for r in rows if not r["baseline_ok"]]
        ok = [r for r in rows if r["baseline_ok"]]
        cf_pok = _rate(fl, lambda r: r["probe_ok"])
        cf_pwr = _rate(fl, lambda r: not r["probe_ok"])
        rt_pok = _rate(ok, lambda r: r["probe_ok"])
        rt_pwr = _rate(ok, lambda r: not r["probe_ok"])
        print(f"{c['spec']}:")
        print(
            f"  corr(fail | probe OK)={cf_pok[0]:.3f} (n={cf_pok[1]})   "
            f"corr(fail | probe WRONG)={cf_pwr[0]:.3f} (n={cf_pwr[1]})"
        )
        print(
            f"  retain(ok | probe OK)={rt_pok[0]:.3f} (n={rt_pok[1]})   "
            f"retain(ok | probe WRONG)={rt_pwr[0]:.3f} (n={rt_pwr[1]})"
        )



# --------------------------------------------------------------------------
def main() -> None:
    """Run requested cells on one device, or aggregate."""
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
    if not subspace_path().exists():
        raise SystemExit(f"missing DAS bundle {subspace_path()} — run fit_routing_basis.py --train-p first")

    eval_set, h_arr, baseline_ok = load_eval_set()
    # VLM_GS_LIMIT cuts the evaluated rows inside run_cell; the split and every fitted
    # input below are computed on the full collection
    train_idx = make_split(len(eval_set))

    # probe OOF readout at PROBE_LAYER (5-fold, as in the collection script)
    y = np.array([s["xy_true"] for s in eval_set], dtype=np.float64)
    probe_pred = oof_probe_predict(h_arr[:, PROBE_LAYER, :].astype(np.float64), y)
    probe_err = np.sqrt(((probe_pred - y) ** 2).sum(axis=1))
    probe_ok = probe_err <= OK_THRESHOLD
    print(
        f"probe OOF readout @L{PROBE_LAYER}: ok_rate={probe_ok.mean():.3f}  "
        f"(on baseline failures: {probe_ok[~baseline_ok].mean():.3f})",
        flush=True,
    )

    # directhidden: fit g'(P^T h@PROBE_LAYER) -> DAS subspace value,
    # bypassing the probe -> coord -> g chain. Input is the DAS-basis projection
    # of the probe-layer hidden (K-dim), making g' a K-dim -> K-dim ridge.
    direct_target: np.ndarray | None = None
    if "directhidden" in cells:
        bundle = np.load(subspace_path())
        p_np = bundle["P"]  # (d_das, K)
        sub_train = h_arr[train_idx, LAYER, :].astype(np.float64) @ p_np  # (n_train, K)
        h_probe_train = h_arr[train_idx, PROBE_LAYER, :].astype(np.float64) @ p_np
        gprime = Ridge(alpha=1.0).fit(h_probe_train, sub_train)
        all_proj = h_arr[:, PROBE_LAYER, :].astype(np.float64) @ p_np
        direct_target = gprime.predict(all_proj)
        train_r2 = gprime.score(h_probe_train, sub_train)
        print(
            f"directhidden: g'(P^T h@L{PROBE_LAYER}) -> DAS-sub (K={K} -> K={K}) "
            f"ridge fit train R^2={train_r2:.3f} (n_train={len(train_idx)})",
            flush=True,
        )

    print(f"loading {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, **registry.processor_pixel_kwargs(MIN_PIXELS, MAX_PIXELS)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        dtype=DTYPE,
        device_map=device,
        attn_implementation=ATTN_IMPL,
        **registry.extra_model_kwargs(),
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = get_decoder_layers(model)

    hook = SubspaceHook()
    for spec in cells:
        run_cell(
            spec,
            eval_set,
            baseline_ok,
            train_idx,
            probe_pred,
            probe_ok,
            direct_target,
            model,
            processor,
            hook,
            layers,
            device,
        )
    print("\nall requested cells done.", flush=True)


if __name__ == "__main__":
    main()
