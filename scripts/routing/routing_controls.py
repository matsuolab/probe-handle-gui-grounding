"""Nonlinear coordinate writes into the handle, and their controls.

Loaders, split, prompt, hook, thresholds and file-name suffixes are those of
routing_writes.py, so the cells are comparable with its baseline / oracle /
probecoord / directhidden cells; `--aggregate` prints both families in one table.
P and the linear map g come from the routing bundle of fit_routing_basis.py; every
map below is fitted at run time on the routing training half.

Writes:

    oraclepe    coord-PE: z = g_pe(phi(c*)), a ridge map of a fixed 42-dimensional
                Fourier feature expansion phi of the coordinate into the subspace.
    routedrand  routed-random: the directhidden procedure of routing_writes.py on a
                random k=32 orthonormal subspace (g'_rand: P_r^T h@readout -> P_r^T h@L,
                written into P_r).

Controls of the coord-PE write (same ridge, training half and hook as
oraclepe; every fitted component sees the training half only):

    randpe[:r]     g_pe fitted to a random k=32 subspace and written there, at its
                   natural norm. Basis r=0 is this seed's routedrand basis; r=1,2
                   are further draws (files `randpe`, `randpe_b1`, `randpe_b2`).
    randpenm[:r]   randpe with the edit rescaled, at every step and on the same
                   incoming state h_t, to the norm the handle coord-PE edit would
                   have there: d_r * |d_D| / max(|d_r|, NORM_EPS). The reference
                   is the handle edit on this trajectory, not the norms the
                   oraclepe cell applied on its own trajectory.
    oraclepenm[:r] randpenm with d_r and d_D swapped.
    pcape, pcapenm randpe / randpenm on the top-k principal subspace of the layer-L
                   training states instead of a random one.
    probepe        probe-PE: g_pe (fitted on ground-truth coordinates, as in
                   oraclepe) evaluated at the probe-predicted coordinate.
    probecoordot   the bundle's linear g at the probe prediction: probe-coord with
                   the probe fitted inside the routing training half.
    constpe        g_pe at the best constant point of the training half.
    constpefail    the same with the constant tuned on the training half's failures.
    shufpe         g_pe at another sample's ground-truth coordinate (a derangement).
    oraclepe_rt    oraclepe again in this run's environment, logging its run-time
                   edit norms.

The probe of the probe* cells never sees the held-out half: held-out samples are
predicted by a ridge fitted on the whole training half, training samples by 5-fold
cross-fitting inside it. Every cell logs, per forward step, the state norm and the
applied edit norm (plus the natural and reference norms for the *nm cells), the
generation length and the generated text.

Environment: as routing_writes.py (VLM_GS_LAYER, VLM_GS_PROBE_LAYER, VLM_GS_SEED,
VLM_GS_COORD_MODE, VLM_GS_LIMIT, ...). With VLM_GS_COORD_MODE=bbox the prompt and
the parser use the bounding-box format and file names carry `_bbox`.

Usage:
    uv run python scripts/routing/routing_controls.py cuda:0 oraclepe routedrand
    uv run python scripts/routing/routing_controls.py cuda:0 oraclepe_rt randpe randpenm probepe probecoordot
    uv run python scripts/routing/routing_controls.py cpu --fit-only randpe:1 probepe
    uv run python scripts/routing/routing_controls.py cuda:0 --aggregate
Output: <RESULTS_DIR>/artifacts/probe/routing_controls_{TAG}_{cell}{suffix}.json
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
TAG = os.environ.get("VLM_GS_TAG", "qwen25vl_base")
COORD_MODE = os.environ.get("VLM_GS_COORD_MODE", "point")  # point | bbox (OS-Atlas) | xmlpoint
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID
MAX_NEW_TOKENS = registry.max_new_tokens(64)

LAYER = int(os.environ.get("VLM_GS_LAYER", "19"))  # DAS subspace layer
K = 32
PROBE_LAYER = int(os.environ.get("VLM_GS_PROBE_LAYER", "25"))  # readout layer
TEST_FRAC = 0.50  # must match fit_routing_basis.py (the bundle's train split)
SPLIT_SEED = int(os.environ.get("VLM_GS_SEED", "0"))

# coord-PE map
PE_OCTAVES = 10  # Fourier features sin/cos(2^o * pi * v), o = 0..9
VAL_FRAC = 0.15  # validation cut of the training half (fit statistics)

# control cells
NORM_EPS = 1e-6  # floor on |d_r| when rescaling the randpenm edit
PROBE_ALPHA = 1.0  # ridge penalty of the probe, as in the collection script
N_SPLITS = 5
CONST_GRID = np.linspace(0.0, 1.0, 51)  # best-constant prior search grid

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")


# --------------------------------------------------------------------------
# data prep (as in routing_writes.py)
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


def subspace_path() -> Path:
    """Path of the routing bundle saved by fit_routing_basis.py --train-p."""
    if SPLIT_SEED == 0:
        return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}.npz"
    return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}_seed{SPLIT_SEED}.npz"


def out_suffix() -> str:
    """Filename suffix — the rule of routing_writes.py (+ a marker for VLM_GS_LIMIT runs)."""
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
# coord-PE map
# --------------------------------------------------------------------------
def pe_features(xy: np.ndarray) -> np.ndarray:
    """NeRF-style positional encoding of (N, 2) coords -> (N, 2 + 4*OCTAVES)."""
    feats = [xy]
    for o in range(PE_OCTAVES):
        w = (2.0**o) * np.pi
        feats.append(np.sin(w * xy))
        feats.append(np.cos(w * xy))
    return np.concatenate(feats, axis=1)


def _val_split(n_train: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic fit/val partition of the train indices (positions)."""
    rng = np.random.default_rng(SPLIT_SEED + 21)
    perm = rng.permutation(n_train)
    n_val = max(1, round(n_train * VAL_FRAC))
    return perm[n_val:], perm[:n_val]


def _r2(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = ((y - pred) ** 2).sum(axis=0)
    ss_tot = ((y - y.mean(axis=0, keepdims=True)) ** 2).sum(axis=0) + 1e-12
    return float((1.0 - ss_res / ss_tot).mean())


def fit_oracle_pe(y_train: np.ndarray, sub_train: np.ndarray) -> tuple[Any, dict[str, float]]:
    """Ridge on PE features -> subspace values; returns predictor + val R^2."""
    fit_pos, val_pos = _val_split(len(y_train))
    x = pe_features(y_train)
    m = Ridge(alpha=1.0).fit(x[fit_pos], sub_train[fit_pos])
    stats = {
        "val_r2": _r2(sub_train[val_pos], m.predict(x[val_pos])),
        "fit_r2": _r2(sub_train[fit_pos], m.predict(x[fit_pos])),
    }
    m_full = Ridge(alpha=1.0).fit(x, sub_train)
    return (lambda xy: m_full.predict(pe_features(np.asarray(xy)[None, :]))[0]), stats


# --------------------------------------------------------------------------
# control-cell ingredients
# --------------------------------------------------------------------------
def cell_name(spec: str) -> tuple[str, int]:
    """'randpe:2' -> ('randpe_b2', 2); a spec without an index is basis 0."""
    kind, _, index = spec.partition(":")
    r = int(index) if index else 0
    return (kind if r == 0 else f"{kind}_b{r}"), r


def random_basis(dim: int, index: int) -> np.ndarray:
    """Random orthonormal (dim, K) basis; index 0 is this seed's routedrand basis."""
    g = torch.Generator().manual_seed(SPLIT_SEED + 11 + 100 * index)
    q, _ = torch.linalg.qr(torch.randn(dim, K, generator=g))
    return q.numpy().astype(np.float64)


def pca_basis(h_train: np.ndarray) -> np.ndarray:
    """Top-K principal directions (dim, K) of the layer-L states of the train split."""
    centred = h_train - h_train.mean(axis=0, keepdims=True)
    return np.linalg.svd(centred, full_matrices=False)[2][:K].T


def outer_train_probe(h_probe: np.ndarray, y: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Ridge probe read-out that never sees the held-out half (clipped to [0,1]).

    Held-out samples: one ridge fitted on the whole train split. Train samples:
    5-fold cross-fitting inside the train split. (routing_writes.py cross-fits over all
    samples, so its prediction for a held-out sample is fitted on held-out ones.)
    """
    pred = np.zeros_like(y)
    held = np.setdiff1d(np.arange(len(y)), train_idx)
    full = Ridge(alpha=PROBE_ALPHA).fit(h_probe[train_idx], y[train_idx])
    pred[held] = full.predict(h_probe[held])
    kf = KFold(n_splits=min(N_SPLITS, len(train_idx)), shuffle=True, random_state=42)
    for tr, te in kf.split(train_idx):
        m = Ridge(alpha=PROBE_ALPHA).fit(h_probe[train_idx[tr]], y[train_idx[tr]])
        pred[train_idx[te]] = m.predict(h_probe[train_idx[te]])
    return np.clip(pred, 0.0, 1.0)


def best_constant(y: np.ndarray) -> np.ndarray:
    """Grid point maximising hit@OK_THRESHOLD on y (the location prior)."""
    best, arg = -1.0, np.zeros(2)
    for gx in CONST_GRID:
        for gy in CONST_GRID:
            hit = float(
                (np.sqrt(((y - np.array([gx, gy])) ** 2).sum(axis=1)) <= OK_THRESHOLD).mean()
            )
            if hit > best:
                best, arg = hit, np.array([gx, gy])
    return arg


# --------------------------------------------------------------------------
# subspace hook (the edit of routing_writes.py, plus per-step logging and norm matching)
# --------------------------------------------------------------------------
class SubspaceHook:
    """Forward hook that sets the layer-L subspace component to a target.

    With `ref_proj` / `ref_target` set, the edit d becomes d * |d_ref| / max(|d|, NORM_EPS),
    d_ref = P_ref (ref_target - P_ref^T h) on the same state.
    `steps` collects [|h|, |applied edit|, |natural edit|, |reference edit|] per call;
    the norms are those of the float32 edit, before the cast back to the model dtype.
    """

    def __init__(self) -> None:
        self.proj: torch.Tensor | None = None
        self.target_sub: torch.Tensor | None = None
        self.ref_proj: torch.Tensor | None = None
        self.ref_target: torch.Tensor | None = None
        self.mode = "ar"
        self.enabled = False
        self.steps: list[list[float]] = []

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        if not self.enabled:
            return None
        hs = output[0]
        idx = [hs.shape[1] - 1]
        h_orig = hs[0, idx, :].float()
        diff = self.target_sub.unsqueeze(0) - h_orig @ self.proj  # type: ignore
        delta = diff @ self.proj.t()  # type: ignore[union-attr]
        natural = float(delta.norm())
        reference = float("nan")
        if self.ref_proj is not None:
            ref_diff = self.ref_target.unsqueeze(0) - h_orig @ self.ref_proj  # type: ignore
            reference = float((ref_diff @ self.ref_proj.t()).norm())
            delta = delta * (reference / max(natural, NORM_EPS))
        h_new = h_orig + delta
        self.steps.append([float(h_orig.norm()), float(delta.norm()), natural, reference])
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
) -> tuple[tuple[float, float] | None, str, int]:
    """Autoregressive generation of `sample` (hook decides if/how to patch).

    Returns the parsed click, the generated text and the number of generated tokens.
    """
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
    gen_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
    return parse_xy(gen_text), gen_text, len(gen_ids)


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
    proj: torch.Tensor,
    target_fn: Any,
    fit_stats: dict[str, Any],
    model: Any,
    processor: Any,
    hook: SubspaceHook,
    layers: Any,
    device: str,
    ref: tuple[torch.Tensor, Any] | None = None,
    extra_fn: Any = None,
) -> None:
    """One injection cell over all samples: target_fn(i) -> subspace target.

    ref = (P_ref, ref_target_fn) sets the reference edit of SubspaceHook;
    extra_fn(i) adds per-sample fields to the output rows.
    """
    print(f"\n=== cell '{spec}' ===", flush=True)
    t0 = time.time()
    handle = layers[LAYER].register_forward_hook(hook)

    in_train = np.zeros(len(eval_set), dtype=bool)
    in_train[train_idx] = True
    eval_set, baseline_ok, in_train = limit_rows(eval_set, baseline_ok, in_train)

    rows: list[dict[str, Any]] = []
    for i, s in enumerate(eval_set):
        target_np = target_fn(i)
        hook.proj = proj
        hook.target_sub = torch.tensor(target_np, dtype=torch.float32, device=device)
        hook.ref_proj = hook.ref_target = None
        if ref is not None:
            hook.ref_proj = ref[0]
            hook.ref_target = torch.tensor(ref[1](i), dtype=torch.float32, device=device)
        hook.mode = "ar"
        hook.steps = []
        hook.enabled = True
        parsed, gen_text, n_gen = generate(processor, model, s, device)
        hook.enabled = False
        steps = np.array(hook.steps, dtype=np.float64)  # (n_forward, 4)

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
                "gen": list(parsed) if parsed is not None else None,
                "err": err,
                "ok": bool(ok),
                "parsed": parsed is not None,
                "gen_text": gen_text[:120],
                "n_gen_tokens": n_gen,
                "h_norm": [round(v, 3) for v in steps[:, 0]],
                "edit_norm": [round(v, 4) for v in steps[:, 1]],
            }
        )
        if ref is not None:
            rows[-1]["edit_norm_natural"] = [round(v, 4) for v in steps[:, 2]]
            rows[-1]["edit_norm_reference"] = [round(v, 4) for v in steps[:, 3]]
        if extra_fn is not None:
            rows[-1].update(extra_fn(i))
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(eval_set)} in {time.time() - t0:.0f}s", flush=True)

    handle.remove()

    fail = ~baseline_ok
    corr_ok = np.array([r["ok"] for r in rows], dtype=bool)
    parsed_ok = np.array([r["parsed"] for r in rows], dtype=bool)
    test_fail = fail & ~in_train

    def norm_summary(mask: np.ndarray) -> dict[str, float]:
        sel = [r for r, m in zip(rows, mask, strict=True) if m and r["edit_norm"]]
        if not sel:
            return {}
        out = {
            "first_step_median": float(np.median([r["edit_norm"][0] for r in sel])),
            "per_step_median": float(np.median([np.mean(r["edit_norm"]) for r in sel])),
            "cumulative_median": float(np.median([np.sum(r["edit_norm"]) for r in sel])),
            "first_step_relative_median": float(
                np.median([r["edit_norm"][0] / r["h_norm"][0] for r in sel])
            ),
            "n_gen_tokens_mean": float(np.mean([r["n_gen_tokens"] for r in sel])),
        }
        if ref is not None:
            for key in ("edit_norm_natural", "edit_norm_reference"):
                out[f"{key}_first_step_median"] = float(np.median([r[key][0] for r in sel]))
        return out

    cell = {
        "spec": spec,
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
        "parse_rate_fail_testsplit": float(parsed_ok[test_fail].mean())
        if test_fail.any()
        else None,
        "edit_norms_all": norm_summary(np.ones(len(rows), dtype=bool)),
        "edit_norms_fail_testsplit": norm_summary(test_fail),
        "fit_stats": fit_stats,
        "per_sample": rows,
    }
    out_path = OUT_DIR / f"routing_controls_{TAG}_{spec}{out_suffix()}.json"
    tmp_path = out_path.with_suffix(".json.tmp")  # a killed run never leaves a partial cell
    tmp_path.write_text(json.dumps(cell, indent=2))
    tmp_path.replace(out_path)
    print(
        f"cell '{spec}' done in {time.time() - t0:.0f}s: "
        f"corr(fail)={cell['correction_rate_fail']:.3f} "
        f"corr(test)={cell['correction_rate_fail_testsplit']} "
        f"retain(ok)={cell['retained_ok_rate']:.3f} -> {out_path}",
        flush=True,
    )


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def aggregate() -> None:
    """One table: the cells of routing_writes.py and the cells of this script.

    The table prints each cell's stored summary.
    """
    suffix = out_suffix()
    rows: list[tuple[str, dict[str, Any]]] = []
    for spec in ("baseline", "oracle", "probecoord", "directhidden"):
        p = OUT_DIR / f"nonoracle_correction_{TAG}_{spec}{suffix}.json"
        if p.exists():
            rows.append((f"writes:{spec}", json.loads(p.read_text())))
    # exact names only: with an empty suffix a glob would also match the _bbox / _seed /
    # ScreenSpot files of the same tag and silently overwrite the dictionary entries
    specs = [
        "oraclepe", "oraclepe_rt", "routedrand",
        "randpe", "randpe_b1", "randpe_b2", "randpenm", "randpenm_b1", "randpenm_b2",
        "pcape", "pcapenm", "oraclepenm", "oraclepenm_b1", "oraclepenm_b2",
        "probepe", "probecoordot", "constpe", "constpefail", "shufpe",
    ]  # fmt: skip
    for spec in specs:
        p = OUT_DIR / f"routing_controls_{TAG}_{spec}{suffix}.json"
        if p.exists():
            rows.append((f"ctrl:{spec}", json.loads(p.read_text())))
    if not rows:
        raise SystemExit("no cells found")

    summary = {"tag": TAG, "layer": LAYER, "cells": {name: c for name, c in rows}}
    out_json = OUT_DIR / f"routing_controls_{TAG}_summary{suffix}.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_json}\n", flush=True)

    hdr = (
        f"{'cell':<18}{'corr(fail)':<12}{'corr(test)':<12}"
        f"{'retain(ok)':<12}{'overall':<10}{'parse':<8}{'fit'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, c in rows:
        ct = c.get("correction_rate_fail_testsplit")
        ct_s = f"{ct:.3f}" if ct is not None else "-"
        fs = c.get("fit_stats") or {}
        fit_s = f"val_r2={fs['val_r2']:.3f}" if isinstance(fs, dict) and "val_r2" in fs else ""
        print(
            f"{name:<18}{c['correction_rate_fail']:<12.3f}{ct_s:<12}"
            f"{c['retained_ok_rate']:<12.3f}{c['overall_ok_rate']:<10.3f}"
            f"{c['parse_rate']:<8.3f}{fit_s}"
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

    fit_only = "--fit-only" in args  # fit every map and print its stats; no model, no generation
    args = [a for a in args if a != "--fit-only"]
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
    in_train = np.zeros(len(eval_set), dtype=bool)
    in_train[train_idx] = True
    test_fail = ~baseline_ok & ~in_train

    bundle = np.load(subspace_path())
    p_np = bundle["P"].astype(np.float64)  # (d, K)
    y_all = np.array([s["xy_true"] for s in eval_set], dtype=np.float64)
    h_layer = h_arr[:, LAYER, :].astype(np.float64)
    sub_all = h_layer @ p_np  # (N, K) true subspace values
    y_train, sub_train = y_all[train_idx], sub_all[train_idx]

    # linear-g val R^2 for reference (the bundle's g, re-evaluated on our val cut)
    fit_pos, val_pos = _val_split(len(train_idx))
    g_lin = Ridge(alpha=1.0).fit(y_train[fit_pos], sub_train[fit_pos])
    lin_val_r2 = _r2(sub_train[val_pos], g_lin.predict(y_train[val_pos]))
    print(f"linear g (rank-2) val R^2 = {lin_val_r2:.3f}", flush=True)

    model = processor = layers = None
    if not fit_only:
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
        layers = get_decoder_layers(model)
    hook = SubspaceHook()
    proj_das = torch.tensor(p_np, dtype=torch.float32, device=device)

    def launch(
        name: str,
        proj: torch.Tensor,
        target_fn: Any,
        stats: dict[str, Any],
        ref: tuple[torch.Tensor, Any] | None = None,
        extra_fn: Any = None,
    ) -> None:
        print(f"{name} fit: {stats}", flush=True)
        if fit_only:
            return
        run_cell(
            name,
            eval_set,
            baseline_ok,
            train_idx,
            proj,
            target_fn,
            stats,
            model,
            processor,
            hook,
            layers,
            device,
            ref=ref,
            extra_fn=extra_fn,
        )

    def true_xy(i: int) -> list[float]:
        return eval_set[i]["xy_true"]

    # coord-PE map into the DAS subspace (oraclepe and the cells that reuse it)
    pe_das, pe_das_stats = fit_oracle_pe(y_train, sub_train)
    pe_das_stats["linear_g_val_r2"] = lin_val_r2

    def control_pe(basis: np.ndarray) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        """A control basis, its coord-PE map (oraclepe's fit) and the fit stats."""
        pred, stats = fit_oracle_pe(y_train, (h_layer @ basis)[train_idx])
        centred = h_layer[train_idx] - h_layer[train_idx].mean(axis=0, keepdims=True)
        stats["frac_layer_variance_in_subspace"] = float(
            ((centred @ basis) ** 2).sum() / (centred**2).sum()
        )
        return torch.tensor(basis, dtype=torch.float32, device=device), pred, stats

    def random_pe(index: int) -> tuple[torch.Tensor, Any, dict[str, Any]]:
        proj, pred, stats = control_pe(random_basis(h_arr.shape[2], index))
        stats["rand_seed"] = SPLIT_SEED + 11 + 100 * index
        return proj, pred, stats

    probe_cache: list[np.ndarray] = []

    def probe_pred() -> np.ndarray:
        if not probe_cache:
            probe_cache.append(
                outer_train_probe(h_arr[:, PROBE_LAYER, :].astype(np.float64), y_all, train_idx)
            )
        return probe_cache[0]

    def probe_stats(pred: np.ndarray) -> dict[str, Any]:
        ok = np.sqrt(((pred - y_all) ** 2).sum(axis=1)) <= OK_THRESHOLD
        return {
            "probe_layer": PROBE_LAYER,
            "probe_protocol": "outer_train (held-out: fit on train split; train: 5-fold inside)",
            "probe_ok_rate": float(ok.mean()),
            "probe_ok_rate_fail_testsplit": float(ok[test_fail].mean())
            if test_fail.any()
            else None,
        }

    def probe_extra(i: int) -> dict[str, Any]:
        pred = probe_pred()[i]
        return {
            "probe_pred": [float(v) for v in pred],
            "probe_ok": bool(np.linalg.norm(pred - y_all[i]) <= OK_THRESHOLD),
        }

    for spec in cells:
        kind, index = spec.partition(":")[0], cell_name(spec)[1]
        name = cell_name(spec)[0]
        if kind in ("oraclepe", "oraclepe_rt"):
            launch(name, proj_das, lambda i: pe_das(true_xy(i)), dict(pe_das_stats))
        elif kind == "routedrand":
            pr_np = random_basis(h_arr.shape[2], 0)
            sub_r_all = h_layer @ pr_np
            probe_r_all = h_arr[:, PROBE_LAYER, :].astype(np.float64) @ pr_np
            gpr = Ridge(alpha=1.0).fit(probe_r_all[train_idx], sub_r_all[train_idx])
            targets = gpr.predict(probe_r_all)
            stats = {
                "rand_seed": SPLIT_SEED + 11,
                "gprime_train_r2": float(gpr.score(probe_r_all[train_idx], sub_r_all[train_idx])),
            }
            proj_rand = torch.tensor(pr_np, dtype=torch.float32, device=device)
            launch(name, proj_rand, lambda i, t=targets: t[i].astype(np.float64), stats)
        elif kind in ("randpe", "randpenm"):
            proj_rand, pred, stats = random_pe(index)
            ref = (proj_das, lambda i: pe_das(true_xy(i))) if kind == "randpenm" else None
            launch(name, proj_rand, lambda i, f=pred: f(true_xy(i)), stats, ref=ref)
        elif kind in ("pcape", "pcapenm"):
            proj_pca, pred, stats = control_pe(pca_basis(h_layer[train_idx]))
            ref = (proj_das, lambda i: pe_das(true_xy(i))) if kind == "pcapenm" else None
            launch(name, proj_pca, lambda i, f=pred: f(true_xy(i)), stats, ref=ref)
        elif kind == "oraclepenm":
            # the converse match
            proj_rand, pred, stats = random_pe(index)
            stats = {**pe_das_stats, "reference": stats}
            ref = (proj_rand, lambda i, f=pred: f(true_xy(i)))
            launch(name, proj_das, lambda i: pe_das(true_xy(i)), stats, ref=ref)
        elif kind == "probepe":
            stats = {**pe_das_stats, **probe_stats(probe_pred())}
            launch(name, proj_das, lambda i: pe_das(probe_pred()[i]), stats, extra_fn=probe_extra)
        elif kind == "probecoordot":
            g_coef, g_icpt = bundle["g_coef"].astype(np.float64), bundle["g_intercept"]
            launch(
                name,
                proj_das,
                lambda i, c=g_coef, b=g_icpt: c @ probe_pred()[i] + b,
                probe_stats(probe_pred()),
                extra_fn=probe_extra,
            )
        elif kind in ("constpe", "constpefail"):
            const = best_constant(
                y_train if kind == "constpe" else y_train[~baseline_ok[train_idx]]
            )
            near = np.sqrt(((y_all - const) ** 2).sum(axis=1)) <= OK_THRESHOLD
            stats = {
                **pe_das_stats,
                "constant": [float(v) for v in const],
                "prior_hit_fail_testsplit": float(near[test_fail].mean())
                if test_fail.any()
                else None,
            }
            launch(name, proj_das, lambda i, c=const: pe_das(c), stats)
        elif kind == "shufpe":
            order = np.random.default_rng(SPLIT_SEED + 41).permutation(len(eval_set))
            donor = np.empty(len(eval_set), dtype=int)
            donor[order] = np.roll(order, -1)  # a derangement: nobody donates to themselves
            d_dist = np.sqrt(((y_all[donor] - y_all) ** 2).sum(axis=1))
            stats = {
                **pe_das_stats,
                "donor_within_tau_fail_testsplit": (
                    float((d_dist[test_fail] <= OK_THRESHOLD).mean()) if test_fail.any() else None
                ),
            }
            launch(
                name,
                proj_das,
                lambda i, d=donor: pe_das(y_all[d[i]]),
                stats,
                extra_fn=lambda i, d=donor, dd=d_dist: {
                    "donor_idx": int(d[i]),
                    "donor_dist": float(dd[i]),
                },
            )
        else:
            raise SystemExit(f"unknown cell: {spec}")
    print("\nall requested cells done.", flush=True)


if __name__ == "__main__":
    main()
