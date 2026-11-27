"""Corrupted-coordinate controls for the linear write g.

Feeds the linear map g of the routing bundle a deliberately wrong coordinate and
writes g(.) into the handle with the hook of routing_writes.py, to test whether a
repair depends on the written coordinate being correct. P and g are loaded from
the seed-0 routing bundle of fit_routing_basis.py; no DAS training happens here.

Cells:
    baseline    no write.
    oracle      write g(c*), the ground-truth coordinate.
    probecoord  write g(c_hat), the cross-fitted probe prediction.
    halfshift   write g(((x+.5)%1, (y+.5)%1)): a structured wrong coordinate.
    random      write g(uniform random coordinate) (3 draws per sample, averaged).
    donor       write g(another sample's ground-truth coordinate), chosen by a
                fixed-point-free permutation (seed 0).

Environment: VLM_GS_MODEL_ID / VLM_GS_TAG / VLM_GS_COORD_MODE (point | bbox),
VLM_GS_LAYER (handle layer of the bundle), VLM_GS_PROBE_LAYER (readout layer).

Usage:
    uv run python scripts/routing/corrupted_coordinate_controls.py cuda:0 baseline oracle \
        probecoord halfshift random donor
    uv run python scripts/routing/corrupted_coordinate_controls.py cuda:0 --aggregate
Output: <RESULTS_DIR>/artifacts/probe/corrupt_injection_{TAG}_{cell}.json (+ _summary.json)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transformers import AutoModelForImageTextToText, AutoProcessor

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
COORD_MODE = os.environ.get("VLM_GS_COORD_MODE", "point")  # point | bbox (OS-Atlas)
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID  # Euclidean, cropped frame
MAX_NEW_TOKENS = 64
PROBE_ALPHA = 1.0
N_SPLITS = 5

LAYER = int(os.environ.get("VLM_GS_LAYER", "19"))  # DAS subspace layer
K = 32  # DAS subspace dim — must match the routing bundle
PROBE_LAYER = int(os.environ.get("VLM_GS_PROBE_LAYER", "25"))  # readout layer
TEST_FRAC = 0.50  # must match fit_routing_basis.py (the bundle's train split)
SPLIT_SEED = 0
N_RANDOM_DRAWS = 3  # MC draws per sample for the 'random' cell
RANDOM_SEED_BASE = 2000
DONOR_SEED = 0
N_BOOT = 10000
CI_SEED = 0

CELLS = ("baseline", "oracle", "probecoord", "halfshift", "random", "donor")
POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")


# ==========================================================================
# data prep (as in routing_writes.py)
# ==========================================================================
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
    """Grounding prompt — point format (Qwen) or bbox (OS-Atlas)."""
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
    """Parse the click point — point '(x,y)' or bbox centre."""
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
        baseline_ok.append(bool(row["ok"]))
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
    return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}.npz"


def derangement(n: int, seed: int) -> np.ndarray:
    """A permutation with no fixed point (each sample maps to a different one)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fixed = np.where(perm == np.arange(n))[0]
    if len(fixed) == 1:
        j = 0 if fixed[0] != 0 else 1
        perm[fixed[0]], perm[j] = perm[j], perm[fixed[0]]
    elif len(fixed) > 1:
        perm[fixed] = perm[np.roll(fixed, 1)]
    if np.any(perm == np.arange(n)):
        raise RuntimeError("derangement still has a fixed point")
    return perm


# ==========================================================================
# subspace hook (as in routing_writes.py)
# ==========================================================================
class SubspaceHook:
    """Forward hook: h' = h + P (target_sub - P^T h) at the last position."""

    def __init__(self) -> None:
        self.proj: torch.Tensor | None = None
        self.target_sub: torch.Tensor | None = None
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


# ==========================================================================
# injected coordinates per cell
# ==========================================================================
def injected_coords(
    spec: str,
    i: int,
    eval_set: list[dict[str, Any]],
    probe_pred: np.ndarray,
    donor_perm: np.ndarray,
) -> list[list[float]]:
    """Coordinate(s) to inject for sample i in cell `spec` (empty for baseline)."""
    xy = eval_set[i]["xy_true"]
    if spec == "baseline":
        return []
    if spec == "oracle":
        return [[float(xy[0]), float(xy[1])]]
    if spec == "probecoord":
        return [[float(v) for v in probe_pred[i]]]
    if spec == "halfshift":
        return [[(xy[0] + 0.5) % 1.0, (xy[1] + 0.5) % 1.0]]
    if spec == "donor":
        d = eval_set[int(donor_perm[i])]["xy_true"]
        return [[float(d[0]), float(d[1])]]
    if spec == "random":
        rng = np.random.default_rng(RANDOM_SEED_BASE + i)
        return [[float(rng.random()), float(rng.random())] for _ in range(N_RANDOM_DRAWS)]
    raise SystemExit(f"unknown cell: {spec}")


# ==========================================================================
# cell runner
# ==========================================================================
def run_cell(
    spec: str,
    eval_set: list[dict[str, Any]],
    baseline_ok: np.ndarray,
    train_idx: np.ndarray,
    probe_pred: np.ndarray,
    donor_perm: np.ndarray,
    g_coef: np.ndarray | None,
    g_intercept: np.ndarray | None,
    proj: torch.Tensor | None,
    model: Any,
    processor: Any,
    hook: SubspaceHook,
    layers: Any,
    device: str,
) -> None:
    """Run one corruption cell over all samples; write the per-cell JSON."""
    print(f"\n=== cell '{spec}' ===", flush=True)
    t0 = time.time()
    handle = None
    if spec != "baseline":
        handle = layers[LAYER].register_forward_hook(hook)

    def g_predict(xy: list[float]) -> np.ndarray:
        return g_coef @ np.asarray(xy, dtype=np.float64) + g_intercept  # type: ignore

    in_train = np.zeros(len(eval_set), dtype=bool)
    in_train[train_idx] = True

    rows: list[dict[str, Any]] = []
    for i, s in enumerate(eval_set):
        coords = injected_coords(spec, i, eval_set, probe_pred, donor_perm)
        draw_oks: list[bool] = []
        draw_gens: list[list[float] | None] = []
        n_draws = max(1, len(coords))
        for draw in range(n_draws):
            if spec == "baseline":
                hook.enabled = False
            else:
                hook.proj = proj
                hook.target_sub = torch.tensor(
                    g_predict(coords[draw]), dtype=torch.float32, device=device
                )
                hook.enabled = True
            parsed = generate(processor, model, s, device)
            hook.enabled = False
            if parsed is not None:
                err = float(np.linalg.norm(np.array(parsed) - np.array(s["xy_true"])))
                draw_oks.append(err <= OK_THRESHOLD)
            else:
                draw_oks.append(False)
            draw_gens.append(list(parsed) if parsed is not None else None)

        rows.append(
            {
                "idx": i,
                "task_id": s["task_id"],
                "baseline_ok": bool(baseline_ok[i]),
                "in_train_split": bool(in_train[i]),
                "inject_coords": coords,
                "donor_task_id": (
                    eval_set[int(donor_perm[i])]["task_id"] if spec == "donor" else None
                ),
                "gens": draw_gens,
                "oks": [bool(v) for v in draw_oks],
                "ok": float(np.mean(draw_oks)),
                "parse_rate": float(np.mean([g is not None for g in draw_gens])),
            }
        )
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(eval_set)} in {time.time() - t0:.0f}s", flush=True)

    if handle is not None:
        handle.remove()

    fail = ~baseline_ok
    ok = np.array([r["ok"] for r in rows], dtype=np.float64)
    parse = np.array([r["parse_rate"] for r in rows], dtype=np.float64)
    test_fail = fail & ~in_train
    cell = {
        "spec": spec,
        "layer": LAYER,
        "k": K,
        "probe_layer": PROBE_LAYER,
        "n_random_draws": N_RANDOM_DRAWS if spec == "random" else 1,
        "n": len(rows),
        "n_fail": int(fail.sum()),
        "correction_rate_fail": float(ok[fail].mean()),
        "correction_rate_fail_testsplit": (
            float(ok[test_fail].mean()) if test_fail.any() else None
        ),
        "retained_ok_rate": float(ok[baseline_ok].mean()),
        "overall_ok_rate": float(ok.mean()),
        "parse_rate": float(parse.mean()),
        "per_sample": rows,
    }
    out_path = OUT_DIR / f"corrupt_injection_{TAG}_{spec}.json"
    out_path.write_text(json.dumps(cell, indent=2))
    print(
        f"cell '{spec}' done in {time.time() - t0:.0f}s: "
        f"corr(fail)={cell['correction_rate_fail']:.3f} "
        f"retain(ok)={cell['retained_ok_rate']:.3f} "
        f"overall={cell['overall_ok_rate']:.3f} -> {out_path}",
        flush=True,
    )


# ==========================================================================
# aggregation
# ==========================================================================
def _f(v: Any) -> float | None:
    """JSON-safe float (NaN -> None)."""
    if v is None:
        return None
    v = float(v)
    return None if np.isnan(v) else v


def ci(fn: Callable[[np.ndarray], float], n: int) -> dict[str, float | None]:
    """Bootstrap point estimate + 95% CI of `fn` over n resampled units."""
    rng = np.random.default_rng(CI_SEED)
    point = fn(np.arange(n))
    boots = np.array([fn(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    if np.all(np.isnan(boots)):
        return {"point": _f(point), "lo": None, "hi": None}
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"point": _f(point), "lo": _f(lo), "hi": _f(hi)}


def aggregate() -> None:
    """Combine per-cell JSONs into a summary with bootstrap CIs + paired diffs."""
    cells = {}
    for spec in CELLS:
        p = OUT_DIR / f"corrupt_injection_{TAG}_{spec}.json"
        if p.exists():
            cells[spec] = json.loads(p.read_text())
    if not cells:
        raise SystemExit("no corrupt_injection cells found")

    # per-sample failure-conditional correction, aligned by index across cells.
    any_cell = next(iter(cells.values()))
    rows0 = any_cell["per_sample"]
    fail = np.array([not r["baseline_ok"] for r in rows0], dtype=bool)
    ok_by_spec = {
        spec: np.array([r["ok"] for r in c["per_sample"]], dtype=np.float64)
        for spec, c in cells.items()
    }
    n = len(rows0)

    per_cell: dict[str, Any] = {}
    for spec, okv in ok_by_spec.items():
        per_cell[spec] = {
            "correction_rate_fail": ci(
                lambda idx, v=okv: (
                    float(v[idx][fail[idx]].mean()) if fail[idx].any() else float("nan")
                ),
                n,
            ),
            "retained_ok_rate": ci(
                lambda idx, v=okv: (
                    float(v[idx][~fail[idx]].mean()) if (~fail[idx]).any() else float("nan")
                ),
                n,
            ),
        }

    contrasts = [
        ("probecoord - halfshift", "probecoord", "halfshift"),
        ("probecoord - random", "probecoord", "random"),
        ("probecoord - donor", "probecoord", "donor"),
        ("oracle - random", "oracle", "random"),
        ("oracle - halfshift", "oracle", "halfshift"),
        ("oracle - baseline", "oracle", "baseline"),
    ]
    diffs: dict[str, Any] = {}
    for label, sa, sb in contrasts:
        if sa not in ok_by_spec or sb not in ok_by_spec:
            continue
        va, vb = ok_by_spec[sa], ok_by_spec[sb]
        d = ci(
            lambda idx, va=va, vb=vb: (
                float(va[idx][fail[idx]].mean() - vb[idx][fail[idx]].mean())
                if fail[idx].any()
                else float("nan")
            ),
            n,
        )
        # stored flag: True when the interval lies above zero
        d["significant"] = bool(d["lo"] is not None and d["lo"] > 0)
        diffs[label] = d

    summary = {
        "tag": TAG,
        **MODEL_LABEL,
        "n": n,
        "n_fail": int(fail.sum()),
        "n_boot": N_BOOT,
        "per_cell": per_cell,
        "paired_diffs": diffs,
    }
    out_path = OUT_DIR / f"corrupt_injection_{TAG}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_path}\n", flush=True)

    def fmt(c: dict[str, float | None]) -> str:
        if c.get("point") is None:
            return "-"
        lo = "?" if c.get("lo") is None else f"{c['lo']:.3f}"
        hi = "?" if c.get("hi") is None else f"{c['hi']:.3f}"
        return f"{c['point']:.3f} [{lo}, {hi}]"

    print(f"{'cell':<14}{'corr(fail)':<24}{'retain(ok)':<24}")
    print("-" * 62)
    for spec in CELLS:
        if spec in per_cell:
            v = per_cell[spec]
            print(f"{spec:<14}{fmt(v['correction_rate_fail']):<24}{fmt(v['retained_ok_rate']):<24}")
    print("\n--- paired differences (failure-conditional, shared resample) ---")
    for label, v in diffs.items():
        print(f"  {label:<26} {fmt(v)}")


# ==========================================================================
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
    for spec in cells:
        if spec not in CELLS:
            raise SystemExit(f"unknown cell '{spec}'; choose from {CELLS}")
    if not subspace_path().exists():
        raise SystemExit(f"missing DAS bundle {subspace_path()} — run fit_routing_basis.py --train-p first")

    eval_set, h_arr, baseline_ok = load_eval_set()
    train_idx = make_split(len(eval_set))
    donor_perm = derangement(len(eval_set), DONOR_SEED)

    y = np.array([s["xy_true"] for s in eval_set], dtype=np.float64)
    probe_pred = oof_probe_predict(h_arr[:, PROBE_LAYER, :].astype(np.float64), y)
    probe_err = np.sqrt(((probe_pred - y) ** 2).sum(axis=1))
    print(
        f"probe OOF readout @L{PROBE_LAYER}: ok_rate={(probe_err <= OK_THRESHOLD).mean():.3f}",
        flush=True,
    )

    bundle = np.load(subspace_path())
    proj_np = bundle["P"]
    g_coef = bundle["g_coef"]
    g_intercept = bundle["g_intercept"]

    print(f"loading {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = get_decoder_layers(model)
    proj = torch.tensor(proj_np, dtype=torch.float32, device=device)

    hook = SubspaceHook()
    for spec in cells:
        run_cell(
            spec,
            eval_set,
            baseline_ok,
            train_idx,
            probe_pred,
            donor_perm,
            g_coef,
            g_intercept,
            proj,
            model,
            processor,
            hook,
            layers,
            device,
        )
    print("\nall requested cells done.", flush=True)


if __name__ == "__main__":
    main()
