"""Subspace erasure during generation (amnesic-style projection).

A forward hook projects a subspace out of the last-position residual at layer L
during generation, h' = h - Q Q^T h with Q an orthonormal basis, and the click is
regenerated and scored. Erasing the probe's rank-2 row space is the subtractive
counterpart of probe-direction steering; erasing a DAS subspace tests whether the
click depends on that subspace.

Conditions (cells):
    baseline        no edit.
    L:amnesic       project out the rank-2 probe row space at layer L (probe refit
                    on all samples of the collection run).
    L:rand2         project out a random rank-2 subspace at layer L (seed 7): the
                    rank-matched control.
    L:amnesiccum    project out the per-layer probe row space at every layer >= L.
    L:dasamnesic    project out the k=32 DAS subspace at layer L (the seed-0
                    routing basis written by scripts/routing/fit_routing_basis.py).
    L:dasrand32     project out a random rank-32 subspace: the size-matched control
                    for dasamnesic.
    L:dasrank2      project out the k=2 DAS subspace at layer L (written by
                    scripts/das/das_interchange.py, cell 'L:das:2'): the rank-matched
                    counterpart of `amnesic`.
    L:dasamnesicK   project out the rank-K interchange basis at layer L (the
                    P file of scripts/das/das_interchange.py, cell 'L:das:K'), K an
                    integer; K=2 is the same edit as dasrank2.
    L:dasrandK      project out a random rank-K subspace (seed 7), drawn as
                    dasrand32 draws it; K=2 is the same subspace as rand2.

The dasamnesicK / dasrandK cells serve the erasure k-sweep (K in {2, 8, 16}; rank 32
is dasamnesic / dasrand32). The two branches generalise the dasrank2 and
dasrand32 branches to any K.

Reads the collection npz (hidden states + samples); no re-collection.

Usage:
    uv run python scripts/steering_erasure/subspace_erasure.py cuda:0 baseline 14:amnesic \
        14:rand2 14:dasamnesic 14:dasrank2 14:dasrand32
    uv run python scripts/steering_erasure/subspace_erasure.py cuda:0 --aggregate
Output: <RESULTS_DIR>/artifacts/probe/amnesic_probing_{TAG}_{cell}.json (+ _summary.json)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge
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
COORD_MODE = os.environ.get("VLM_GS_COORD_MODE", "point")  # point | bbox (OS-Atlas)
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
RAND_SEED = 7  # random rank-2 subspace seed
MOVE_EPS = 0.02  # a click "moved" if it shifts > this from the baseline click
N_BOOT = 10000
CI_SEED = 0

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")


# ==========================================================================
# data prep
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


def load_eval_set() -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load the collection rows + hidden states, attach image/action/click for re-gen."""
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
    print(f"resolved {len(eval_set)} samples, H={h_arr.shape}", flush=True)
    return eval_set, h_arr


# ==========================================================================
# probe subspaces
# ==========================================================================
def probe_basis(h_layer: np.ndarray, y: np.ndarray, device: str) -> torch.Tensor:
    """Orthonormal (d, 2) basis of the ridge-probe row space at one layer."""
    m = Ridge(alpha=PROBE_ALPHA).fit(h_layer, y)  # coef_ (2, d)
    w = torch.tensor(m.coef_.T, dtype=torch.float32, device=device)  # (d, 2)
    q, _ = torch.linalg.qr(w)
    return q


def random_basis(d: int, device: str) -> torch.Tensor:
    """Orthonormal (d, 2) basis of a random rank-2 subspace (rank-matched control)."""
    g = torch.Generator(device="cpu").manual_seed(RAND_SEED)
    q, _ = torch.linalg.qr(torch.randn(d, 2, generator=g))
    return q.to(device)


# ==========================================================================
# projection hook
# ==========================================================================
class ProjOutHook:
    """Forward hook removing a subspace from the last-position residual.

    h' = h - Q Q^T h, with Q (d, r) orthonormal — the subtractive counterpart of
    the additive steering hook in probe_direction_steering.py.
    """

    def __init__(self, q: torch.Tensor) -> None:
        self.q = q  # (d, r) orthonormal
        self.layer_idx = -1  # decoder layer this hook is registered on
        self.enabled = False

    def __call__(self, module: Any, inputs: Any, output: Any) -> None:
        if not self.enabled:
            return None
        hs = output[0]
        h = hs[:, -1, :].float()  # (B, d)
        coeff = h @ self.q  # (B, r)
        hs[:, -1, :] = (h - coeff @ self.q.t()).to(hs.dtype)
        return None


def get_decoder_layers(model: Any) -> Any:
    """Locate the LLM decoder-layer ModuleList of Qwen2.5-VL."""
    for path in (
        "model.language_model.layers",
        "model.model.language_model.layers",
        "language_model.model.layers",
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


# ==========================================================================
# cell runner
# ==========================================================================
def _das_basis(layer: int, device: str) -> torch.Tensor:
    """Load the DAS k=32 basis P (d, 32) from the routing bundle for this TAG/layer."""
    bundle_path = OUT_DIR / f"refined_correction_{TAG}_subspace_L{layer}_k32.npz"
    if not bundle_path.exists():
        raise SystemExit(
            f"DAS bundle not found: {bundle_path}\n"
            "run scripts/routing/fit_routing_basis.py --train-p with matching VLM_GS_LAYER first."
        )
    bundle = np.load(bundle_path)
    return torch.tensor(bundle["P"], dtype=torch.float32, device=device)


def _das_basis_k2(layer: int, device: str) -> torch.Tensor:
    """Load the DAS k=2 basis P (d, 2) written by das_interchange.py for this TAG/layer."""
    bundle_path = OUT_DIR / f"das_interchange_{TAG}_L{layer}_das_k2_P.npz"
    if not bundle_path.exists():
        raise SystemExit(
            f"DAS k=2 basis not found: {bundle_path}\n"
            "run scripts/das/das_interchange.py with cell '<L>:das:2' first."
        )
    bundle = np.load(bundle_path)
    return torch.tensor(bundle["P"], dtype=torch.float32, device=device)


def _das_basis_k(layer: int, k: int, device: str) -> torch.Tensor:
    """Load the DAS rank-k basis P (d, k) written by das_interchange.py."""
    bundle_path = OUT_DIR / f"das_interchange_{TAG}_L{layer}_das_k{k}_P.npz"
    if not bundle_path.exists():
        raise SystemExit(
            f"DAS k={k} basis not found: {bundle_path}\n"
            f"run scripts/das/das_interchange.py with cell '<L>:das:{k}' first."
        )
    bundle = np.load(bundle_path)
    return torch.tensor(bundle["P"], dtype=torch.float32, device=device)


def _random_basis_k(d: int, k: int, device: str) -> torch.Tensor:
    """Orthonormal (d, k) basis of a random rank-k subspace — dim-matched DAS control."""
    g = torch.Generator(device="cpu").manual_seed(RAND_SEED)
    q, _ = torch.linalg.qr(torch.randn(d, k, generator=g))
    return q.to(device)


def cell_hooks(
    cond: str,
    layer: int,
    h_arr: np.ndarray,
    y: np.ndarray,
    layers: Any,
    device: str,
) -> list[ProjOutHook]:
    """Build the ProjOutHook(s) for a cell (one for amnesic/rand2, many for cum)."""
    d = h_arr.shape[2]
    n_layers = min(h_arr.shape[1], len(layers))
    hooks: list[ProjOutHook] = []
    if cond == "amnesic":
        hk = ProjOutHook(probe_basis(h_arr[:, layer, :], y, device))
        hk.layer_idx = layer
        hooks.append(hk)
    elif cond == "rand2":
        hk = ProjOutHook(random_basis(d, device))
        hk.layer_idx = layer
        hooks.append(hk)
    elif cond == "amnesiccum":
        for lyr in range(layer, n_layers):
            hk = ProjOutHook(probe_basis(h_arr[:, lyr, :], y, device))
            hk.layer_idx = lyr
            hooks.append(hk)
    elif cond == "dasamnesic":
        hk = ProjOutHook(_das_basis(layer, device))
        hk.layer_idx = layer
        hooks.append(hk)
    elif cond == "dasrand32":
        hk = ProjOutHook(_random_basis_k(d, 32, device))
        hk.layer_idx = layer
        hooks.append(hk)
    elif cond == "dasrank2":
        hk = ProjOutHook(_das_basis_k2(layer, device))
        hk.layer_idx = layer
        hooks.append(hk)
    elif (m := re.fullmatch(r"dasamnesic(\d+)", cond)) is not None:
        hk = ProjOutHook(_das_basis_k(layer, int(m.group(1)), device))
        hk.layer_idx = layer
        hooks.append(hk)
    elif (m := re.fullmatch(r"dasrand(\d+)", cond)) is not None:
        hk = ProjOutHook(_random_basis_k(d, int(m.group(1)), device))
        hk.layer_idx = layer
        hooks.append(hk)
    else:
        raise SystemExit(f"unknown cond '{cond}'")
    return hooks


def run_cell(
    spec: str,
    eval_set: list[dict[str, Any]],
    h_arr: np.ndarray,
    model: Any,
    processor: Any,
    layers: Any,
    device: str,
) -> None:
    """Run one amnesic cell over the full eval set; write the per-cell JSON."""
    baseline = spec == "baseline"
    y = np.array([s["xy_true"] for s in eval_set], dtype=np.float64)
    handles = []
    hooks: list[ProjOutHook] = []
    if baseline:
        layer, cond = -1, "baseline"
    else:
        parts = spec.split(":")
        layer, cond = int(parts[0]), parts[1]
        hooks = cell_hooks(cond, layer, h_arr, y, layers, device)
        for hk in hooks:
            handles.append(layers[hk.layer_idx].register_forward_hook(hk))

    print(f"\n=== cell '{spec}' (layer={layer} cond={cond}) ===", flush=True)
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(eval_set):
        for hk in hooks:
            hk.enabled = True
        img = Image.open(AGENTNET_IMG_DIR / s["image"]).convert("RGB")
        xn, yn = s["click_xy_norm"]
        cropped, _, _ = click_aware_crop(img, xn, yn)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": cropped},
                    {"type": "text", "text": build_prompt(s["action"])},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[cropped], return_tensors="pt", padding=True).to(
            device
        )
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        for hk in hooks:
            hk.enabled = False

        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        gen_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        parsed = parse_xy(gen_text)
        xy_gt = s["xy_true"]
        if parsed is not None:
            err_gt = float(np.linalg.norm(np.array(parsed) - np.array(xy_gt)))
            ok = err_gt <= OK_THRESHOLD
        else:
            err_gt, ok = float("nan"), False
        rows.append(
            {
                "task_id": s["task_id"],
                "xy_true": xy_gt,
                "gen_parsed": list(parsed) if parsed is not None else None,
                "err_gt": err_gt,
                "ok": bool(ok),
                "parsed": parsed is not None,
            }
        )
        if (i + 1) % 40 == 0:
            print(f"  ... {i + 1}/{len(eval_set)} in {time.time() - t0:.0f}s", flush=True)

    for h in handles:
        h.remove()

    ok = np.array([r["ok"] for r in rows], dtype=bool)
    parsed_ok = np.array([r["parsed"] for r in rows], dtype=bool)
    cell = {
        "spec": spec,
        "layer": layer,
        "cond": cond,
        "n": len(rows),
        "ok_rate": float(ok.mean()),
        "parse_rate": float(parsed_ok.mean()),
        "per_sample": rows,
    }
    name = (
        f"amnesic_probing_{TAG}_baseline.json"
        if baseline
        else f"amnesic_probing_{TAG}_L{layer}_{cond}.json"
    )
    out_path = OUT_DIR / name
    out_path.write_text(json.dumps(cell, indent=2))
    print(
        f"cell '{spec}' done in {time.time() - t0:.0f}s: "
        f"ok_rate={cell['ok_rate']:.3f} parse_rate={cell['parse_rate']:.3f} "
        f"-> {out_path}",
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
    """Join cells with baseline, report click-move stats vs the rand2 control."""
    base_path = OUT_DIR / f"amnesic_probing_{TAG}_baseline.json"
    if not base_path.exists():
        raise SystemExit("baseline cell missing — run the 'baseline' cell first")
    base = json.loads(base_path.read_text())
    base_gen = {r["task_id"]: r["gen_parsed"] for r in base["per_sample"]}

    cells = [base] + [
        json.loads(p.read_text())
        for p in sorted(OUT_DIR.glob(f"amnesic_probing_{TAG}_L*.json"))
        # canonical cell files of this exact tag (a longer tag that starts with it is excluded)
        if re.fullmatch(rf"amnesic_probing_{re.escape(TAG)}_L\d+_[a-z0-9]+\.json", p.name)
    ]
    table: list[dict[str, Any]] = []
    for c in cells:
        rows = c["per_sample"]
        # Recompute ok at the current OK_THRESHOLD from the stored error instead of
        # trusting the boolean r["ok"] stored when the cell was run.
        ok = np.array(
            [
                r.get("parsed", True)
                and r.get("err_gt") is not None
                and not (isinstance(r["err_gt"], float) and np.isnan(r["err_gt"]))
                and float(r["err_gt"]) <= OK_THRESHOLD
                for r in rows
            ],
            dtype=bool,
        )
        move = []
        for r in rows:
            bg = base_gen.get(r["task_id"])
            g = r["gen_parsed"]
            if bg is None or g is None:
                move.append(float("nan"))
            else:
                move.append(float(np.linalg.norm(np.array(g) - np.array(bg))))
        move_arr = np.array(move, dtype=np.float64)
        moved = move_arr > MOVE_EPS
        n = len(rows)
        table.append(
            {
                "spec": c["spec"],
                "layer": c["layer"],
                "cond": c["cond"],
                "n": n,
                "ok_rate": ci(lambda idx, v=ok: float(v[idx].mean()), n),
                "move_rate": ci(lambda idx, v=moved: float(np.nan_to_num(v[idx]).mean()), n),
                "move_dist_median": float(np.nanmedian(move_arr)),
                "parse_rate": c["parse_rate"],
            }
        )

    summary = {
        "tag": TAG,
        **MODEL_LABEL,
        "move_eps": MOVE_EPS,
        "n_boot": N_BOOT,
        "table": table,
    }
    out_path = OUT_DIR / f"amnesic_probing_{TAG}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_path}\n", flush=True)

    def fmt(c: dict[str, float | None]) -> str:
        if c.get("point") is None:
            return "-"
        lo = "?" if c.get("lo") is None else f"{c['lo']:.3f}"
        hi = "?" if c.get("hi") is None else f"{c['hi']:.3f}"
        return f"{c['point']:.3f} [{lo}, {hi}]"

    print(f"{'cell':<20}{'ok_rate':<22}{'move_rate':<22}{'move_med':<10}")
    print("-" * 74)
    for t in table:
        print(
            f"{t['spec']:<20}{fmt(t['ok_rate']):<22}{fmt(t['move_rate']):<22}"
            f"{t['move_dist_median']:<10.4f}"
        )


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

    eval_set, h_arr = load_eval_set()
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
    layers = get_decoder_layers(model)

    for spec in cells:
        run_cell(spec, eval_set, h_arr, model, processor, layers, device)
    print("\nall requested cells done.", flush=True)


if __name__ == "__main__":
    main()
