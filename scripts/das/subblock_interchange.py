"""Sub-block interchange inside the k=32 routing basis.

Interchanges sub-blocks of the k=32 DAS subspace P of the routing bundle
(scripts/routing/fit_routing_basis.py) instead of the whole subspace:

    c2        swap only Q_C = P C, the rank-2 block aligned with the linear map g
              (C is the orthonormal column space of g's coefficients)
    comp30    swap only the 30-dimensional complement of that block inside P
    full32    swap all of P, on the same pairs
    none      no patch (reference)

P, g and C come from the routing bundle at VLM_GS_LAYER / VLM_GS_SEED. Pairs are
drawn from the held-out half of that bundle's 50/50 split (at most 500 standard pairs).

Usage:
    uv run python scripts/das/subblock_interchange.py cuda:0 none full32 c2 comp30
    uv run python scripts/das/subblock_interchange.py cuda:0 --aggregate
Output: <RESULTS_DIR>/artifacts/probe/subblock_interchange_{TAG}_{cell}[_L{layer}][_seed{s}].json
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

LAYER = int(os.environ.get("VLM_GS_LAYER", "19"))
K = 32
TEST_FRAC = 0.50  # must match fit_routing_basis.py (the bundle's train split)
SPLIT_SEED = int(os.environ.get("VLM_GS_SEED", "0"))

PAIR_CAP_STD = 500  # standard pairs per run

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
    """Load the collection rows + hidden states (cands[-1], as in the routing scripts)."""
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


def make_split(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic train/test split (must match fit_routing_basis.py)."""
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    n_test = round(n * TEST_FRAC)
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def subspace_path() -> Path:
    if SPLIT_SEED == 0:
        return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}.npz"
    return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}_seed{SPLIT_SEED}.npz"


def out_suffix() -> str:
    suffix = ""
    if LAYER != 19:
        suffix += f"_L{LAYER}"
    if SPLIT_SEED != 0:
        suffix += f"_seed{SPLIT_SEED}"
    return suffix


# --------------------------------------------------------------------------
# pair construction (test half only)
# --------------------------------------------------------------------------
def build_pairs(
    eval_set: list[dict[str, Any]], test_idx: np.ndarray
) -> dict[str, list[tuple[int, int]]]:
    """Standard (a, b) pairs from the test half: two donors per recipient."""
    rng = np.random.default_rng(SPLIT_SEED + 41)
    te = [int(i) for i in test_idx]

    std: list[tuple[int, int]] = []
    for a in te:
        others = [b for b in te if b != a]
        for b in rng.choice(others, size=2, replace=False):
            std.append((a, int(b)))
    rng.shuffle(std)
    std = std[:PAIR_CAP_STD]

    print(f"pairs: std={len(std)}", flush=True)
    return {"std": std}


# --------------------------------------------------------------------------
# sub-block bases
# --------------------------------------------------------------------------
def complement_basis(c: np.ndarray) -> np.ndarray:
    """Orthonormal basis (K, K-2) of the within-subspace complement of C."""
    k = c.shape[0]
    u, _, _ = np.linalg.svd(c, full_matrices=True)
    return u[:, c.shape[1] :].reshape(k, k - c.shape[1])


# --------------------------------------------------------------------------
# interchange hook (as in das_interchange.py)
# --------------------------------------------------------------------------
class InterchangeHook:
    """h' = h + Q Q^T (h_b - h) at the last position of every AR step."""

    def __init__(self) -> None:
        self.proj: torch.Tensor | None = None  # (d, q)
        self.h_b: torch.Tensor | None = None
        self.enabled = False

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        if not self.enabled:
            return None
        hs = output[0]
        idx = [hs.shape[1] - 1]
        h_orig = hs[0, idx, :].float()
        diff = self.h_b.unsqueeze(0) - h_orig  # type: ignore[union-attr]
        h_new = h_orig + (diff @ self.proj) @ self.proj.t()  # type: ignore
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


def generate_patched(
    processor: Any, model: Any, sample: dict[str, Any], device: str
) -> tuple[float, float] | None:
    """Autoregressive generation (hook decides if/how to patch)."""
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
CELL_FAMILY = {
    "none": "std",
    "full32": "std",
    "c2": "std",
    "comp30": "std",
}


def run_cell(
    spec: str,
    q_block: np.ndarray | None,
    pairs: list[tuple[int, int]],
    eval_set: list[dict[str, Any]],
    h_arr: np.ndarray,
    model: Any,
    processor: Any,
    hook: InterchangeHook,
    layers: Any,
    device: str,
) -> None:
    """One interchange cell over its pair family."""
    print(f"\n=== cell '{spec}' (n_pairs={len(pairs)}) ===", flush=True)
    t0 = time.time()
    handle = layers[LAYER].register_forward_hook(hook)
    proj = (
        torch.tensor(q_block, dtype=torch.float32, device=device) if q_block is not None else None
    )

    rows: list[dict[str, Any]] = []
    for a, b in pairs:
        xy_a = eval_set[a]["xy_true"]
        xy_b = eval_set[b]["xy_true"]
        if proj is None:
            hook.enabled = False
        else:
            hook.proj = proj
            hook.h_b = torch.tensor(h_arr[b, LAYER], dtype=torch.float32, device=device)
            hook.enabled = True
        parsed = generate_patched(processor, model, eval_set[a], device)
        hook.enabled = False

        if parsed is not None:
            to_a = float(np.linalg.norm(np.array(parsed) - np.array(xy_a)))
            to_b = float(np.linalg.norm(np.array(parsed) - np.array(xy_b)))
            dxa = float(abs(parsed[0] - xy_a[0]))
            dya = float(abs(parsed[1] - xy_a[1]))
            dxb = float(abs(parsed[0] - xy_b[0]))
        else:
            to_a = to_b = dxa = dya = dxb = float("nan")
        rows.append(
            {
                "a": int(a),
                "b": int(b),
                "xy_a": xy_a,
                "xy_b": xy_b,
                "gen": list(parsed) if parsed is not None else None,
                "to_a": to_a,
                "to_b": to_b,
                "dx_to_a": dxa,
                "dy_to_a": dya,
                "dx_to_b": dxb,
                "parsed": parsed is not None,
                "success_b": parsed is not None and to_b <= OK_THRESHOLD,
                "stay_a": parsed is not None and to_a <= OK_THRESHOLD,
                "moved": parsed is not None and to_b < to_a,
            }
        )
        if len(rows) % 50 == 0:
            print(f"  ... {len(rows)}/{len(pairs)} in {time.time() - t0:.0f}s", flush=True)

    handle.remove()
    parsed_ok = np.array([r["parsed"] for r in rows], dtype=bool)
    to_b = np.array([r["to_b"] for r in rows], dtype=np.float64)
    to_a = np.array([r["to_a"] for r in rows], dtype=np.float64)
    cell = {
        "spec": spec,
        "family": CELL_FAMILY[spec],
        "layer": LAYER,
        "block_dim": int(q_block.shape[1]) if q_block is not None else 0,
        "n_pairs": len(rows),
        "parse_rate": float(parsed_ok.mean()),
        "success_b_rate": float(np.mean([r["success_b"] for r in rows])),
        "stay_a_rate": float(np.mean([r["stay_a"] for r in rows])),
        "moved_rate": float(np.mean([r["moved"] for r in rows])),
        "to_b_median": float(np.nanmedian(to_b)),
        "to_a_median": float(np.nanmedian(to_a)),
        "dx_to_a_median": float(np.nanmedian([r["dx_to_a"] for r in rows])),
        "dy_to_a_median": float(np.nanmedian([r["dy_to_a"] for r in rows])),
        "dx_to_b_median": float(np.nanmedian([r["dx_to_b"] for r in rows])),
        "per_pair": rows,
    }
    out_path = OUT_DIR / f"subblock_interchange_{TAG}_{spec}{out_suffix()}.json"
    out_path.write_text(json.dumps(cell, indent=2))
    print(
        f"cell '{spec}' done in {time.time() - t0:.0f}s: "
        f"success_B={cell['success_b_rate']:.3f} stay_A={cell['stay_a_rate']:.3f} "
        f"moved={cell['moved_rate']:.3f} to_B_med={cell['to_b_median']:.4f} "
        f"-> {out_path}",
        flush=True,
    )


def aggregate() -> None:
    suffix = out_suffix()
    cells = []
    # exact names: a glob over `{TAG}_*{suffix}` would also match the files of other tags,
    # layers and seeds that share the prefix (osatlas / osatlas_ssp; an empty suffix)
    for spec in sorted(CELL_FAMILY):
        p = OUT_DIR / f"subblock_interchange_{TAG}_{spec}{suffix}.json"
        if p.exists():
            cells.append(json.loads(p.read_text()))
    if not cells:
        raise SystemExit("no subblock_interchange cells found")
    out_json = OUT_DIR / f"subblock_interchange_{TAG}_summary{suffix}.json"
    out_json.write_text(json.dumps({"tag": TAG, "layer": LAYER, "cells": cells}, indent=2))
    print(f"wrote {out_json}\n")

    hdr = (
        f"{'cell':<11}{'fam':<6}{'dim':<5}{'n':<6}{'succ_B':<9}{'stay_A':<9}"
        f"{'moved':<8}{'to_B_med':<10}{'to_A_med':<10}{'dx_med':<9}{'dy_med':<8}"
    )
    print(hdr)
    print("-" * len(hdr))
    order = {"none": 0, "full32": 1, "c2": 2, "comp30": 3}
    for c in sorted(cells, key=lambda c: order.get(c["spec"], 9)):
        print(
            f"{c['spec']:<11}{c['family']:<6}{c['block_dim']:<5}{c['n_pairs']:<6}"
            f"{c['success_b_rate']:<9.3f}{c['stay_a_rate']:<9.3f}{c['moved_rate']:<8.3f}"
            f"{c['to_b_median']:<10.4f}{c['to_a_median']:<10.4f}"
            f"{c['dx_to_a_median']:<9.4f}{c['dy_to_a_median']:<8.4f}"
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
    specs = args[1:]
    if not specs:
        raise SystemExit("no cells specified")
    if not subspace_path().exists():
        raise SystemExit(f"missing DAS bundle {subspace_path()} — run fit_routing_basis.py --train-p first")

    eval_set, h_arr = load_eval_set()
    train_idx, test_idx = make_split(len(eval_set))
    pairs = build_pairs(eval_set, test_idx)

    bundle = np.load(subspace_path())
    p_np = bundle["P"].astype(np.float64)  # (d, K)
    c_np = bundle["C"].astype(np.float64)  # (K, 2)
    c_perp = complement_basis(c_np)  # (K, 30)

    blocks: dict[str, np.ndarray | None] = {
        "none": None,
        "full32": p_np,
        "c2": p_np @ c_np,
        "comp30": p_np @ c_perp,
    }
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
    hook = InterchangeHook()

    for spec in specs:
        if spec not in CELL_FAMILY:
            raise SystemExit(f"unknown cell: {spec}")
        fam_pairs = pairs[CELL_FAMILY[spec]]
        if not fam_pairs:
            print(f"cell '{spec}' skipped: no pairs in family", flush=True)
            continue
        run_cell(
            spec,
            blocks[spec],
            fam_pairs,
            eval_set,
            h_arr,
            model,
            processor,
            hook,
            layers,
            device,
        )
    print("\nall requested cells done.", flush=True)


if __name__ == "__main__":
    main()
