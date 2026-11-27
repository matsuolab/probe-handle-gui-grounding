"""Fit the routing basis P and the linear map g on the routing training half.

For the current tag / layer / seed (VLM_GS_TAG, VLM_GS_LAYER, VLM_GS_SEED) the usable
samples of the collection run are split 50/50 into a routing training half and a
held-out half (permutation of np.random.default_rng(seed)). On the training half
this script

  1. trains a k=32 DAS basis P at the layer with the interchange objective of
     scripts/das/das_interchange.py: teacher-forced cross-entropy of the donor's
     coordinate string with the donor's subspace component written into the
     recipient, model frozen, Adam (lr 5e-3), 3 epochs; P is the QR factor of a free
     matrix initialised from N(0, 0.02^2);
  2. fits the linear map g from a coordinate (2) to the subspace value (32) by ridge
     regression (alpha=1.0) on the digit-averaged states projected on P;
  3. derives C, an orthonormal basis of the column space of g's coefficients (the
     rank-2 block of the subspace that g writes);

and saves the bundle

    <RESULTS_DIR>/artifacts/probe/refined_correction_{TAG}_subspace_L{LAYER}_k32[_seed{S}].npz

with keys P (d, 32), g_coef (32, 2), g_intercept (32,), C (32, 2), epoch_losses (3,).
The seed-0 file carries no _seed suffix. The routing, erasure, sub-block and
pre-emission analyses load this bundle; the maps g_pe and g' are fitted at run time
by the routing scripts.

Reads the collection npz written by scripts/collection/collect_states_and_probe.py.

Usage:
    VLM_GS_LAYER=14 VLM_GS_SEED=0 uv run python scripts/routing/fit_routing_basis.py cuda:0 --train-p
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge
from torch.nn.functional import cross_entropy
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
# attention backend of the model ("sdpa" or "eager")
ATTN_IMPL = os.environ.get("VLM_GS_ATTN", "sdpa")
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID
G_ALPHA = 1.0

LAYER = int(os.environ.get("VLM_GS_LAYER", "19"))
K = 32
TEST_FRAC = 0.50
SPLIT_SEED = int(os.environ.get("VLM_GS_SEED", "0"))
DAS_EPOCHS = 3
DAS_LR = 5e-3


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


def coord_str(xy: list[float]) -> str:
    """Format a coordinate as the output string (point, bbox, or XML point)."""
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
    """Deterministic training-split indices (for P and g fitting)."""
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    n_test = round(n * TEST_FRAC)
    return np.sort(perm[n_test:])


# --------------------------------------------------------------------------
# subspace hook
# --------------------------------------------------------------------------
class SubspaceHook:
    """Forward hook: h' = h + beta * P (target_sub - P^T h).

    P is an orthonormal (d, r) basis; during DAS training it is the current
    k=32 subspace and target_sub is the donor's component (beta = 1).
    """

    def __init__(self) -> None:
        self.proj: torch.Tensor | None = None
        self.target_sub: torch.Tensor | None = None
        self.beta = 1.0
        self.mode = "ar"
        self.tf_positions: list[int] = []
        self.enabled = False

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        if not self.enabled:
            return None
        hs = output[0]
        idx = [hs.shape[1] - 1] if self.mode == "ar" else self.tf_positions
        h_orig = hs[0, idx, :].float()
        diff = self.target_sub.unsqueeze(0) - h_orig @ self.proj  # type: ignore
        h_new = h_orig + self.beta * (diff @ self.proj.t())  # type: ignore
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


def orthonormal(mat: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis (d, k) for the column space of mat (d, k)."""
    q, _ = torch.linalg.qr(mat)
    return q


# --------------------------------------------------------------------------
# input builders
# --------------------------------------------------------------------------
def build_tf_inputs(
    processor: Any, sample: dict[str, Any], xy_target: list[float], device: str
) -> tuple[dict[str, torch.Tensor], int, int]:
    """A's image+prompt with B's coordinate string appended (teacher forcing)."""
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
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    p_inputs = processor(text=[prompt_text], images=[cropped], return_tensors="pt")
    target_ids = processor.tokenizer(
        coord_str(xy_target), return_tensors="pt", add_special_tokens=False
    )["input_ids"]
    input_ids = torch.cat([p_inputs["input_ids"], target_ids], dim=1)
    inputs = {
        "input_ids": input_ids.to(device),
        "attention_mask": torch.ones_like(input_ids).to(device),
    }
    # vision keys are model-specific (Qwen: pixel_values/image_grid_thw;
    # Molmo2: pixel_values/image_* ) — pass through everything else as-is.
    # Per-token keys (Molmo2 token_type_ids) are padded to the extended length.
    extra_len = int(target_ids.shape[1])
    for key, val in p_inputs.items():
        if key not in ("input_ids", "attention_mask"):
            inputs[key] = registry.extend_tf_key(key, val, extra_len).to(device)
    return inputs, int(p_inputs["input_ids"].shape[1]), int(input_ids.shape[1])


# --------------------------------------------------------------------------
# DAS training (interchange objective, as in das_interchange.py)
# --------------------------------------------------------------------------
def train_das(
    model: Any,
    processor: Any,
    hook: SubspaceHook,
    eval_set: list[dict[str, Any]],
    h_arr: np.ndarray,
    train_idx: np.ndarray,
    device: str,
) -> tuple[torch.Tensor, list[float]]:
    """Learn an orthonormal subspace P (d, K) at LAYER by interchange CE."""
    d = h_arr.shape[2]
    init_gen = torch.Generator().manual_seed(SPLIT_SEED + 3)  # deterministic init
    raw = torch.nn.Parameter((torch.randn(d, K, generator=init_gen) * 0.02).to(device))
    opt = torch.optim.Adam([raw], lr=DAS_LR)
    rng = np.random.default_rng(SPLIT_SEED + 1)
    epoch_losses: list[float] = []

    for epoch in range(DAS_EPOCHS):
        order = rng.permutation(train_idx)
        srcs = rng.permutation(train_idx)
        losses: list[float] = []
        t0 = time.time()
        for step, a in enumerate(order):
            b = int(srcs[step])
            if b == int(a):
                b = int(srcs[(step + 1) % len(srcs)])
            inputs, p_len, f_len = build_tf_inputs(
                processor, eval_set[int(a)], eval_set[b]["xy_true"], device
            )
            proj = orthonormal(raw)
            h_b = torch.tensor(h_arr[b, LAYER], dtype=torch.float32, device=device)
            hook.proj = proj
            hook.target_sub = proj.t() @ h_b
            hook.beta = 1.0
            hook.mode = "tf"
            hook.tf_positions = list(range(p_len - 1, f_len - 1))
            hook.enabled = True
            out = model(**inputs, use_cache=False)
            hook.enabled = False

            logits = out.logits[0, p_len - 1 : f_len - 1, :].float()
            loss = cross_entropy(logits, inputs["input_ids"][0, p_len:f_len])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        epoch_losses.append(float(np.mean(losses)))
        print(
            f"  DAS L{LAYER} k{K} epoch {epoch + 1}/{DAS_EPOCHS}: "
            f"loss={epoch_losses[-1]:.4f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
    with torch.no_grad():
        return orthonormal(raw).detach(), epoch_losses


def subspace_path() -> Path:
    """Path of the saved DAS subspace bundle."""
    if SPLIT_SEED == 0:
        return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}.npz"
    return OUT_DIR / f"refined_correction_{TAG}_subspace_L{LAYER}_k{K}_seed{SPLIT_SEED}.npz"


def train_and_save_subspace(
    model: Any,
    processor: Any,
    hook: SubspaceHook,
    layers: Any,
    eval_set: list[dict[str, Any]],
    h_arr: np.ndarray,
    train_idx: np.ndarray,
    device: str,
) -> None:
    """Train P, fit g (coord->subspace), derive C (coordinate directions); save."""
    handle = layers[LAYER].register_forward_hook(hook)  # so the patch is in-graph
    try:
        proj, epoch_losses = train_das(model, processor, hook, eval_set, h_arr, train_idx, device)
    finally:
        handle.remove()
    y_train = np.array([eval_set[i]["xy_true"] for i in train_idx], dtype=np.float64)
    sub_train = h_arr[train_idx, LAYER, :].astype(np.float64) @ proj.cpu().numpy()
    g = Ridge(alpha=G_ALPHA).fit(y_train, sub_train)  # coord(2) -> subspace(K)
    # C: orthonormal column space of g.coef_ (K,2) — the coordinate directions
    c_q, _ = torch.linalg.qr(torch.tensor(g.coef_, dtype=torch.float32))
    np.savez(
        subspace_path(),
        P=proj.cpu().numpy(),
        g_coef=g.coef_,
        g_intercept=g.intercept_,
        C=c_q.numpy(),
        epoch_losses=np.array(epoch_losses),
    )
    print(f"saved subspace bundle -> {subspace_path()}", flush=True)


# --------------------------------------------------------------------------
def main() -> None:
    """Train and save the routing bundle (P, g, C) for the current tag / layer / seed."""
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = args[0]
    rest = args[1:]
    if rest != ["--train-p"]:
        raise SystemExit("usage: fit_routing_basis.py <device> --train-p")

    eval_set, h_arr, baseline_ok = load_eval_set()
    train_idx = make_split(len(eval_set))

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

    if rest == ["--train-p"]:
        train_and_save_subspace(model, processor, hook, layers, eval_set, h_arr, train_idx, device)
        return


if __name__ == "__main__":
    main()
