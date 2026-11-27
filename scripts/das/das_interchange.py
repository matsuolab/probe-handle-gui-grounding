"""DAS training and interchange interventions at one decoder layer.

Distributed Alignment Search (Geiger et al.) learns an orthonormal subspace
P (d x k) of the layer-L residual stream such that an interchange intervention
in P transfers the click coordinate. For a recipient sample A and a donor sample B,
the intervened hidden state is
    h' = h_A + P P^T (h_B - h_A)
i.e. A's component inside the subspace is replaced by B's.

P is parameterised as the QR factor of a free matrix and trained with the model
frozen by a teacher-forced loss: run A's image+prompt, force B's coordinate string,
patch layer L with h' at every position that predicts a token of that string, and
minimise the cross-entropy of B's string (Adam, lr 5e-3, 3 epochs). The samples are
split 70/30 (seed VLM_GS_SEED, default 0); P is trained on the 70% and evaluated by
free autoregressive generation on (recipient, donor) pairs of the other 30%, 3 donors
per recipient. A pair counts toward the donor-match rate when the patched click
lands within 3/24 of the donor's target.

Conditions (cells, spec = "L:method:k"):
    L:das:k      learn P by DAS (k = subspace dimension), then evaluate.
    L:none:0     no patch: the reference (A emits its own coordinate).
    L:full:0     replace the whole layer-L hidden state with h_B.
    L:random:k   P = random orthonormal subspace (seed VLM_GS_SEED + 7, so 7 by
                 default), no training.
    L:probe:2    P = the ridge probe's rank-2 row space (fitted on the 70% split).
    L:pca:k      P = top-k principal subspace of the hidden states of the 70% split.
    L:placebo:k  shuffled-label DAS: the donor hidden state is h_B, but the supervised
                 coordinate is drawn from an independent permutation.

Every trained or constructed P is saved next to its cell as
das_interchange_{TAG}_L{L}_{method}_k{k}_P.npz (key "P"). The split and the
sample order of DAS training are seeded; the initialisation of P is not.
With VLM_GS_DAS_BASIS_DIR set to a
directory, a `das` cell loads das_interchange_{TAG}_L{L}_das_k{k}_P.npz from it and
evaluates that basis without training; it then writes the cell json only.
VLM_GS_ATTN selects the attention backend ("sdpa", the default, or "eager").

Reads the collection npz written by scripts/collection/collect_states_and_probe.py.

Usage:
    uv run python scripts/das/das_interchange.py cuda:0 14:none:0 14:das:32 14:das:2 \
        14:probe:2 14:random:32 14:pca:32 14:placebo:32
    uv run python scripts/das/das_interchange.py cuda:0 --aggregate
Output: <RESULTS_DIR>/artifacts/probe/das_interchange_{TAG}_L{L}_{method}_k{k}.json (+ _summary.json)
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
# directory of das_interchange_*_P.npz files: when set, a `das` cell evaluates
# the basis of its tag / layer / rank instead of training one, and writes no P
BASIS_DIR = os.environ.get("VLM_GS_DAS_BASIS_DIR")
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID  # Euclidean, cropped frame
MAX_NEW_TOKENS = registry.max_new_tokens(64)
PROBE_ALPHA = 1.0

TEST_FRAC = 0.30
N_SOURCES_PER_BASE = 3  # eval (A,B) pairs per held-out base
SPLIT_SEED = int(os.environ.get("VLM_GS_SEED", "0"))
DAS_EPOCHS = 3
DAS_LR = 5e-3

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
    h_arr = d["H"]  # (N, n_layers, hidden_dim)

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


def make_split(n: int) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Deterministic train/test split + fixed eval (base, source) pairs."""
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    n_test = round(n * TEST_FRAC)
    test_idx = np.sort(perm[:n_test])
    train_idx = np.sort(perm[n_test:])
    pairs: list[tuple[int, int]] = []
    for a in test_idx:
        others = [int(b) for b in test_idx if b != a]
        srcs = rng.choice(others, size=min(N_SOURCES_PER_BASE, len(others)), replace=False)
        for b in srcs:
            pairs.append((int(a), int(b)))
    return train_idx, test_idx, pairs


# --------------------------------------------------------------------------
# interchange hook
# --------------------------------------------------------------------------
class InterchangeHook:
    """Forward hook applying an interchange patch at one decoder layer.

    h' = h + P P^T (h_b - h)   (replace the subspace component with the donor)
    mode 'tf' patches a fixed position list; mode 'ar' patches the last
    position (every generation step).
    """

    def __init__(self) -> None:
        self.proj: torch.Tensor | None = None  # (d, k) orthonormal
        self.h_b: torch.Tensor | None = None  # (d,) donor, float32
        self.mode = "ar"
        self.tf_positions: list[int] = []
        self.full_replace = False
        self.enabled = False

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        if not self.enabled:
            return None
        hs = output[0]
        idx = [hs.shape[1] - 1] if self.mode == "ar" else self.tf_positions
        h_orig = hs[0, idx, :].float()  # (m, d)
        h_b = self.h_b.unsqueeze(0)  # type: ignore[union-attr]
        if self.full_replace:
            h_new = h_b.expand_as(h_orig)
        else:
            diff = h_b - h_orig  # (m, d)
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


def orthonormal(mat: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis (d, k) for the column space of mat (d, k)."""
    q, _ = torch.linalg.qr(mat)
    return q


# --------------------------------------------------------------------------
# teacher-forced input builder
# --------------------------------------------------------------------------
def build_tf_inputs(
    processor: Any, sample: dict[str, Any], xy_target: list[float], device: str
) -> tuple[dict[str, torch.Tensor], int, int]:
    """A's image+prompt with B's coordinate string appended (teacher forcing).

    Returns (inputs, prompt_len, full_len). The coordinate region to patch /
    score is [prompt_len-1, full_len-1).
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
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    # Concatenate token ids (not text) so the prompt tokenization is exact and
    # prompt_len is the true split point, free of BPE boundary merges.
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
    prompt_len = int(p_inputs["input_ids"].shape[1])
    full_len = int(input_ids.shape[1])
    return inputs, prompt_len, full_len


def generate_patched(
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
    gen_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
    return parse_xy(gen_text)


# --------------------------------------------------------------------------
# DAS training
# --------------------------------------------------------------------------
def train_das(
    model: Any,
    processor: Any,
    hook: InterchangeHook,
    layer: int,
    k: int,
    eval_set: list[dict[str, Any]],
    h_arr: np.ndarray,
    train_idx: np.ndarray,
    device: str,
    placebo: bool = False,
) -> tuple[torch.Tensor, list[float]]:
    """Learn an orthonormal subspace P (d, k) by the interchange CE loss.

    placebo=True decouples the donor hidden from the supervised coordinate
    via an independent shuffle, so the (hidden, coordinate) pairs carry no
    consistent mapping.
    """
    d = h_arr.shape[2]
    raw = torch.nn.Parameter(torch.randn(d, k, device=device) * 0.02)
    opt = torch.optim.Adam([raw], lr=DAS_LR)
    rng = np.random.default_rng(SPLIT_SEED + 1)
    epoch_losses: list[float] = []

    for epoch in range(DAS_EPOCHS):
        order = rng.permutation(train_idx)
        srcs = rng.permutation(train_idx)
        srcs_coord = rng.permutation(train_idx)  # placebo: coord donor
        losses: list[float] = []
        t0 = time.time()
        for step, a in enumerate(order):
            b = int(srcs[step])
            if b == a:
                b = int(srcs[(step + 1) % len(srcs)])
            # donor hidden is always h_arr[b]; placebo draws the supervised
            # coordinate from an independent shuffle (decoupled from b).
            b_coord = int(srcs_coord[step]) if placebo else b
            xy_b = eval_set[b_coord]["xy_true"]
            inputs, p_len, f_len = build_tf_inputs(processor, eval_set[int(a)], xy_b, device)
            proj = orthonormal(raw)  # (d, k), differentiable
            hook.proj = proj
            hook.h_b = torch.tensor(h_arr[b, layer], dtype=torch.float32, device=device)
            hook.mode = "tf"
            hook.tf_positions = list(range(p_len - 1, f_len - 1))
            hook.full_replace = False
            hook.enabled = True
            out = model(**inputs, use_cache=False)
            hook.enabled = False

            logits = out.logits[0, p_len - 1 : f_len - 1, :].float()
            targets = inputs["input_ids"][0, p_len:f_len]
            loss = cross_entropy(logits, targets)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        mean_loss = float(np.mean(losses))
        epoch_losses.append(mean_loss)
        print(
            f"  DAS L{layer} k{k} epoch {epoch + 1}/{DAS_EPOCHS}: "
            f"loss={mean_loss:.4f} ({time.time() - t0:.0f}s)",
            flush=True,
        )

    with torch.no_grad():
        proj = orthonormal(raw).detach()
    return proj, epoch_losses


# --------------------------------------------------------------------------
# cell runner
# --------------------------------------------------------------------------
def run_cell(
    spec: str,
    eval_set: list[dict[str, Any]],
    h_arr: np.ndarray,
    train_idx: np.ndarray,
    eval_pairs: list[tuple[int, int]],
    model: Any,
    processor: Any,
    hook: InterchangeHook,
    layers: Any,
    device: str,
) -> None:
    """Run one cell: optionally train DAS, then eval interchange transfer."""
    layer_s, method, k_s = spec.split(":")
    layer, k = int(layer_s), int(k_s)
    d = h_arr.shape[2]
    print(f"\n=== cell '{spec}' ===", flush=True)
    t0 = time.time()
    handle = layers[layer].register_forward_hook(hook)  # patch this layer only

    epoch_losses: list[float] = []
    saved_basis = method == "das" and BASIS_DIR is not None
    if saved_basis:
        p_file = os.path.join(
            str(BASIS_DIR), f"das_interchange_{TAG}_L{layer}_das_k{k}_P.npz"
        )
        if not os.path.exists(p_file):
            raise SystemExit(f"VLM_GS_DAS_BASIS_DIR is set but {p_file} does not exist")
        print(f"evaluating the saved basis {p_file} (no training)", flush=True)
        proj = torch.tensor(np.load(p_file)["P"], dtype=torch.float32, device=device)
        if tuple(proj.shape) != (d, k):
            raise SystemExit(f"{p_file}: P has shape {tuple(proj.shape)}, not {(d, k)}")
    elif method == "das":
        proj, epoch_losses = train_das(
            model, processor, hook, layer, k, eval_set, h_arr, train_idx, device
        )
    elif method == "placebo":
        proj, epoch_losses = train_das(
            model,
            processor,
            hook,
            layer,
            k,
            eval_set,
            h_arr,
            train_idx,
            device,
            placebo=True,
        )
    elif method == "random":
        g = torch.Generator(device="cpu").manual_seed(SPLIT_SEED + 7)
        proj = orthonormal(torch.randn(d, k, generator=g).to(device))
    elif method == "pca":
        x = h_arr[train_idx, layer, :].astype(np.float64)
        x = x - x.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        proj = orthonormal(torch.tensor(vt[:k].T.copy(), dtype=torch.float32, device=device))
    elif method == "probe":
        y = np.array([eval_set[i]["xy_true"] for i in train_idx], dtype=np.float64)
        x = h_arr[train_idx, layer, :].astype(np.float64)
        ridge = Ridge(alpha=PROBE_ALPHA).fit(x, y)
        w = torch.tensor(ridge.coef_.T, dtype=torch.float32, device=device)  # (d,2)
        proj = orthonormal(w)
    else:  # none / full
        proj = torch.zeros(d, max(k, 1), device=device)

    rows: list[dict[str, Any]] = []
    for a, b in eval_pairs:
        xy_a = eval_set[a]["xy_true"]
        xy_b = eval_set[b]["xy_true"]
        if method == "none":
            hook.enabled = False
        else:
            hook.proj = proj
            hook.h_b = torch.tensor(h_arr[b, layer], dtype=torch.float32, device=device)
            hook.mode = "ar"
            hook.full_replace = method == "full"
            hook.enabled = True
        parsed = generate_patched(processor, model, eval_set[a], device)
        hook.enabled = False

        if parsed is not None:
            to_a = float(np.linalg.norm(np.array(parsed) - np.array(xy_a)))
            to_b = float(np.linalg.norm(np.array(parsed) - np.array(xy_b)))
        else:
            to_a = to_b = float("nan")
        rows.append(
            {
                "a": a,
                "b": b,
                "xy_a": xy_a,
                "xy_b": xy_b,
                "gen": list(parsed) if parsed is not None else None,
                "to_a": to_a,
                "to_b": to_b,
                "parsed": parsed is not None,
                "success_b": parsed is not None and to_b <= OK_THRESHOLD,
                "moved": parsed is not None and to_b < to_a,
            }
        )

    parsed_ok = np.array([r["parsed"] for r in rows], dtype=bool)
    succ = np.array([r["success_b"] for r in rows], dtype=bool)
    moved = np.array([r["moved"] for r in rows], dtype=bool)
    to_b = np.array([r["to_b"] for r in rows], dtype=np.float64)
    to_a = np.array([r["to_a"] for r in rows], dtype=np.float64)

    # save P and measure the interchange perturbation magnitude (to compare the
    # size of the DAS edit with that of the random-subspace edit).
    pert_norm_median: float | None = None
    pert_frac_median: float | None = None
    if method not in ("none", "full"):
        p_np = proj.detach().cpu().numpy().astype(np.float64)
        a_idx = np.array([a for a, _ in eval_pairs])
        b_idx = np.array([b for _, b in eval_pairs])
        diffs = h_arr[b_idx, layer, :].astype(np.float64) - h_arr[a_idx, layer, :].astype(
            np.float64
        )
        proj_diff = (diffs @ p_np) @ p_np.T
        pn = np.linalg.norm(proj_diff, axis=1)
        fn = np.linalg.norm(diffs, axis=1)
        pert_norm_median = float(np.median(pn))
        pert_frac_median = float(np.median(pn / np.maximum(fn, 1e-9)))
        if not saved_basis:
            np.savez(
                OUT_DIR / f"das_interchange_{TAG}_L{layer}_{method}_k{k}_P.npz",
                P=p_np.astype(np.float32),
            )

    cell = {
        "spec": spec,
        "layer": layer,
        "method": method,
        "k": k,
        "n_pairs": len(rows),
        "parse_rate": float(parsed_ok.mean()),
        "success_b_rate": float(succ.mean()),
        "moved_rate": float(moved.mean()),
        "to_b_median": float(np.nanmedian(to_b)),
        "to_a_median": float(np.nanmedian(to_a)),
        "pert_norm_median": pert_norm_median,
        "pert_frac_median": pert_frac_median,
        "das_epoch_losses": epoch_losses,
        "per_pair": rows,
    }
    out_path = OUT_DIR / f"das_interchange_{TAG}_L{layer}_{method}_k{k}.json"
    out_path.write_text(json.dumps(cell, indent=2))
    handle.remove()
    print(
        f"cell '{spec}' done in {time.time() - t0:.0f}s: "
        f"success_B={cell['success_b_rate']:.3f} moved={cell['moved_rate']:.3f} "
        f"to_B_med={cell['to_b_median']:.4f} to_A_med={cell['to_a_median']:.4f} "
        f"-> {out_path}",
        flush=True,
    )


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def aggregate() -> None:
    """Combine all per-cell JSONs into a summary table."""
    cells = [
        json.loads(p.read_text())
        for p in sorted(OUT_DIR.glob(f"das_interchange_{TAG}_L*.json"))
        # canonical cell files of this exact tag (a longer tag that starts with it is excluded)
        if re.fullmatch(
            rf"das_interchange_{re.escape(TAG)}_L\d+_(das|none|full|random|probe|pca|placebo)_k\d+\.json",
            p.name,
        )
    ]
    if not cells:
        raise SystemExit("no das_interchange cells found")

    # Recompute success_b_rate at the current OK_THRESHOLD from per_pair `to_b`
    # instead of trusting the flags stored in the cell files.
    import math as _math
    for c in cells:
        pairs = c.get("per_pair", [])
        if not pairs:
            continue
        n = len(pairs)
        ok = sum(
            1 for r in pairs
            if r.get("to_b") is not None
            and not (isinstance(r["to_b"], float) and _math.isnan(r["to_b"]))
            and float(r["to_b"]) <= OK_THRESHOLD
        )
        c["success_b_rate"] = ok / n if n else 0.0

    summary = {"tag": TAG, **MODEL_LABEL, "cells": cells}
    out_json = OUT_DIR / f"das_interchange_{TAG}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_json}\n", flush=True)

    hdr = (
        f"{'cell':<20}{'n':<6}{'parse':<8}{'success_B':<12}"
        f"{'moved':<9}{'to_B_med':<11}{'to_A_med':<11}{'DAS loss':<16}"
    )
    print(hdr)
    print("-" * len(hdr))
    for c in sorted(cells, key=lambda c: (c["layer"], c["method"], c["k"])):
        el = c.get("das_epoch_losses") or []
        loss_s = f"{el[0]:.2f}->{el[-1]:.2f}" if el else "-"
        print(
            f"{c['spec']:<20}{c['n_pairs']:<6}{c['parse_rate']:<8.3f}"
            f"{c['success_b_rate']:<12.3f}{c['moved_rate']:<9.3f}"
            f"{c['to_b_median']:<11.4f}{c['to_a_median']:<11.4f}{loss_s:<16}"
        )

    print("\n=== interchange perturbation magnitude (norm control) ===")
    for c in sorted(cells, key=lambda c: (c["layer"], c["method"], c["k"])):
        pf = c.get("pert_frac_median")
        pn = c.get("pert_norm_median")
        if pf is not None:
            print(f"  {c['spec']:<18} pert_norm_med={pn:<10.3f}frac_of_full_diff={pf:.4f}")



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

    eval_set, h_arr = load_eval_set()
    train_idx, test_idx, eval_pairs = make_split(len(eval_set))
    print(
        f"split: train={len(train_idx)} test={len(test_idx)} eval_pairs={len(eval_pairs)}",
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

    hook = InterchangeHook()
    for spec in cells:
        run_cell(
            spec,
            eval_set,
            h_arr,
            train_idx,
            eval_pairs,
            model,
            processor,
            hook,
            layers,
            device,
        )
    print("\nall requested cells done.", flush=True)


if __name__ == "__main__":
    main()
