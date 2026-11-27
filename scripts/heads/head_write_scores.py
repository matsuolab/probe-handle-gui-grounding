"""Per-head residual write mapped through the probe weights (WRITE scores).

For each (layer L, head h) of Qwen2.5-VL-7B-Instruct, capture the per-head
residual-stream write at the forward passes that predict a generated digit and
project it onto three targets:

    (1) the two rows of the probe weight matrix W_probe (raw weights)  -> probe_write_mag
    (2) the span of the ten digit unembedding rows, orthonormalised    -> Ud_span_write_mag
    (3) the raw lm_head digit rows                                     -> digit_row_write_mag

W_probe is a ridge probe (alpha=1.0) fitted at layer 18 on
<RESULTS_DIR>/artifacts/hidden_states/hidden_states_qwen25vl_base.npz, the file
written by scripts/heads/collect_base_states.py. The digit rows are
lm_head[15:25, :], read from the pinned checkpoint snapshot.

The score of a head is the root mean square, over samples, of the norm of its
projected write. Per-head decomposition: the attention output before o_proj has
shape (b, q_len, NUM_HEADS * HEAD_DIM); averaging it over the passes that predict a
generated digit of a sample, reshaping to (heads, head_dim) and applying the
corresponding slices of o_proj.weight gives each head's residual write.

Generation here is a manual greedy loop: the next token is the argmax of the raw
logits, without the repetition penalty of the checkpoint's generation settings.

Usage:
    uv run python scripts/heads/head_write_scores.py [n_samples=30]
Output: <RESULTS_DIR>/artifacts/head_attribution/head_ov_attribution_qwen25vl_base_n{N}.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from sklearn.linear_model import Ridge
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from probe_handle.paths import DATA_DIR, RESULTS_DIR, model_snapshot

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
HIDDEN_DIR = RESULTS_DIR / "artifacts" / "hidden_states"
OUT_DIR = RESULTS_DIR / "artifacts" / "head_attribution"

BASE_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN_SNAPSHOT = model_snapshot(
    "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"
)
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
HIDDEN_DIM = 3584
NUM_HEADS = 28
HEAD_DIM = 128
NUM_LAYERS = 28
TARGET_LAYER = 18
DIGIT_IDS = list(range(15, 25))
MAX_NEW_TOKENS = 64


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


def click_aware_crop(img: Image.Image, xn: float, yn: float) -> tuple[Image.Image, float, float]:
    """Crop to the click-containing square."""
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
    """Point prompt (the default mode of collect_base_states.py)."""
    return (
        "Look at this UI screenshot. Find the element described below and "
        "output ONLY the click coordinates as a single point (x, y), where x "
        "and y are integers from 0 to 1000 normalised to the image. Do not "
        "include any other text. Example output: (354, 678)\n\n"
        f"Target element: {action}"
    )


def fit_probe(layer: int = TARGET_LAYER) -> np.ndarray:
    """Fit ridge probe on base Qwen2.5-VL hidden_states at chosen layer."""
    data = np.load(HIDDEN_DIR / "hidden_states_qwen25vl_base.npz", allow_pickle=True)
    H = data["H"][:, layer, :].astype(np.float64)
    Y = data["Y"].astype(np.float64)
    ridge = Ridge(alpha=1.0).fit(H, Y)
    return ridge.coef_.copy()  # (2, D)


def load_digit_unembed() -> np.ndarray:
    """Load lm_head digit rows (10, D) from base snapshot."""
    idx = json.load((Path(QWEN_SNAPSHOT) / "model.safetensors.index.json").open())["weight_map"]
    fp = str(Path(QWEN_SNAPSHOT) / idx["lm_head.weight"])
    with safe_open(fp, framework="pt", device="cpu") as f:
        lm = f.get_tensor("lm_head.weight").to(torch.float32).numpy().astype(np.float64)
    return lm[DIGIT_IDS, :]  # (10, D)


def run(n_samples: int) -> None:
    """Per-head OV attribution across n_samples AgentNet examples."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    print(f"Loading base {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    model.eval()

    print("Fitting ridge probe on hidden_states_qwen25vl_base.npz @ L=18 ...", flush=True)
    W_probe = fit_probe(TARGET_LAYER)  # (2, D)
    print(f"  probe coef shape: {W_probe.shape}")

    print("Loading digit unembedding rows ...", flush=True)
    U_d = load_digit_unembed()  # (10, D)
    Q_Ud, _ = np.linalg.qr(U_d.T)
    Q_Ud = Q_Ud[:, :10]  # (D, 10)

    # Pre-extract per-head o_proj weight slices to CPU numpy.
    print("Caching o_proj per-head weight slices ...", flush=True)
    o_per_head_np: dict[int, np.ndarray] = {}
    for L in range(NUM_LAYERS):
        o_w = model.model.language_model.layers[L].self_attn.o_proj.weight.detach()
        o_w_ph = o_w.reshape(HIDDEN_DIM, NUM_HEADS, HEAD_DIM)
        o_per_head_np[L] = o_w_ph.float().cpu().numpy()

    # Online accumulators: (L, h) -> Σ(write_proj^2) and count
    sq_probe = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
    sq_probe_x = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
    sq_probe_y = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
    sq_ud = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
    sq_digit_row = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
    sq_norm = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
    count = 0

    captured_by_layer: dict[int, list[torch.Tensor]] = {L: [] for L in range(NUM_LAYERS)}

    def make_hook(L: int):
        def fn(module: torch.nn.Module, args: tuple) -> None:  # pre-hook
            x = args[0]  # (b, q_len, HIDDEN)
            captured_by_layer[L].append(x[:, -1, :].detach())

        return fn

    handles = []
    for L in range(NUM_LAYERS):
        h = model.model.language_model.layers[L].self_attn.o_proj.register_forward_pre_hook(
            make_hook(L)
        )
        handles.append(h)

    actions = load_action_lookup()
    samples = [json.loads(line) for line in AGENTNET_SAMPLES.read_text().splitlines()][:n_samples]

    n_no_action = 0
    n_no_digits = 0
    t0 = time.time()

    for r in samples:
        action = actions.get(r["task_id"])
        if not action:
            n_no_action += 1
            continue
        img_path = AGENTNET_IMG_DIR / r["image"]
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        xn, yn = r["click_xy_norm"]
        cropped, _xn_c, _yn_c = click_aware_crop(img, xn, yn)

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
        inputs = processor(text=[text], images=[cropped], return_tensors="pt", padding=True)
        inputs_dev = {k: v.to(device) for k, v in inputs.items()}

        for L in range(NUM_LAYERS):
            captured_by_layer[L].clear()

        eos_id = processor.tokenizer.eos_token_id
        generated_ids: list[int] = []
        generated_strs: list[str] = []
        with torch.inference_mode():
            out = model(**inputs_dev, use_cache=True)
            past_kv = out.past_key_values
            next_id = out.logits[:, -1, :].argmax(-1, keepdim=True)
            for _step in range(MAX_NEW_TOKENS):
                gid = int(next_id.item())
                generated_ids.append(gid)
                generated_strs.append(processor.tokenizer.decode([gid], skip_special_tokens=False))
                if gid == eos_id:
                    break
                out = model(input_ids=next_id, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_id = out.logits[:, -1, :].argmax(-1, keepdim=True)

        digit_step_indices = [
            i for i, t in enumerate(generated_strs) if any(c.isdigit() for c in t)
        ]
        if not digit_step_indices:
            n_no_digits += 1
            continue

        # captured_by_layer[L][i] is the activation that produced generated_ids[i].
        # Average pre-o_proj over digit steps for each layer, then per-head decompose.
        for L in range(NUM_LAYERS):
            steps = [captured_by_layer[L][i] for i in digit_step_indices]
            avg = torch.stack(steps, dim=0).mean(dim=0).float().cpu().numpy()  # (b, D)
            avg = avg.squeeze(0)  # (D,)
            per_head_input = avg.reshape(NUM_HEADS, HEAD_DIM)  # (H, d)
            # per_head_writes: (H, HIDDEN)
            per_head_writes = np.einsum(
                "ohd, hd -> ho", o_per_head_np[L].astype(np.float64), per_head_input
            )
            # Project onto probe row-space (2, D)
            probe_proj = per_head_writes @ W_probe.T  # (H, 2)
            sq_probe[L] += (probe_proj**2).sum(axis=1)
            sq_probe_x[L] += probe_proj[:, 0] ** 2
            sq_probe_y[L] += probe_proj[:, 1] ** 2
            # Project onto Q_Ud (orthonormal, rank 10)
            ud_proj = per_head_writes @ Q_Ud  # (H, 10)
            sq_ud[L] += (ud_proj**2).sum(axis=1)
            # Project onto raw lm_head digit rows
            row_proj = per_head_writes @ U_d.T  # (H, 10)
            sq_digit_row[L] += (row_proj**2).sum(axis=1)
            # Overall norm (full-D)
            sq_norm[L] += (per_head_writes**2).sum(axis=1)

        count += 1
        if count % 5 == 0:
            dt = time.time() - t0
            print(
                f"  ... {count}/{n_samples} in {dt:.0f}s "
                f"({count / max(dt, 1):.2f}/s, no_digits={n_no_digits})",
                flush=True,
            )

    for h in handles:
        h.remove()

    mean_probe = sq_probe / max(count, 1)
    mean_probe_x = sq_probe_x / max(count, 1)
    mean_probe_y = sq_probe_y / max(count, 1)
    mean_ud = sq_ud / max(count, 1)
    mean_digit_row = sq_digit_row / max(count, 1)
    mean_norm_sq = sq_norm / max(count, 1)

    rows: list[dict[str, Any]] = []
    for L in range(NUM_LAYERS):
        for h in range(NUM_HEADS):
            rows.append(
                {
                    "layer": L,
                    "head": h,
                    "probe_write_mag": float(np.sqrt(mean_probe[L, h])),
                    "probe_x_mag": float(np.sqrt(mean_probe_x[L, h])),
                    "probe_y_mag": float(np.sqrt(mean_probe_y[L, h])),
                    "Ud_span_write_mag": float(np.sqrt(mean_ud[L, h])),
                    "digit_row_write_mag": float(np.sqrt(mean_digit_row[L, h])),
                    "norm": float(np.sqrt(mean_norm_sq[L, h])),
                }
            )

    rows_by_probe = sorted(rows, key=lambda d: -d["probe_write_mag"])
    rows_by_ud = sorted(rows, key=lambda d: -d["Ud_span_write_mag"])

    out = OUT_DIR / f"head_ov_attribution_qwen25vl_base_n{count}.json"
    out.write_text(
        json.dumps(
            {
                "n_samples_used": count,
                "n_no_action": n_no_action,
                "n_no_digits": n_no_digits,
                "target_layer": TARGET_LAYER,
                "by_probe": rows_by_probe[:60],
                "by_ud": rows_by_ud[:60],
                "all": rows,
            },
            indent=2,
        )
    )
    print(f"\nwrote {out}", flush=True)

    print()
    print("=== Top-20 by probe_write_mag (coordinate writer heads) ===")
    print(
        f"{'rk':<3} {'L':<3} {'H':<3} {'probe_mag':<10} "
        f"{'x_mag':<9} {'y_mag':<9} {'Ud_span':<9} {'digit_row':<10} {'norm':<8}"
    )
    for rk, d in enumerate(rows_by_probe[:20]):
        print(
            f"{rk:<3} {d['layer']:<3} {d['head']:<3} "
            f"{d['probe_write_mag']:<10.4f} {d['probe_x_mag']:<9.4f} "
            f"{d['probe_y_mag']:<9.4f} {d['Ud_span_write_mag']:<9.4f} "
            f"{d['digit_row_write_mag']:<10.4f} {d['norm']:<8.4f}"
        )

    print()
    print("=== Top-20 by Ud_span_write_mag (span(U_d) writer heads) ===")
    print(
        f"{'rk':<3} {'L':<3} {'H':<3} {'Ud_span':<9} "
        f"{'probe_mag':<10} {'x_mag':<9} {'y_mag':<9} {'digit_row':<10} {'norm':<8}"
    )
    for rk, d in enumerate(rows_by_ud[:20]):
        print(
            f"{rk:<3} {d['layer']:<3} {d['head']:<3} "
            f"{d['Ud_span_write_mag']:<9.4f} {d['probe_write_mag']:<10.4f} "
            f"{d['probe_x_mag']:<9.4f} {d['probe_y_mag']:<9.4f} "
            f"{d['digit_row_write_mag']:<10.4f} {d['norm']:<8.4f}"
        )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 30
    run(n)
