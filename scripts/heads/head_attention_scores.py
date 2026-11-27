"""Per-head attention to the target patch at steps predicting a digit (READ scores).

For each (layer L, head h) of Qwen2.5-VL-7B-Instruct, capture the attention map
from the last query position to the image-patch tokens at every generation step
that predicts a generated digit (the forward pass whose output is the digit), and
compare it with the ground-truth target patch on the 24x24 grid.

Per digit step and per (L, h):
    attn_at_target  raw attention mass on the target patch
    attn_in_3x3     mass within Chebyshev distance <= 1 of the target patch
    attn_in_5x5     mass within Chebyshev distance <= 2
    argmax_dist     Chebyshev distance from the argmax patch to the target
    iou_top9_3x3    IoU(top-9 attended patches, 3x3 box around the target)  [iou@9]
    iou_top25_5x5   IoU(top-25 attended patches, 5x5 box around the target)

Aggregates: the mean over all digit steps and samples per (L, h), the mean per
(L, h, digit position) for the first four digits, and per-sample records for the
five L27 heads in KEY_HEADS.

An optional LoRA adapter directory (written by scripts/heads/train_lora.py) is
loaded on top of the base model for the base-versus-LoRA comparison.

Usage:
    uv run python scripts/heads/head_attention_scores.py [n_samples=50] [adapter_path] [tag]
Examples:
    uv run python scripts/heads/head_attention_scores.py 1000                  # base model
    uv run python scripts/heads/head_attention_scores.py 50 adapters/balanced  # with adapter
Output: <RESULTS_DIR>/artifacts/head_attention_dynamics/head_attention_dynamics_{tag}_n{N}.json
(tag defaults to qwen25vl_base, or lora_<adapter dir name>).
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "head_attention_dynamics"

BASE_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NUM_HEADS = 28
NUM_LAYERS = 28
N_VISUAL = GRID * GRID
MAX_NEW_TOKENS = 64
TOPK_3X3 = 9
TOPK_5X5 = 25
MAX_DIGIT_POS = 4

# Five L27 heads tracked individually (per-digit-position table and per-sample records).
KEY_HEADS: list[tuple[int, int]] = [(27, 10), (27, 13), (27, 12), (27, 11), (27, 7)]
DIGIT_RE = re.compile(r"\d")

METRIC_KEYS = [
    "attn_at_target",
    "attn_in_3x3",
    "attn_in_5x5",
    "argmax_dist",
    "iou_top9_3x3",
    "iou_top25_5x5",
]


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
    """Point prompt of the Qwen2.5-VL runs."""
    return (
        "Look at this UI screenshot. Find the element described below and "
        "output ONLY the click coordinates as a single point (x, y), where x "
        "and y are integers from 0 to 1000 normalised to the image. Do not "
        "include any other text. Example output: (354, 678)\n\n"
        f"Target element: {action}"
    )


def patch_idx(xn: float, yn: float) -> int | None:
    """Map normalised (xn, yn) to flat 24×24 patch index, or None if OOB."""
    if not (0.0 <= xn < 1.0 and 0.0 <= yn < 1.0):
        return None
    px = min(int(xn * GRID), GRID - 1)
    py = min(int(yn * GRID), GRID - 1)
    return py * GRID + px


def neighborhood(target: int, radius: int) -> np.ndarray:
    """Flat indices within Chebyshev <= radius of target on the 24×24 grid."""
    tx, ty = target % GRID, target // GRID
    idxs: list[int] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            nx, ny = tx + dx, ty + dy
            if 0 <= nx < GRID and 0 <= ny < GRID:
                idxs.append(ny * GRID + nx)
    return np.array(idxs, dtype=np.int64)


def compute_metrics_batch(attn_vis: np.ndarray, target: int) -> dict[str, np.ndarray]:
    """Compute READ-side metrics for (H, N_VISUAL) attention block vs GT patch.

    Returns dict of per-head (H,) arrays.
    """
    nbr3 = neighborhood(target, 1)
    nbr5 = neighborhood(target, 2)
    gt3_set = set(nbr3.tolist())
    gt5_set = set(nbr5.tolist())

    argmax_patch = np.argmax(attn_vis, axis=1)  # (H,)
    attn_at_target = attn_vis[:, target]
    attn_in_3x3 = attn_vis[:, nbr3].sum(axis=1)
    attn_in_5x5 = attn_vis[:, nbr5].sum(axis=1)

    target_x, target_y = target % GRID, target // GRID
    argmax_x = argmax_patch % GRID
    argmax_y = argmax_patch // GRID
    argmax_dist = np.maximum(np.abs(argmax_x - target_x), np.abs(argmax_y - target_y)).astype(
        np.float64
    )

    n_heads = attn_vis.shape[0]
    iou_top9 = np.zeros(n_heads, dtype=np.float64)
    iou_top25 = np.zeros(n_heads, dtype=np.float64)
    for h in range(n_heads):
        attn_h = attn_vis[h]
        top9 = set(np.argpartition(-attn_h, TOPK_3X3)[:TOPK_3X3].tolist())
        iou_top9[h] = len(top9 & gt3_set) / max(len(top9 | gt3_set), 1)
        top25 = set(np.argpartition(-attn_h, TOPK_5X5)[:TOPK_5X5].tolist())
        iou_top25[h] = len(top25 & gt5_set) / max(len(top25 | gt5_set), 1)

    return {
        "attn_at_target": attn_at_target.astype(np.float64),
        "attn_in_3x3": attn_in_3x3.astype(np.float64),
        "attn_in_5x5": attn_in_5x5.astype(np.float64),
        "argmax_dist": argmax_dist,
        "iou_top9_3x3": iou_top9,
        "iou_top25_5x5": iou_top25,
        "argmax_patch": argmax_patch.astype(np.int64),
    }


def run(n_samples: int, adapter_path: Path | None, tag: str) -> None:
    """Per-(L, h) attention IoU vs click target, optionally with LoRA adapter."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    print(f"Loading base {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    if adapter_path is not None:
        from peft import PeftModel

        if not adapter_path.exists():
            raise SystemExit(f"adapter dir not found: {adapter_path}")
        print(f"Loading LoRA adapter {adapter_path} ...", flush=True)
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()

    image_token_id = model.config.image_token_id
    print(f"image_token_id = {image_token_id}", flush=True)

    actions = load_action_lookup()
    samples = [json.loads(line) for line in AGENTNET_SAMPLES.read_text().splitlines()]

    # Per-(L, h) accumulators
    sums = {k: np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64) for k in METRIC_KEYS}
    n_per_lh = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.int64)
    # Per-(L, h, digit_pos) accumulators
    sums_pos = {
        k: np.zeros((NUM_LAYERS, NUM_HEADS, MAX_DIGIT_POS), dtype=np.float64) for k in METRIC_KEYS
    }
    n_per_lh_pos = np.zeros((NUM_LAYERS, NUM_HEADS, MAX_DIGIT_POS), dtype=np.int64)

    per_sample_rows: list[dict[str, Any]] = []

    n_done = 0
    n_no_action = 0
    n_no_digits = 0
    n_no_target = 0
    n_vis_mismatch = 0
    t0 = time.time()

    for r in samples:
        if n_done >= n_samples:
            break
        action = actions.get(r["task_id"])
        if not action:
            n_no_action += 1
            continue
        img_path = AGENTNET_IMG_DIR / r["image"]
        if not img_path.exists():
            continue
        img = Image.open(img_path).convert("RGB")
        xn, yn = r["click_xy_norm"]
        cropped, xn_c, yn_c = click_aware_crop(img, xn, yn)
        target = patch_idx(xn_c, yn_c)
        if target is None:
            n_no_target += 1
            continue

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

        pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]
        if pos.numel() == 0:
            n_vis_mismatch += 1
            continue
        vstart, vend = int(pos[0].item()), int(pos[-1].item()) + 1
        if vend - vstart != N_VISUAL:
            n_vis_mismatch += 1
            continue

        # Use model.generate() with output_attentions=True.
        with torch.inference_mode():
            gen_out = model.generate(  # type: ignore[misc]
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                output_attentions=True,
                return_dict_in_generate=True,
            )
        gen_ids = gen_out.sequences[0, inputs["input_ids"].shape[1] :]
        generated_strs = [
            processor.tokenizer.decode([t], skip_special_tokens=False) for t in gen_ids
        ]
        all_attentions = gen_out.attentions or []
        # all_attentions[i] is the per-layer attention tuple at step i; the last
        # query position of step i emitted token_strs[i].

        digit_step_indices = [i for i, t in enumerate(generated_strs) if DIGIT_RE.search(t)]
        if not digit_step_indices:
            n_no_digits += 1
            del all_attentions
            continue

        def slice_visual(step_attns: Any, vs: int = vstart, ve: int = vend) -> list[np.ndarray]:
            """Extract per-layer (H, N_VISUAL) attention to visuals at the last query."""
            res: list[np.ndarray] = []
            for layer_attn in step_attns:  # each (1, H, q_len, kv_len)
                last_q = layer_attn[0, :, -1, vs:ve]
                res.append(last_q.float().cpu().numpy())
            return res

        sample_rec: list[dict[str, Any]] = []
        for digit_pos, step_idx in enumerate(digit_step_indices):
            if step_idx >= len(all_attentions):
                continue
            attn_per_layer = slice_visual(all_attentions[step_idx])
            for L in range(NUM_LAYERS):
                vis = attn_per_layer[L]  # (H, N_VISUAL)
                m = compute_metrics_batch(vis, target)
                for k in METRIC_KEYS:
                    sums[k][L] += m[k]
                    if digit_pos < MAX_DIGIT_POS:
                        sums_pos[k][L, :, digit_pos] += m[k]
                n_per_lh[L] += 1
                if digit_pos < MAX_DIGIT_POS:
                    n_per_lh_pos[L, :, digit_pos] += 1
            for Lk, hk in KEY_HEADS:
                attn_per_layer_k = attn_per_layer[Lk]
                m_k = compute_metrics_batch(attn_per_layer_k, target)
                sample_rec.append(
                    {
                        "step_idx": int(step_idx),
                        "digit_pos": int(digit_pos),
                        "token": generated_strs[step_idx],
                        "layer": Lk,
                        "head": hk,
                        **{k: float(m_k[k][hk]) for k in METRIC_KEYS},
                        "argmax_patch": int(m_k["argmax_patch"][hk]),
                    }
                )

        per_sample_rows.append(
            {
                "task_id": r["task_id"],
                "target_patch": int(target),
                "xn_c": float(xn_c),
                "yn_c": float(yn_c),
                "n_digit_steps": len(digit_step_indices),
                "tokens_at_digit_steps": [
                    generated_strs[i] for i in digit_step_indices[:MAX_DIGIT_POS]
                ],
                "gen_text": "".join(generated_strs)[:200],
                "key_head_per_step": sample_rec,
            }
        )

        del all_attentions

        n_done += 1
        if n_done % 5 == 0:
            dt = time.time() - t0
            print(
                f"  ... {n_done}/{n_samples} in {dt:.0f}s "
                f"({n_done / max(dt, 1):.2f}/s, no_digits={n_no_digits}, "
                f"no_target={n_no_target}, vis_mismatch={n_vis_mismatch})",
                flush=True,
            )

    # Aggregate
    mean_by_lh = {k: sums[k] / np.maximum(n_per_lh, 1).astype(np.float64) for k in METRIC_KEYS}
    mean_by_lh_pos = {
        k: sums_pos[k] / np.maximum(n_per_lh_pos, 1).astype(np.float64) for k in METRIC_KEYS
    }

    rows: list[dict[str, Any]] = []
    for L in range(NUM_LAYERS):
        for h in range(NUM_HEADS):
            rows.append(
                {
                    "layer": L,
                    "head": h,
                    **{k: float(mean_by_lh[k][L, h]) for k in METRIC_KEYS},
                    "n_obs": int(n_per_lh[L, h]),
                }
            )
    rows_by_iou9 = sorted(rows, key=lambda d: -d["iou_top9_3x3"])
    rows_by_atntgt = sorted(rows, key=lambda d: -d["attn_at_target"])
    rows_by_argmin = sorted(rows, key=lambda d: d["argmax_dist"])

    key_per_pos: dict[str, dict[int, dict[str, float]]] = {}
    for L, h in KEY_HEADS:
        key_per_pos[f"L{L}H{h}"] = {}
        for p in range(MAX_DIGIT_POS):
            n_obs = int(n_per_lh_pos[L, h, p])
            if n_obs == 0:
                continue
            entry = {k: float(mean_by_lh_pos[k][L, h, p]) for k in METRIC_KEYS}
            entry["n_obs"] = float(n_obs)
            key_per_pos[f"L{L}H{h}"][p] = entry

    out = OUT_DIR / f"head_attention_dynamics_{tag}_n{n_done}.json"
    out.write_text(
        json.dumps(
            {
                "tag": tag,
                "adapter": str(adapter_path) if adapter_path else None,
                "n_samples_used": n_done,
                "n_no_action": n_no_action,
                "n_no_digits": n_no_digits,
                "n_no_target": n_no_target,
                "n_vis_mismatch": n_vis_mismatch,
                "key_heads": KEY_HEADS,
                "by_iou_top9": rows_by_iou9[:60],
                "by_attn_at_target": rows_by_atntgt[:60],
                "by_argmax_dist_asc": rows_by_argmin[:60],
                "all": rows,
                "key_per_digit_pos": key_per_pos,
                "per_sample": per_sample_rows,
            },
            indent=2,
        )
    )
    print(f"\nwrote {out}", flush=True)

    print()
    print("=== Top-20 (L, h) by iou_top9_3x3 ===")
    print(
        f"{'rk':<3} {'L':<3} {'H':<3} {'iou9':<7} {'iou25':<7} "
        f"{'attn@tgt':<10} {'mass3x3':<9} {'argmax_d':<9}"
    )
    for rk, d in enumerate(rows_by_iou9[:20]):
        print(
            f"{rk:<3} {d['layer']:<3} {d['head']:<3} "
            f"{d['iou_top9_3x3']:<7.3f} {d['iou_top25_5x5']:<7.3f} "
            f"{d['attn_at_target']:<10.4f} {d['attn_in_3x3']:<9.4f} "
            f"{d['argmax_dist']:<9.2f}"
        )

    print()
    print("=== KEY HEADS (five L27 heads) ===")
    print(
        f"{'L':<3} {'H':<3} {'iou9':<7} {'iou25':<7} "
        f"{'attn@tgt':<10} {'mass3x3':<9} {'argmax_d':<9}"
    )
    for L, h in KEY_HEADS:
        row = next(r for r in rows if r["layer"] == L and r["head"] == h)
        print(
            f"{L:<3} {h:<3} "
            f"{row['iou_top9_3x3']:<7.3f} {row['iou_top25_5x5']:<7.3f} "
            f"{row['attn_at_target']:<10.4f} {row['attn_in_3x3']:<9.4f} "
            f"{row['argmax_dist']:<9.2f}"
        )

    print()
    print("=== Per-digit-position table for KEY_HEADS (iou_top9_3x3) ===")
    print(f"{'head':<10} {'digit_pos=0':<12} {'1':<10} {'2':<10} {'3':<10}")
    for L, h in KEY_HEADS:
        cells = []
        for p in range(MAX_DIGIT_POS):
            if p in key_per_pos[f"L{L}H{h}"]:
                cells.append(f"{key_per_pos[f'L{L}H{h}'][p]['iou_top9_3x3']:.3f}")
            else:
                cells.append("-")
        print(f"L{L}H{h:<2}     " + "   ".join(f"{c:<9}" for c in cells))


if __name__ == "__main__":
    n_arg = int(sys.argv[1]) if len(sys.argv) >= 2 else 50
    adapter_arg = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[2] else None
    tag_arg = sys.argv[3] if len(sys.argv) >= 4 else None
    ap = Path(adapter_arg) if adapter_arg else None
    if tag_arg is None:
        tag_arg = "qwen25vl_base" if ap is None else f"lora_{ap.name}"
    run(n_arg, ap, tag_arg)
