"""Gradient-times-activation (AtP-style) head attribution for the digit logit, Qwen2.5-VL-7B.

For head (L, h) and a selected token of the teacher-forced input (the
digit-bearing tokens of the text after the image; see "Scored positions"), the
score is

    s_{L,h,t} = a_{L,h,t} . dLoss_t / da_{L,h,t}

where t is the position that predicts the token, a_{L,h,t} is the per-head
pre-o_proj input slice at that position, and Loss_t is the cross-entropy of that
token. Each selected token has its own backward pass. For a zero-activation
baseline, -s is the first-order estimate of the loss change caused by zeroing the
head at that position (Kramar et al. 2024); the GradDrop and Q/K-softmax
corrections of AtP* are not applied.

Method:
    - Teacher forcing: prompt + ground-truth output tokens, no generation.
    - Per digit position: forward, take the logits at (pos - 1), cross-entropy
      against the ground-truth token, backward.
    - Capture the per-layer o_proj inputs (with retain_grad) and their gradients.
    - Accumulate the absolute and the signed score over digit positions and samples.

Scored positions. The teacher-forced input is the chat prompt (image, format text and
instruction) followed by the ground-truth coordinate string. The selected tokens are
all digit-bearing tokens of the text after the image: the digits of the coordinate
string and those of the prompt text, which states a coordinate range and an example
coordinate. The reason is the start of the scanned span: it is the token length of
the prompt before the image placeholder is expanded, which lies inside the image
tokens of the expanded input, so the span runs over the remaining image tokens (no
digits), the whole text prompt and the coordinate string. For a prompt token the
loss is the cross-entropy of that prompt token given the input before it.

Outputs the per-(L, h) mean absolute and mean signed scores (heads ranked by the
mean absolute score). scripts/heads/ablate_attribution_clusters.py reads this file.
The multi-model version with a probe-direction loss is scripts/heads/atp_attribution.py.

Usage:
    uv run python scripts/heads/atp_digit_logit_7b.py [n_samples=50]
Output: <RESULTS_DIR>/artifacts/atp_attribution/atp_attribution_qwen25vl_base_n{n_positions}.json
"""

from __future__ import annotations

import json
import re
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "atp_attribution"

BASE_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS

NUM_HEADS = 28
HEAD_DIM = 128
NUM_LAYERS = 28
HIDDEN_DIM = 3584
DIGIT_BASE = 15  # token id for '0'

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")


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


def build_gt_output(xn_c: float, yn_c: float) -> str:
    """Return the canonical GT click-coordinate string '(xxx, yyy)'."""
    x_int = max(0, min(999, round(xn_c * 1000)))
    y_int = max(0, min(999, round(yn_c * 1000)))
    return f"({x_int}, {y_int})"


def run(n_samples: int) -> None:
    """AtP-style attribution across all (L, h) using teacher-forced backward passes."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    print(f"Loading base {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    # Keep eval mode for dropout/etc. KEEP requires_grad=True on params so the
    # autograd graph is constructed; we don't run optimizer.step(), so params
    # are not modified. Param grads consume ~14GB (bf16).
    model.eval()

    actions = load_action_lookup()
    samples = [json.loads(line) for line in AGENTNET_SAMPLES.read_text().splitlines()][
        : n_samples * 4
    ]
    eval_samples = []
    for r in samples:
        if not actions.get(r["task_id"]):
            continue
        if not (AGENTNET_IMG_DIR / r["image"]).exists():
            continue
        eval_samples.append(r)
        if len(eval_samples) >= n_samples:
            break
    print(f"prepared {len(eval_samples)} eval samples", flush=True)

    # Per-(L, h) accumulators
    abs_score = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
    signed_score = np.zeros((NUM_LAYERS, NUM_HEADS), dtype=np.float64)
    n_obs = 0

    # Hook state: per-layer captured o_proj input tensor (retain_grad on)
    saved: dict[int, torch.Tensor] = {}

    def make_pre_hook(L: int):
        def fn(module: torch.nn.Module, args: tuple) -> None:
            x = args[0]
            x.retain_grad()
            saved[L] = x
            return None

        return fn

    handles = []
    for L in range(NUM_LAYERS):
        h = model.model.language_model.layers[L].self_attn.o_proj.register_forward_pre_hook(
            make_pre_hook(L)
        )
        handles.append(h)

    t0 = time.time()
    for s_idx, r in enumerate(eval_samples):
        action = actions[r["task_id"]]
        img = Image.open(AGENTNET_IMG_DIR / r["image"]).convert("RGB")
        xn, yn = r["click_xy_norm"]
        cropped, xn_c, yn_c = click_aware_crop(img, xn, yn)
        gt_text = build_gt_output(xn_c, yn_c)  # "(354, 678)"

        # Teacher-forced full input: prompt + gt_text (no generation)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": cropped},
                    {"type": "text", "text": build_prompt(action)},
                ],
            }
        ]
        prompt_text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_text = prompt_text + gt_text
        inputs = processor(
            text=[full_text], images=[cropped], return_tensors="pt", padding=True
        ).to(device)
        input_ids = inputs["input_ids"][0]
        prompt_ids = processor.tokenizer(prompt_text, return_tensors="pt").input_ids[0]
        # Span scanned for digit tokens. len(prompt_ids) is the prompt length before the
        # image placeholder is expanded, so the span starts inside the image tokens of
        # input_ids and covers the text prompt as well as the GT click string.
        gt_token_ids = input_ids[len(prompt_ids) :].tolist()
        gt_token_strs = [
            processor.tokenizer.decode([t], skip_special_tokens=False) for t in gt_token_ids
        ]
        # Positions of digit-bearing tokens within that span (prompt and answer)
        digit_emit_positions = [
            i for i, t in enumerate(gt_token_strs) if any(c.isdigit() for c in t)
        ]
        if not digit_emit_positions:
            continue

        # For each digit emit position, forward + backward on full input
        for emit_idx in digit_emit_positions:
            saved.clear()
            for p in model.parameters():
                if p.grad is not None:
                    p.grad = None
            absolute_pos = len(prompt_ids) + emit_idx  # position in full input_ids
            with torch.enable_grad():
                out = model(**inputs, use_cache=False)
                # Logits at position (absolute_pos - 1) predicts input_ids[absolute_pos].
                logit_pos = absolute_pos - 1
                logits = out.logits[0, logit_pos, :]  # (V,)
                target = input_ids[absolute_pos]
                log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                loss = -log_probs[target]
                loss.backward()

            # Capture per-(L, h) score at the predicting query position (logit_pos)
            for L in range(NUM_LAYERS):
                x = saved[L]
                g = x.grad
                if g is None:
                    continue
                x_last = x[0, logit_pos, :].detach().to(torch.float64)  # (H*HD,)
                g_last = g[0, logit_pos, :].detach().to(torch.float64)
                prod = (x_last * g_last).view(NUM_HEADS, HEAD_DIM)
                per_head = prod.sum(dim=1).cpu().numpy()  # (H,)
                abs_score[L] += np.abs(per_head)
                signed_score[L] += per_head
            n_obs += 1

        if (s_idx + 1) % 5 == 0:
            dt = time.time() - t0
            print(
                f"  ... {s_idx + 1}/{len(eval_samples)} in {dt:.0f}s "
                f"({(s_idx + 1) / max(dt, 1):.2f}/s, n_obs={n_obs})",
                flush=True,
            )

    for h in handles:
        h.remove()

    mean_abs = abs_score / max(n_obs, 1)
    mean_signed = signed_score / max(n_obs, 1)

    rows = []
    for L in range(NUM_LAYERS):
        for h in range(NUM_HEADS):
            rows.append(
                {
                    "layer": L,
                    "head": h,
                    "atp_abs": float(mean_abs[L, h]),
                    "atp_signed": float(mean_signed[L, h]),
                }
            )
    rows_by_abs = sorted(rows, key=lambda d: -d["atp_abs"])

    out_path = OUT_DIR / f"atp_attribution_qwen25vl_base_n{n_obs}.json"
    out_path.write_text(
        json.dumps(
            {
                "n_obs": int(n_obs),
                "n_samples_used": len(eval_samples),
                "by_atp_abs": rows_by_abs[:60],
                "all": rows,
            },
            indent=2,
        )
    )
    print(f"\nwrote {out_path}", flush=True)

    print()
    print("=== Top-20 (L, h) by |AtP-style score| ===")
    print(f"{'rk':<3} {'L':<3} {'H':<3} {'atp_abs':<10} {'atp_signed':<11}")
    for rk, d in enumerate(rows_by_abs[:20]):
        print(
            f"{rk:<3} {d['layer']:<3} {d['head']:<3} {d['atp_abs']:<10.4f} {d['atp_signed']:<11.4f}"
        )

    print()
    print("=== L=27 KEY_HEADS AtP-style rank ===")
    for L, h in [(27, 7), (27, 10), (27, 11), (27, 12), (27, 13)]:
        rank = next(i for i, d in enumerate(rows_by_abs) if d["layer"] == L and d["head"] == h)
        row = next(d for d in rows if d["layer"] == L and d["head"] == h)
        print(
            f"  L{L}H{h}: rank={rank + 1}/784, atp_abs={row['atp_abs']:.4f}, "
            f"atp_signed={row['atp_signed']:.4f}"
        )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 50
    run(n)
