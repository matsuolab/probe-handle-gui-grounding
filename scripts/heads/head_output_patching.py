"""Output patching of five L27 heads toward a digit unembedding direction, Qwen2.5-VL-7B.

Tests whether the L27 heads H7/H10/H11/H12/H13 carry a digit-specific writing path.

Method (per-head substitution via an o_proj forward-pre-hook):
    For each head h in KEY_HEADS, modify the o_proj input slice x[:, -1, h*HD:(h+1)*HD]
    so that the head's contribution approximates alpha * |current write| * unit(lm_head[15+d]),
    using a Tikhonov-regularised pseudo-inverse of the head's o_proj slice.

Conditions:
    baseline          no patching
    force_d{d}_a{a}   fixed target digit d in {0, 5, 9}, strength a in {0.1, 0.3, 0.5, 1.0}
    true_digit_a{a}   target = the first digit of the ground-truth x coordinate,
                      at the same four strengths

Outputs, per sample and condition: the generated text, the parsed click and its
error, the hit flag, the digit emissions and how many of them equal the target digit
(target_digit_hit_rate for the fixed-digit conditions).

The digit rows are read from the pinned checkpoint snapshot (env
VLM_GS_QWEN_SNAPSHOT overrides the snapshot directory). VLM_GS_SHARD_START /
VLM_GS_SHARD_END split the samples into shards that
scripts/heads/merge_output_patching_shards.py merges.

Usage:
    uv run python scripts/heads/head_output_patching.py [n_samples=30]
Output: <RESULTS_DIR>/artifacts/head_output_patching/head_output_patching_n{N}[_shard...].json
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
from safetensors import safe_open
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from probe_handle.paths import DATA_DIR, RESULTS_DIR, model_snapshot

QWEN_SNAPSHOT = os.environ.get("VLM_GS_QWEN_SNAPSHOT") or model_snapshot(
    "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5"
)

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "head_output_patching"

BASE_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3

HIDDEN_DIM = 3584
NUM_HEADS = 28
HEAD_DIM = 128
TARGET_LAYER = 27
KEY_HEADS = (7, 10, 11, 12, 13)
DIGIT_BASE = 15  # token id for '0'
NUM_DIGITS = 10
MAX_NEW_TOKENS = 64

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
DIGIT_RE = re.compile(r"\d")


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


def parse_xy(text: str) -> tuple[float, float] | None:
    """Parse the click from the output text."""
    m = POINT_RE.search(text)
    if not m:
        return None
    return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0


def load_digit_unembed(qwen_snapshot: str) -> np.ndarray:
    """Load lm_head digit rows (10, D) from base snapshot."""
    idx = json.load((Path(qwen_snapshot) / "model.safetensors.index.json").open())["weight_map"]
    fp = str(Path(qwen_snapshot) / idx["lm_head.weight"])
    with safe_open(fp, framework="pt", device="cpu") as f:
        lm = f.get_tensor("lm_head.weight").to(torch.float32).numpy().astype(np.float64)
    return lm[DIGIT_BASE : DIGIT_BASE + NUM_DIGITS, :]  # (10, D)


def expected_digit_at(xn_c: float, yn_c: float, digit_pos: int) -> int | None:
    """Return the digit_pos-th digit of the ground-truth coordinates.

    digit_pos 0..2 = x_int digits (hundreds, tens, ones); 3..5 = y_int digits.
    """
    x_int = max(0, min(999, round(xn_c * 1000)))
    y_int = max(0, min(999, round(yn_c * 1000)))
    digits = f"{x_int:03d}{y_int:03d}"
    if digit_pos < 0 or digit_pos >= len(digits):
        return None
    return int(digits[digit_pos])


def run(n_samples: int) -> None:
    """L=27 KEY_HEADS per-head output patching: forced-digit and true-digit modes."""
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

    # Load lm_head digit rows (used as patch target directions).
    U_d_np = load_digit_unembed(QWEN_SNAPSHOT)  # (10, D)
    U_d_norms = np.linalg.norm(U_d_np, axis=1)
    print(f"lm_head digit row norms: {U_d_norms.round(2).tolist()}")
    U_d_unit = U_d_np / U_d_norms[:, None]
    U_d_unit_t = torch.tensor(U_d_unit, dtype=DTYPE, device=device)  # (10, D)

    # Compute per-head o_proj pseudo-inverse for the patch.
    o_w = (
        model.model.language_model.layers[TARGET_LAYER]
        .self_attn.o_proj.weight.detach()
        .to(torch.float32)
    )  # (D, num_heads * HD)
    pinv_per_head: dict[int, torch.Tensor] = {}
    for h in KEY_HEADS:
        sl = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
        o_w_h = o_w[:, sl]  # (D, HD)
        # Tikhonov-regularised pinv for stability.
        gram = o_w_h.T @ o_w_h
        reg = 1e-3 * torch.eye(HEAD_DIM, dtype=o_w_h.dtype, device=o_w_h.device)
        pinv_h = torch.linalg.solve(gram + reg, o_w_h.T)  # (HD, D)
        pinv_per_head[h] = pinv_h.to(DTYPE).to(device)
    print(f"Built pinv for L={TARGET_LAYER} KEY_HEADS={list(KEY_HEADS)}")

    # Hook state: configurable patch target.
    patch_state: dict[str, Any] = {
        "active": False,
        "alpha": 0.0,  # patch magnitude in units of original write norm
        "target_dir": None,  # (D,) unit vector
        "heads": KEY_HEADS,
    }

    def make_oproj_pre_hook():
        def fn(module: torch.nn.Module, args: tuple) -> None:
            if not patch_state["active"]:
                return
            x = args[0]  # (b, q, num_heads * HD)
            tdir = patch_state["target_dir"]  # (D,)
            alpha = patch_state["alpha"]
            o_w_local = module.weight  # (D, num_heads * HD)
            for h in patch_state["heads"]:
                sl = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
                # Current per-head write (last query position).
                cur_input = x[:, -1, sl]  # (b, HD)
                cur_write = cur_input @ o_w_local[:, sl].T  # (b, D)
                cur_norm = cur_write.norm(dim=-1, keepdim=True) + 1e-6  # (b, 1)
                # Target write = alpha * cur_norm * tdir
                target_write = alpha * cur_norm * tdir.view(1, -1)  # (b, D)
                new_input = target_write @ pinv_per_head[h].T  # (b, HD)
                x[:, -1, sl] = new_input

        return fn

    handle = model.model.language_model.layers[
        TARGET_LAYER
    ].self_attn.o_proj.register_forward_pre_hook(make_oproj_pre_hook())

    actions = load_action_lookup()
    samples = [json.loads(line) for line in AGENTNET_SAMPLES.read_text().splitlines()][
        : n_samples * 4
    ]  # buffer for filtering

    eval_samples: list[dict[str, Any]] = []
    for r in samples:
        if not actions.get(r["task_id"]):
            continue
        if not (AGENTNET_IMG_DIR / r["image"]).exists():
            continue
        eval_samples.append(r)
        if len(eval_samples) >= n_samples:
            break

    shard_start = int(os.environ.get("VLM_GS_SHARD_START", "0"))
    shard_end = int(os.environ.get("VLM_GS_SHARD_END", str(len(eval_samples))))
    shard_suffix = (
        f"_shard{shard_start:04d}-{shard_end:04d}"
        if (shard_start, shard_end) != (0, len(eval_samples))
        else ""
    )
    eval_samples = eval_samples[shard_start:shard_end]
    print(
        f"prepared {len(eval_samples)} eval samples "
        f"(shard [{shard_start}:{shard_end}] of {n_samples})",
        flush=True,
    )

    def generate_with_patch(
        inputs: dict[str, torch.Tensor],
        eos_id: int,
    ) -> tuple[list[int], list[str], list[int]]:
        """Greedy generation via model.generate(). The patch hook continues to fire
        on every step via the registered forward_pre_hook.

        Returns (generated_ids, generated_strs, digit_step_indices).
        """
        with torch.inference_mode():
            gen_out = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                eos_token_id=eos_id,
                pad_token_id=eos_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = gen_out[0, prompt_len:].tolist()
        generated_strs = [
            processor.tokenizer.decode([gid], skip_special_tokens=False) for gid in generated_ids
        ]
        digit_step_indices = [i for i, t in enumerate(generated_strs) if DIGIT_RE.search(t)]
        return generated_ids, generated_strs, digit_step_indices

    FORCED_DIGITS = (0, 5, 9)
    PATCH_ALPHAS = (0.1, 0.3, 0.5, 1.0)

    conditions: list[dict[str, Any]] = [{"name": "baseline", "kind": "off"}]
    for d in FORCED_DIGITS:
        for a in PATCH_ALPHAS:
            conditions.append(
                {"name": f"force_d{d}_a{a}", "kind": "fixed_digit", "digit": d, "alpha": a}
            )
    for a in PATCH_ALPHAS:
        conditions.append({"name": f"true_digit_a{a}", "kind": "true_digit", "alpha": a})

    results: list[dict[str, Any]] = []
    t0 = time.time()
    eos_id = processor.tokenizer.eos_token_id

    for s_idx, r in enumerate(eval_samples):
        action = actions[r["task_id"]]
        img = Image.open(AGENTNET_IMG_DIR / r["image"]).convert("RGB")
        xn, yn = r["click_xy_norm"]
        cropped, xn_c, yn_c = click_aware_crop(img, xn, yn)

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

        per_cond: list[dict[str, Any]] = []
        for cond in conditions:
            if cond["kind"] == "off":
                patch_state["active"] = False
            elif cond["kind"] == "fixed_digit":
                patch_state["active"] = True
                patch_state["alpha"] = float(cond["alpha"])
                patch_state["target_dir"] = U_d_unit_t[cond["digit"]]
            elif cond["kind"] == "true_digit":
                # Strategy: use the GT first-x-hundreds digit for ALL steps in this run.
                patch_state["active"] = True
                patch_state["alpha"] = float(cond["alpha"])
                d = expected_digit_at(xn_c, yn_c, 0) or 0
                patch_state["target_dir"] = U_d_unit_t[d]
            else:
                continue
            _gen_ids, gen_strs, dsi = generate_with_patch(inputs, eos_id)
            gen_text = "".join(gen_strs)
            parsed = parse_xy(gen_text)
            if parsed is not None:
                xy_pred = np.array(parsed)
                err_gen = float(np.linalg.norm(xy_pred - np.array([xn_c, yn_c])))
                ok = err_gen <= NEAR_RADIUS / GRID
            else:
                err_gen = float("nan")
                ok = False
            # Count digit emissions matching the target digit (for fixed_digit conds)
            target_digit_match = 0
            n_digit_emit = 0
            target_d = cond.get("digit")
            for i in dsi:
                tok = gen_strs[i].strip()
                for ch in tok:
                    if ch.isdigit():
                        n_digit_emit += 1
                        if target_d is not None and int(ch) == target_d:
                            target_digit_match += 1
            per_cond.append(
                {
                    "name": cond["name"],
                    "parsed": parsed,
                    "err_gen": err_gen,
                    "ok": ok,
                    "n_digit_emit": n_digit_emit,
                    "target_digit_match": target_digit_match,
                    "gen_text": gen_text[:120],
                }
            )

        results.append(
            {
                "task_id": r["task_id"],
                "xy_true": [float(xn_c), float(yn_c)],
                "per_cond": per_cond,
            }
        )

        if (s_idx + 1) % 5 == 0:
            dt = time.time() - t0
            print(
                f"  ... {s_idx + 1}/{len(eval_samples)} in {dt:.0f}s "
                f"({(s_idx + 1) / max(dt, 1):.2f}/s)",
                flush=True,
            )

    handle.remove()

    # Aggregate per condition
    summary = []
    for c_idx, cond in enumerate(conditions):
        rows = [s["per_cond"][c_idx] for s in results]
        n = len(rows)
        n_ok = sum(1 for r in rows if r["ok"])
        n_parsed = sum(1 for r in rows if r["parsed"] is not None)
        errs = [r["err_gen"] for r in rows if not np.isnan(r["err_gen"])]
        n_digit_total = sum(r["n_digit_emit"] for r in rows)
        n_match_total = sum(r["target_digit_match"] for r in rows)
        summary.append(
            {
                "name": cond["name"],
                "n_samples": n,
                "ok_rate": n_ok / max(n, 1),
                "parse_rate": n_parsed / max(n, 1),
                "err_gen_mean": float(np.mean(errs)) if errs else float("nan"),
                "target_digit_hit_rate": (
                    n_match_total / max(n_digit_total, 1)
                    if cond.get("kind") == "fixed_digit"
                    else None
                ),
                "n_digit_emit_total": n_digit_total,
            }
        )

    out_path = OUT_DIR / f"head_output_patching_n{n_samples}{shard_suffix}.json"
    out_path.write_text(
        json.dumps(
            {
                "conditions": conditions,
                "summary": summary,
                "results": results,
            },
            indent=2,
        )
    )
    print(f"\nwrote {out_path}", flush=True)

    print()
    print(f"{'condition':<22} {'ok':<6} {'parse':<7} {'err_gen':<10} {'tgt_hit':<10} {'n_dig':<6}")
    print("-" * 70)
    for s in summary:
        thr = f"{s['target_digit_hit_rate']:.3f}" if s["target_digit_hit_rate"] is not None else "-"
        print(
            f"{s['name']:<22} {s['ok_rate']:<6.3f} {s['parse_rate']:<7.3f} "
            f"{s['err_gen_mean']:<10.4f} {thr:<10} {s['n_digit_emit_total']:<6}"
        )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 30
    run(n)
