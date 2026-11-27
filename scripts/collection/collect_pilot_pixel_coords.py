"""VLMs on AgentNet: inference and hidden-state collection (200-task pilot).

Handles Holo1.5-7B.

Outputs:
    <RESULTS_DIR>/artifacts/grounding/grounding_gen_<tag>.json
    <RESULTS_DIR>/artifacts/hidden_states/hidden_states_<tag>.npz
Both directories must exist.

Usage:
    uv run python scripts/collection/collect_pilot_pixel_coords.py <model_kind> <out_tag> [n=200] [device=cuda:0]
        model_kind: holo15
"""

from __future__ import annotations

import json
import re
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"

DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
RESIZED_SIDE = GRID * EFFECTIVE_PATCH  # 672 pixels
MAX_PIXELS = RESIZED_SIDE * RESIZED_SIDE
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "holo15": {
        "hf_id": "Hcompany/Holo1.5-7B",
        "prompt_kind": "json",
    },
}

# Output regex per model_kind
JSON_RE = re.compile(r'\{[^{}]*?"x"\s*:\s*(\d+)[^{}]*?"y"\s*:\s*(\d+)[^{}]*?\}')


def load_action_lookup() -> dict[str, str]:
    """task_id -> action."""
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


def patch_xy(idx: int) -> tuple[int, int]:
    """Flat patch idx → (col, row)."""
    return idx % GRID, idx // GRID


def chebyshev(a: int, b: int) -> int:
    """Chebyshev distance between two flat patch indices."""
    ax, ay = patch_xy(a)
    bx, by = patch_xy(b)
    return max(abs(ax - bx), abs(ay - by))


def patch_idx(xn: float, yn: float) -> int | None:
    """Map (xn, yn) → 24x24 patch idx."""
    if not (0.0 <= xn < 1.0 and 0.0 <= yn < 1.0):
        return None
    px = min(int(xn * GRID), GRID - 1)
    py = min(int(yn * GRID), GRID - 1)
    return py * GRID + px


def build_prompt(prompt_kind: str, action: str) -> str:
    """Return the user-text content for the given model."""
    if prompt_kind == "json":
        # Holo1.5: matching cookbook prompt with full pydantic schema.
        schema = (
            '{"description": "Click at absolute coordinates.", '
            '"properties": {'
            '"action": {"default": "click_absolute", "enum": ["click_absolute"], '
            '"title": "Action", "type": "string"}, '
            '"x": {"description": "The x coordinate, number of pixels from the '
            'left edge.", "title": "X", "type": "integer"}, '
            '"y": {"description": "The y coordinate, number of pixels from the '
            'top edge.", "title": "Y", "type": "integer"}}, '
            '"required": ["x", "y"], '
            '"title": "ClickAbsoluteAction", "type": "object"}'
        )
        return (
            "Localize an element on the GUI image according to the provided "
            "target and output a click position.\n"
            f"     * You must output a valid JSON following the format: {schema}\n"
            f"     Your target is:\n{action}"
        )
    raise ValueError(prompt_kind)


def parse_pixel(text: str, prompt_kind: str) -> tuple[float, float] | None:
    """Parse the click from the output text."""
    if prompt_kind == "json":
        m = JSON_RE.search(text)
        if m is None:
            return None
        x, y = int(m.group(1)), int(m.group(2))
    else:
        return None
    return float(x) / RESIZED_SIDE, float(y) / RESIZED_SIDE


def main() -> None:
    """Run VLM collect."""
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    model_kind = sys.argv[1]
    tag = sys.argv[2]
    n_samples = int(sys.argv[3]) if len(sys.argv) >= 4 else 200
    device = sys.argv[4] if len(sys.argv) >= 5 else "cuda:0"

    if model_kind not in MODEL_CONFIGS:
        raise SystemExit(f"unknown model_kind {model_kind}")
    cfg = MODEL_CONFIGS[model_kind]
    model_id = cfg["hf_id"]
    prompt_kind = cfg["prompt_kind"]

    print(f"Loading {model_id} on {device} (prompt_kind={prompt_kind}) ...")
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    model.eval()

    actions = load_action_lookup()
    samples = [json.loads(line) for line in AGENTNET_SAMPLES.read_text().splitlines()]
    samples = samples[:n_samples]
    print(f"Loaded {len(samples)} samples")

    rows: list[dict[str, Any]] = []
    h_list: list[np.ndarray] = []
    y_list: list[tuple[float, float]] = []
    task_ids_h: list[str] = []
    n_steps_list: list[int] = []

    n_done = 0
    n_no_action = 0
    n_parse_fail = 0
    t0 = time.time()
    n_layers_global = -1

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
        cropped, xn_c, yn_c = click_aware_crop(img, xn, yn)
        target = patch_idx(xn_c, yn_c)
        if target is None:
            continue

        text_prompt = build_prompt(prompt_kind, action)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": cropped},
                    {"type": "text", "text": text_prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[cropped], return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.inference_mode():
            gen_kwargs: dict[str, Any] = dict(
                max_new_tokens=128,
                do_sample=False,
                output_hidden_states=True,
                return_dict_in_generate=True,
            )
            if prompt_kind == "json":
                # Force longer gen by disabling the standard eos so the JSON can close with '}'.
                gen_kwargs["eos_token_id"] = []
            output = model.generate(**inputs, **gen_kwargs)  # type: ignore[misc]

        gen_ids = output.sequences[0, inputs["input_ids"].shape[1] :]
        out_text = processor.batch_decode([gen_ids], skip_special_tokens=False)[0]
        token_strs = [processor.tokenizer.decode([t], skip_special_tokens=False) for t in gen_ids]

        pred = parse_pixel(out_text, prompt_kind)
        if pred is None:
            n_parse_fail += 1
            pred_patch = None
            d = None
        else:
            pred_patch = patch_idx(pred[0], pred[1])
            d = chebyshev(pred_patch, target) if pred_patch is not None else None

        rows.append(
            {
                "task_id": r["task_id"],
                "action": action,
                "domain": r["domain"],
                "mega_domain": r["mega_domain"],
                "click_xy_in_crop": [xn_c, yn_c],
                "target_patch": target,
                "raw_output": out_text,
                "pred_xy": list(pred) if pred is not None else None,
                "pred_patch": pred_patch,
                "chebyshev": d,
            }
        )

        hs_per_step = output.hidden_states
        if hs_per_step is not None:
            max_idx = len(hs_per_step) - 1
            digit_step_indices = [
                i
                for i, t in enumerate(token_strs)
                if any(c.isdigit() for c in t) and i + 1 <= max_idx
            ]
            if digit_step_indices and hs_per_step:
                first_hs = hs_per_step[1] if len(hs_per_step) > 1 else hs_per_step[0]
                n_layers = len(first_hs) - 1
                if n_layers_global < 0:
                    n_layers_global = n_layers
                per_layer_h: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
                for step_idx in digit_step_indices:
                    step_hs = hs_per_step[step_idx + 1]
                    for layer_idx in range(n_layers):
                        h_layer = step_hs[layer_idx + 1]
                        per_layer_h[layer_idx].append(h_layer[0, -1, :].float().cpu().numpy())
                avg_h = np.stack(
                    [np.stack(per_layer_h[L]).mean(axis=0) for L in range(n_layers_global)]
                ).astype(np.float32)
                h_list.append(avg_h)
                y_list.append((float(xn_c), float(yn_c)))
                task_ids_h.append(r["task_id"])
                n_steps_list.append(len(digit_step_indices))

        n_done += 1
        if n_done % 10 == 0:
            dt = time.time() - t0
            print(
                f"  ... {n_done} samples in {dt:.0f}s "
                f"({n_done / max(dt, 1):.2f}/s, parse_fail={n_parse_fail})",
                flush=True,
            )

    n_eval = sum(1 for r in rows if r["chebyshev"] is not None)
    counts = {"exact": 0, "near": 0, "miss": 0}
    for r in rows:
        d = r["chebyshev"]
        if d is None:
            continue
        if d == 0:
            counts["exact"] += 1
        elif d <= NEAR_RADIUS:
            counts["near"] += 1
        else:
            counts["miss"] += 1

    summary = {
        "tag": tag,
        "model_kind": model_kind,
        "model_id": model_id,
        "n_samples": len(rows),
        "n_no_action": n_no_action,
        "n_parse_fail": n_parse_fail,
        "n_eval": n_eval,
        **counts,
        "exact_rate": counts["exact"] / max(n_eval, 1),
        "near_or_better_rate": (counts["exact"] + counts["near"]) / max(n_eval, 1),
    }
    print(json.dumps(summary, indent=2))
    gen_out = RESULTS_DIR / "artifacts" / "grounding" / f"grounding_gen_{tag}.json"
    gen_out.write_text(json.dumps({"summary": summary, "per_sample": rows}, indent=2))
    print(f"wrote {gen_out}")

    if h_list:
        h_arr = np.stack(h_list)
        y_arr = np.array(y_list, dtype=np.float32)
        n_steps = np.array(n_steps_list, dtype=np.int32)
        hs_out = RESULTS_DIR / "artifacts" / "hidden_states" / f"hidden_states_{tag}.npz"
        np.savez_compressed(
            hs_out, H=h_arr, Y=y_arr, task_ids=np.array(task_ids_h), n_steps=n_steps
        )
        print(f"wrote {hs_out}  shape={h_arr.shape}  n_layers={n_layers_global}")


if __name__ == "__main__":
    main()
