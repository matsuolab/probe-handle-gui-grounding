"""ScreenSpot-Pro: inference and hidden-state collection with native prompts.

Runs each model with its own prompt template on ScreenSpot-Pro.
The digit-averaged hidden states of every layer are stored for
the per-layer probe (scripts/probing/probe_per_layer.py) and the paired
generation-versus-probe gap (scripts/probing/gap_ci_screenspot_pro.py).

Supported ``model_kind``:
    osatlas        OS-Copilot/OS-Atlas-Base-7B        (bounding-box prompt)
    qwen25vl       Qwen/Qwen2.5-VL-7B-Instruct        (bounding-box prompt with an example line)
    uitars         ByteDance-Seed/UI-TARS-1.5-7B
    holo15         Hcompany/Holo1.5-7B

Outputs:
    <RESULTS_DIR>/artifacts/grounding/grounding_ssp_<tag>.json
    <RESULTS_DIR>/artifacts/hidden_states/hidden_states_ssp_<tag>.npz

Usage:
    uv run python scripts/collection/collect_screenspot_pro.py <model_kind> <tag> [n=0(all)] [device=cuda:0] [group=All]
"""

from __future__ import annotations

import json
import re
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoProcessor

from probe_handle.paths import RESULTS_DIR
from probe_handle.screenspot_pro import (
    MAX_PIXELS,
    MIN_PIXELS,
    NEAR_RADIUS,
    RESIZED_SIDE,
    bbox_in_crop,
    build_prompt,
    chebyshev,
    click_aware_crop,
    hit_bbox,
    load_samples,
    open_image,
    patch_idx,
)

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "osatlas": {
        "hf_id": "OS-Copilot/OS-Atlas-Base-7B",
        "prompt_kind": "bbox_osatlas",
        "family": "qwen2vl",
        "output_format": "bbox_0_1000",
    },
    "qwen25vl": {
        "hf_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "prompt_kind": "bbox_qwen",
        "family": "qwen25vl",
        "output_format": "bbox_0_1000",
    },
    "uitars": {
        "hf_id": "ByteDance-Seed/UI-TARS-1.5-7B",
        "prompt_kind": "uitars",
        "family": "qwen25vl",
        "output_format": "uitars",
    },
    "holo15": {
        "hf_id": "Hcompany/Holo1.5-7B",
        "prompt_kind": "holo_json",
        "family": "qwen25vl",
        "output_format": "holo_json",
    },
}


BBOX_PAIR_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")
POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BOX_START_RE = re.compile(r"<\|box_start\|>\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*<\|box_end\|>")
UITARS_CLICK_RE = re.compile(
    r"click\((?:point|start_box)[^<]*<\|box_start\|>\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)"
    r"\s*<\|box_end\|>"
)
HOLO_JSON_RE = re.compile(r'\{[^{}]*?"x"\s*:\s*(\d+)[^{}]*?"y"\s*:\s*(\d+)[^{}]*?\}')


def parse_output(text: str, output_format: str) -> tuple[float, float] | None:
    """Parse the click from the output text."""
    if output_format == "bbox_0_1000":
        bs = BOX_START_RE.search(text)
        if bs is not None:
            return int(bs.group(1)) / 1000.0, int(bs.group(2)) / 1000.0
        bp = BBOX_PAIR_RE.search(text)
        if bp is not None:
            x1, y1, x2, y2 = (int(bp.group(i)) for i in range(1, 5))
            return (x1 + x2) / 2000.0, (y1 + y2) / 2000.0
        pt = POINT_RE.search(text)
        if pt is not None:
            return int(pt.group(1)) / 1000.0, int(pt.group(2)) / 1000.0
        return None
    if output_format == "uitars":
        m = UITARS_CLICK_RE.search(text)
        if m is None:
            return None
        return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0
    if output_format == "holo_json":
        m = HOLO_JSON_RE.search(text)
        if m is None:
            return None
        return int(m.group(1)) / float(RESIZED_SIDE), int(m.group(2)) / float(RESIZED_SIDE)
    return None


def load_model_and_processor(model_id: str, family: str, device: str):
    """Return (processor, model) for the given Qwen-VL family."""
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    if family == "qwen2vl":
        from transformers import Qwen2VLForConditionalGeneration

        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="eager",
        )
    elif family == "qwen25vl":
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="eager",
        )
    else:
        raise ValueError(family)
    model.eval()
    return processor, model


def main() -> None:
    """Run ScreenSpot-Pro inference + hidden state collection."""
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    model_kind = sys.argv[1]
    tag = sys.argv[2]
    n_samples = int(sys.argv[3]) if len(sys.argv) >= 4 else 0
    device = sys.argv[4] if len(sys.argv) >= 5 else "cuda:0"
    group_filter = sys.argv[5] if len(sys.argv) >= 6 else "All"

    if model_kind not in MODEL_CONFIGS:
        raise SystemExit(f"unknown model_kind {model_kind}")
    cfg = MODEL_CONFIGS[model_kind]
    print(
        f"model_kind={model_kind}  hf_id={cfg['hf_id']}  "
        f"prompt={cfg['prompt_kind']}  output={cfg['output_format']}  "
        f"RESIZED_SIDE={RESIZED_SIDE}",
        flush=True,
    )

    samples = load_samples(group_filter=None if group_filter == "All" else group_filter)
    if n_samples > 0:
        samples = samples[:n_samples]
    print(f"loaded {len(samples)} ScreenSpot-Pro samples (group={group_filter})", flush=True)

    print(f"loading {cfg['hf_id']} on {device} ...", flush=True)
    processor, model = load_model_and_processor(cfg["hf_id"], cfg["family"], device)

    rows: list[dict[str, Any]] = []
    h_list: list[np.ndarray] = []
    y_list: list[tuple[float, float]] = []
    ids_h: list[str] = []
    n_steps_list: list[int] = []
    n_layers_global = -1
    n_parse_fail = 0
    t0 = time.time()

    for idx, r in enumerate(samples):
        try:
            img = open_image(r["img_filename"])
        except FileNotFoundError:
            continue
        cropped, xn_c, yn_c, crop_meta = click_aware_crop(img, r["click_xy_pixel"])
        target = patch_idx(xn_c, yn_c)
        if target is None:
            continue
        bbox_norm = bbox_in_crop(r["bbox"], crop_meta)

        text_prompt = build_prompt(cfg["prompt_kind"], r["instruction"])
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

        # Allow normal eos and cap shorter.
        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=64,
            do_sample=False,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )

        with torch.inference_mode():
            output = model.generate(**inputs, **gen_kwargs)  # type: ignore[misc]

        gen_ids = output.sequences[0, inputs["input_ids"].shape[1] :]
        out_text = processor.batch_decode([gen_ids], skip_special_tokens=False)[0]
        token_strs = [processor.tokenizer.decode([t], skip_special_tokens=False) for t in gen_ids]

        pred = parse_output(out_text, cfg["output_format"])
        if pred is None:
            n_parse_fail += 1
            pred_patch = None
            d = None
            hit = False
        else:
            pred_patch = patch_idx(pred[0], pred[1])
            d = chebyshev(pred_patch, target) if pred_patch is not None else None
            hit = hit_bbox(pred[0], pred[1], bbox_norm)

        rows.append(
            {
                "id": r["id"],
                "application": r["application"],
                "platform": r["platform"],
                "group": r["group"],
                "mega_domain": r["mega_domain"],
                "ui_type": r["ui_type"],
                "instruction": r["instruction"],
                "click_xy_in_crop": [xn_c, yn_c],
                "bbox_in_crop": list(bbox_norm),
                "target_patch": target,
                "raw_output": out_text,
                "pred_xy": list(pred) if pred is not None else None,
                "pred_patch": pred_patch,
                "chebyshev": d,
                "hit_bbox": bool(hit),
            }
        )

        # Hidden states at digit-emission steps.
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
                ids_h.append(r["id"])
                n_steps_list.append(len(digit_step_indices))

        if (idx + 1) % 25 == 0:
            dt = time.time() - t0
            print(
                f"  ... {idx + 1}/{len(samples)} in {dt:.0f}s "
                f"({(idx + 1) / max(dt, 1):.2f}/s, parse_fail={n_parse_fail})",
                flush=True,
            )

    n_eval = sum(1 for r in rows if r["chebyshev"] is not None)
    counts = {"exact": 0, "near": 0, "miss": 0}
    bbox_hit = 0
    for r in rows:
        d = r["chebyshev"]
        if r["hit_bbox"]:
            bbox_hit += 1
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
        "model_id": cfg["hf_id"],
        "resized_side": RESIZED_SIDE,
        "n_samples": len(rows),
        "n_parse_fail": n_parse_fail,
        "n_eval": n_eval,
        **counts,
        "exact_rate": counts["exact"] / max(n_eval, 1),
        "near_or_better_rate": (counts["exact"] + counts["near"]) / max(n_eval, 1),
        "ssp_bbox_acc": bbox_hit / max(len(rows), 1),
    }
    print(json.dumps(summary, indent=2))

    gen_out = RESULTS_DIR / "artifacts" / "grounding" / f"grounding_ssp_{tag}.json"
    gen_out.parent.mkdir(parents=True, exist_ok=True)
    gen_out.write_text(json.dumps({"summary": summary, "per_sample": rows}, indent=2))
    print(f"wrote {gen_out}", flush=True)

    if h_list:
        h_arr = np.stack(h_list)
        y_arr = np.array(y_list, dtype=np.float32)
        n_steps = np.array(n_steps_list, dtype=np.int32)
        hs_out = RESULTS_DIR / "artifacts" / "hidden_states" / f"hidden_states_ssp_{tag}.npz"
        hs_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(hs_out, H=h_arr, Y=y_arr, task_ids=np.array(ids_h), n_steps=n_steps)
        print(f"wrote {hs_out}  shape={h_arr.shape}  n_layers={n_layers_global}", flush=True)


if __name__ == "__main__":
    main()
