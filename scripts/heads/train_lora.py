"""LoRA fine-tuning of Qwen2.5-VL-7B-Instruct on the fine-tuning data.

Trains a LoRA adapter (rank 16, alpha 32, dropout 0.05, on the attention and MLP
projections) on ``<DATA_DIR>/sft/sft_data_<recipe>.jsonl`` written by
scripts/heads/build_lora_sft_data.py, applying the square target-containing crop to
each screenshot and supervising a bounding-box response. The adapter is saved to
``<ADAPTERS_DIR>/<tag>/`` and can be passed to scripts/heads/head_attention_scores.py.

A custom training loop is used because the Qwen2.5-VL multimodal collator needs
explicit image handling.

Usage:
    uv run python scripts/heads/train_lora.py <recipe> <out_tag> [device=cuda:0] [epochs=3]
        recipe: balanced (the file sft_data_balanced.jsonl)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

from probe_handle.paths import ADAPTERS_DIR, DATA_DIR

SFT_DIR = DATA_DIR / "sft"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
ADAPTERS_DIR.mkdir(exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS

# LoRA hyperparams
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Training hyperparams
PER_DEVICE_BSZ = 1
GRAD_ACCUM = 8
LR = 1e-4
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01


class SFTDataset(Dataset):
    """Reads sft_data_<recipe>.jsonl + crops images."""

    def __init__(self, jsonl_path: Path):
        """Load all samples."""
        self.samples = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
        print(f"loaded {len(self.samples)} samples from {jsonl_path}")

    def __len__(self) -> int:
        """Number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Load image and crop it around the saved click position."""
        s = self.samples[idx]
        img_path = AGENTNET_IMG_DIR / s["image"]
        img = Image.open(img_path).convert("RGB")
        xn, yn = s["click_xy_full"]
        w, h = img.size
        if w != h:
            side = min(w, h)
            tx, ty = xn * w, yn * h
            x0 = max(0.0, min(float(w - side), tx - side / 2.0))
            y0 = max(0.0, min(float(h - side), ty - side / 2.0))
            img = img.crop((int(x0), int(y0), int(x0) + side, int(y0) + side))
        return {
            "image": img,
            "prompt": s["prompt"],
            "response": s["response"],
        }


def build_collate(processor: AutoProcessor):
    """Build a collate_fn that turns samples into model inputs + masked labels."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate one batch."""
        # Build chat messages for each example
        all_input_ids = []
        all_attention_mask = []
        all_labels = []
        all_pixel_values = []
        all_image_grid_thw = []
        for ex in batch:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": ex["image"]},
                        {"type": "text", "text": ex["prompt"]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": ex["response"]}],
                },
            ]
            # Apply chat template with target included
            full_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            # Separate prompt part to mask its loss
            prompt_messages = messages[:1]
            prompt_text = processor.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            full_inputs = processor(
                text=[full_text],
                images=[ex["image"]],
                return_tensors="pt",
                padding=True,
            )
            prompt_inputs = processor(
                text=[prompt_text],
                images=[ex["image"]],
                return_tensors="pt",
                padding=True,
            )
            full_ids = full_inputs["input_ids"][0]
            prompt_len = prompt_inputs["input_ids"].shape[1]
            labels = full_ids.clone()
            labels[:prompt_len] = -100
            all_input_ids.append(full_ids)
            all_attention_mask.append(full_inputs["attention_mask"][0])
            all_labels.append(labels)
            all_pixel_values.append(full_inputs["pixel_values"])
            all_image_grid_thw.append(full_inputs["image_grid_thw"])
        # Pad batch
        max_len = max(t.shape[0] for t in all_input_ids)
        pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

        def pad(t: torch.Tensor, value: int) -> torch.Tensor:
            pad_len = max_len - t.shape[0]
            if pad_len == 0:
                return t
            return torch.cat([t, torch.full((pad_len,), value, dtype=t.dtype)])

        return {
            "input_ids": torch.stack([pad(t, pad_id) for t in all_input_ids]),
            "attention_mask": torch.stack([pad(t, 0) for t in all_attention_mask]),
            "labels": torch.stack([pad(t, -100) for t in all_labels]),
            "pixel_values": torch.cat(all_pixel_values, dim=0),
            "image_grid_thw": torch.cat(all_image_grid_thw, dim=0),
        }

    return collate


def main() -> None:
    """Train one LoRA recipe on Qwen2.5-VL-7B-Instruct."""
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    recipe = sys.argv[1]
    tag = sys.argv[2]
    device = sys.argv[3] if len(sys.argv) >= 4 else "cuda:0"
    epochs = int(sys.argv[4]) if len(sys.argv) >= 5 else 3

    jsonl = SFT_DIR / f"sft_data_{recipe}.jsonl"
    if not jsonl.exists():
        raise SystemExit(f"missing {jsonl}")

    print(f"=== LoRA SFT recipe={recipe} tag={tag} device={device} ===", flush=True)
    print(f"Loading {MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    ds = SFTDataset(jsonl)
    collate = build_collate(processor)
    loader = DataLoader(
        ds,
        batch_size=PER_DEVICE_BSZ,
        shuffle=True,
        collate_fn=collate,
        num_workers=2,
    )

    total_steps = math.ceil(len(loader) / GRAD_ACCUM) * epochs
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    sched = get_cosine_schedule_with_warmup(optim, warmup_steps, total_steps)
    print(
        f"len(ds)={len(ds)}, effective bsz={PER_DEVICE_BSZ * GRAD_ACCUM}, "
        f"total_steps={total_steps}, warmup={warmup_steps}",
        flush=True,
    )

    model.train()
    step = 0
    accum = 0
    t0 = time.time()
    running_loss = 0.0
    for epoch in range(epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / GRAD_ACCUM
            loss.backward()
            running_loss += float(loss.detach().item()) * GRAD_ACCUM
            accum += 1
            if accum == GRAD_ACCUM:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    1.0,
                )
                optim.step()
                sched.step()
                optim.zero_grad(set_to_none=True)
                accum = 0
                step += 1
                if step % 5 == 0:
                    dt = time.time() - t0
                    avg = running_loss / (step * GRAD_ACCUM)
                    print(
                        f"  epoch {epoch} step {step}/{total_steps} "
                        f"loss={avg:.4f} lr={sched.get_last_lr()[0]:.6f} "
                        f"({dt:.0f}s)",
                        flush=True,
                    )

    # Save adapter
    out_dir = ADAPTERS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    print(f"saved adapter to {out_dir}")


if __name__ == "__main__":
    main()
