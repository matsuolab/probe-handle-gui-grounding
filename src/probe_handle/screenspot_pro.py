"""Shared helpers for the ScreenSpot-Pro collection.

ScreenSpot-Pro samples are stored as one JSON file per (application, OS) pair.
Each item has:
    img_filename, bbox=[x1, y1, x2, y2] (pixel), instruction, instruction_cn,
    id, application, platform, img_size=[W, H], ui_type, group.

The click point is the bbox centre. The input is a square ``min(W, H)`` window
centred on the click (shifted inward at a screen edge), and the Qwen processor
is asked to resize it to a fixed ``RESIZED_SIDE x RESIZED_SIDE`` square via
``min_pixels=max_pixels``.

RESIZED_SIDE defaults to 672 (a 24x24 grid of 28-px patches), the size used on
AgentNet. The environment variable ``SSP_RESIZED_SIDE`` overrides it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any, Literal

from PIL import Image

from probe_handle.paths import DATA_DIR

DATA_DIR = DATA_DIR / "screenspot_pro"
ANN_DIR = DATA_DIR / "annotations"
IMG_DIR = DATA_DIR / "images"

GRID = 24
EFFECTIVE_PATCH = 28
DEFAULT_RESIZED_SIDE = GRID * EFFECTIVE_PATCH  # 672
RESIZED_SIDE = int(os.environ.get("SSP_RESIZED_SIDE", DEFAULT_RESIZED_SIDE))
MAX_PIXELS = RESIZED_SIDE * RESIZED_SIDE
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3

# Map ScreenSpot-Pro group → AgentNet mega-domain.
# ScreenSpot-Pro has no web/browser apps so AgentNet "Daily" is empty.
SSP_GROUP_TO_AGENTNET_MEGA: dict[str, str] = {
    "Dev": "Professional",
    "Creative": "Professional",
    "CAD": "Professional",
    "Scientific": "Professional",
    "Office": "Work",
    "OS": "System",
}

Sample = dict[str, Any]


def load_samples(group_filter: str | None = None) -> list[Sample]:
    """Load every ScreenSpot-Pro annotation, optionally filtering by group.

    Each output sample contains the original annotation fields plus
    ``click_xy_pixel`` (bbox centre) and ``mega_domain`` (AgentNet mapping).
    """
    out: list[Sample] = []
    for f in sorted(ANN_DIR.glob("*.json")):
        items: list[Sample] = json.loads(f.read_text())
        for it in items:
            if group_filter is not None and it["group"] != group_filter:
                continue
            x1, y1, x2, y2 = it["bbox"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            it["click_xy_pixel"] = [cx, cy]
            it["mega_domain"] = SSP_GROUP_TO_AGENTNET_MEGA.get(it["group"], "Unknown")
            out.append(it)
    return out


def click_aware_crop(
    img: Image.Image, click_xy_pixel: Iterable[float]
) -> tuple[Image.Image, float, float, dict[str, float]]:
    """Square ``min(W, H)`` crop centred on the click point.

    Returns the cropped image, the click in crop coords (xn_c, yn_c), and
    bookkeeping (``crop_x0``, ``crop_y0``, ``side``).
    """
    w, h = img.size
    cx, cy = click_xy_pixel
    if w == h:
        return (
            img,
            cx / max(w, 1),
            cy / max(h, 1),
            {
                "crop_x0": 0.0,
                "crop_y0": 0.0,
                "side": float(w),
                "orig_w": float(w),
                "orig_h": float(h),
            },
        )
    side = min(w, h)
    x0 = max(0.0, min(float(w - side), float(cx) - side / 2.0))
    y0 = max(0.0, min(float(h - side), float(cy) - side / 2.0))
    cropped = img.crop((int(x0), int(y0), int(x0) + side, int(y0) + side))
    xn = (cx - x0) / side
    yn = (cy - y0) / side
    return (
        cropped,
        xn,
        yn,
        {
            "crop_x0": float(x0),
            "crop_y0": float(y0),
            "side": float(side),
            "orig_w": float(w),
            "orig_h": float(h),
        },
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
    """Map (xn, yn) → 24×24 patch idx."""
    if not (0.0 <= xn < 1.0 and 0.0 <= yn < 1.0):
        return None
    px = min(int(xn * GRID), GRID - 1)
    py = min(int(yn * GRID), GRID - 1)
    return py * GRID + px


def bbox_in_crop(
    bbox_pixel: Iterable[float], crop_meta: dict[str, float]
) -> tuple[float, float, float, float]:
    """Map pixel bbox → bbox within the square crop."""
    x1, y1, x2, y2 = bbox_pixel
    s = crop_meta["side"]
    return (
        (x1 - crop_meta["crop_x0"]) / s,
        (y1 - crop_meta["crop_y0"]) / s,
        (x2 - crop_meta["crop_x0"]) / s,
        (y2 - crop_meta["crop_y0"]) / s,
    )


def hit_bbox(pred_xn: float, pred_yn: float, bbox_norm: tuple[float, float, float, float]) -> bool:
    """Standard ScreenSpot-Pro accuracy: pred point inside ground-truth bbox."""
    x1, y1, x2, y2 = bbox_norm
    return x1 <= pred_xn <= x2 and y1 <= pred_yn <= y2


def open_image(img_filename: str) -> Image.Image:
    """Open ScreenSpot-Pro image by relative filename."""
    return Image.open(IMG_DIR / img_filename).convert("RGB")


PromptKind = Literal["bbox_osatlas", "bbox_qwen", "uitars", "holo_json"]


def build_prompt(prompt_kind: PromptKind, instruction: str) -> str:
    """Return the user-text content for each supported model."""
    if prompt_kind == "bbox_osatlas":
        return (
            "In this UI screenshot, what is the position of the element "
            f'corresponding to the command "{instruction}" (with bbox)?'
        )
    if prompt_kind == "bbox_qwen":
        return (
            "In this UI screenshot, what is the position of the element "
            f'corresponding to the command "{instruction}" (with bbox)? '
            "Reply with ONLY the bbox in the format (x1,y1),(x2,y2) where "
            "each coordinate is an integer in 0-1000 normalised to the image. "
            "Example: (354,678),(374,698)"
        )
    if prompt_kind == "uitars":
        # GROUNDING_DOUBAO template of UI-TARS (codes/ui_tars/prompt.py in
        # https://github.com/bytedance/UI-TARS), Copyright (c) 2025 Bytedance Ltd.
        # and/or its affiliates, Apache-2.0; see NOTICE at the repository root.
        return (
            "You are a GUI agent. You are given a task and your action history, "
            "with screenshots. You need to perform the next action to complete the task. \n\n"
            "## Output Format\n\nAction: ...\n\n\n"
            "## Action Space\nclick(point='<point>x1 y1</point>'')\n\n"
            f"## User Instruction\n{instruction}"
        )
    if prompt_kind == "holo_json":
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
            f"     Your target is:\n{instruction}"
        )
    raise ValueError(prompt_kind)
