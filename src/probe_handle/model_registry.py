"""Model-family branches shared by the intervention scripts.

VLM_GS_MODEL_KIND selects family-specific behavior that VLM_GS_MODEL_ID alone
cannot express. The default "qwen" covers the Qwen-lineage checkpoints
(Qwen2.5-VL, OS-Atlas); "molmo2" adds allenai/Molmo2-O-7B:

  - loading needs trust_remote_code (remote modeling code, auto_map registered
    on AutoModelForImageTextToText);
  - the processor has no min/max_pixels knob and silently swallows unknown
    kwargs, so pixel-budget kwargs must not be passed;
  - digit-emission steps are filtered to tokens with >= 2 digits;
  - decoder layers live at model.model.transformer.blocks (32 layers, d=4096),
    and a layer's forward returns a (hidden_states, ...) tuple like Qwen.

The scripts import the helpers below and call them at fixed points.
"""

from __future__ import annotations

import os
import re

import torch

MODEL_KIND = os.environ.get("VLM_GS_MODEL_KIND", "qwen")

# Molmo2 pointing output (the MOLMO2_* patterns follow the usage example in the
# Molmo2 model card).
MOLMO2_COORDS_RE = re.compile(r"<(?:points?|tracks?)[^>]*?coords=\"([0-9\t:;, .]+)\"")
MOLMO2_FRAME_RE = re.compile(r"(?:^|\t|:|,|;)([0-9.]+) ([0-9. ]+)")
MOLMO2_TRIPLE_RE = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")
MOLMO_LEGACY_RE = re.compile(r"<point[^>]*?\bx=\"([0-9.]+)\"[^>]*?\by=\"([0-9.]+)\"")

# Decoder-layer ModuleList paths tried in order by get_decoder_layers().
DECODER_PATHS_EXTRA = ["model.transformer.blocks", "language_model.blocks"]


def extra_model_kwargs() -> dict[str, bool]:
    """Extra from_pretrained kwargs for the current model kind."""
    if MODEL_KIND == "molmo2":
        return {"trust_remote_code": True}
    return {}


def processor_pixel_kwargs(min_pixels: int, max_pixels: int) -> dict[str, object]:
    """AutoProcessor kwargs: Qwen pixel budget, or molmo2 remote-code load.

    Molmo2's processor has no pixel knobs and silently drops unknown kwargs
    (no TypeError to catch), so the pixel budget must be omitted explicitly.
    """
    if MODEL_KIND == "molmo2":
        return {"trust_remote_code": True}
    return {"min_pixels": min_pixels, "max_pixels": max_pixels}


def prompt_xmlpoint(action: str) -> str:
    """Molmo2 native pointing prompt."""
    return f'Point to the UI element you would interact with to complete: "{action}"'


def parse_xmlpoint(text: str) -> tuple[float, float] | None:
    """Parse a point from the output text."""
    m = MOLMO2_COORDS_RE.search(text)
    if m:
        for grp in MOLMO2_FRAME_RE.finditer(m.group(1)):
            t = MOLMO2_TRIPLE_RE.search(grp.group(2))
            if t:
                return int(t.group(2)) / 1000.0, int(t.group(3)) / 1000.0
    lm = MOLMO_LEGACY_RE.search(text)
    if lm:
        return float(lm.group(1)) / 100.0, float(lm.group(2)) / 100.0
    return None


def coord_str_xmlpoint(x1000: int, y1000: int) -> str:
    """Teacher-forcing answer string in the Molmo2 format."""
    return f'<points coords="1 1 {x1000:03d} {y1000:03d}">target</points>'


def filter_digit_steps(token_strs: list[str], digit_steps: list[int]) -> list[int]:
    """Drop the digit steps whose token has < 2 digit characters.

    Falls back to the unfiltered steps if the filter would empty the list.
    Qwen kinds pass through untouched.
    """
    if MODEL_KIND != "molmo2":
        return digit_steps
    kept = [i for i in digit_steps if sum(c.isdigit() for c in token_strs[i]) >= 2]
    return kept or digit_steps


def extend_tf_key(key: str, val: torch.Tensor, extra_len: int) -> torch.Tensor:
    """Pad per-token processor outputs when teacher forcing appends text tokens.

    Molmo2's processor emits token_type_ids (1 = image token, 0 = text) whose
    length must match input_ids — its mask function indexes it per position, so
    an unextended copy causes a device-side index-out-of-bounds once the TF
    answer is appended. The appended coordinate string is always text (type 0).
    Every other key passes through untouched.
    """
    if key == "token_type_ids" and extra_len > 0 and hasattr(val, "shape"):
        pad = torch.zeros((val.shape[0], extra_len), dtype=val.dtype, device=val.device)
        return torch.cat([val, pad], dim=1)
    return val


def max_new_tokens(default: int) -> int:
    """Generation cap: molmo2 needs headroom for the XML wrapper + label."""
    if MODEL_KIND == "molmo2":
        return max(default, 128)
    return default
