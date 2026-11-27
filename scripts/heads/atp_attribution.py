"""Gradient-times-activation (AtP-style) head attribution, multi-model, two losses.

Same score as scripts/heads/atp_digit_logit_7b.py (signed gradient times the
per-head pre-o_proj input slice at the position predicting a selected token of the
teacher-forced input), for any Qwen-lineage checkpoint and with a choice of loss:

  --model-id    : Hugging Face repository id; loaded via AutoModelForImageTextToText.
  --loss        : {digit, probe}.
                  digit = cross-entropy of the selected token.
                  probe = squared error between a probe readout at --probe-layer,
                          taken at the position predicting the selected token, and
                          the target (x, y); ranks probe-writing heads.
  --probe-layer : layer at which the probe loss is evaluated (the probe is refit
                  with ridge alpha=1 at this layer on the collection npz of
                  scripts/collection/collect_states_and_probe.py). Ignored for the
                  digit loss.
  --n-samples   : sample budget.
  --tag         : output file-name tag (the tag of the collection run).
  --coord-mode  : point | bbox.

Outputs:
  <RESULTS_DIR>/artifacts/atp_attribution/atp_{tag}_{loss}[_L{probe_layer}]_n{n_obs}.json
  with per-(L, h) absolute / signed scores and a top-20 listing.

Scored positions (both losses). The model is teacher-forced on the prompt followed
by the ground-truth coordinate string, and the selected tokens are all
digit-bearing tokens of the text after the image: the digits of the coordinate
string and those of the prompt text. The reason is the start of the scanned span:
it is the token length of the prompt before the image placeholder is expanded,
which lies inside the image tokens of the expanded input, so the span covers the
whole text prompt and the coordinate string. The point prompt of the Qwen2.5-VL
checkpoints states a coordinate range and an example coordinate; the bounding-box
prompt of OS-Atlas states no coordinate; digits in an instruction count in both.

  - NUM_LAYERS, NUM_HEADS, HEAD_DIM are derived from model.config.
  - bf16 forward with eager attention.
  - The probe-loss variant captures the hidden state at --probe-layer via a forward
    hook and applies sum((W h + b - y)^2), so gradients propagate through every
    upstream layer.

Usage:
    uv run python scripts/heads/atp_attribution.py --model-id Qwen/Qwen2.5-VL-7B-Instruct \
        --tag qwen25vl_base --coord-mode point --loss probe --probe-layer 18 --n-samples 200
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge
from transformers import AutoModelForImageTextToText, AutoProcessor

from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
COLLECT_DIR = RESULTS_DIR / "artifacts" / "probe"
OUT_DIR = RESULTS_DIR / "artifacts" / "atp_attribution"

DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
PROBE_ALPHA = 1.0

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")


def load_action_lookup() -> dict[str, str]:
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


def build_prompt(action: str, coord_mode: str) -> str:
    if coord_mode == "bbox":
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


def build_gt_output(xn_c: float, yn_c: float, coord_mode: str) -> str:
    """Canonical GT string."""
    if coord_mode == "bbox":
        # bbox centred on click
        d = round(1000 / GRID / 2)
        cx = round(xn_c * 1000)
        cy = round(yn_c * 1000)
        x1, y1 = max(0, cx - d), max(0, cy - d)
        x2, y2 = min(1000, cx + d), min(1000, cy + d)
        return f"({x1},{y1}),({x2},{y2})"
    x_int = max(0, min(999, round(xn_c * 1000)))
    y_int = max(0, min(999, round(yn_c * 1000)))
    return f"({x_int}, {y_int})"


def find_collection_npz(tag: str) -> Path:
    cands = sorted(COLLECT_DIR.glob(f"failure_conditional_probe_{tag}_centered_n*.npz"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    if not cands:
        raise SystemExit(
            f"no collection npz under {COLLECT_DIR} for tag={tag} — run collect_states_and_probe.py first"
        )
    return cands[-1]


def fit_probe_at_layer(tag: str, layer: int) -> tuple[np.ndarray, np.ndarray]:
    """Ridge probe (W, b) fit on the collection hidden states at one layer."""
    npz_path = find_collection_npz(tag)
    print(f"fitting probe from {npz_path} at L={layer}", flush=True)
    d = np.load(npz_path, allow_pickle=True)
    H = d["H"][:, layer, :].astype(np.float64)
    rows = [dict(r) for r in d["rows"]]
    Y = np.array([list(r["xy_true"]) for r in rows], dtype=np.float64)
    m = Ridge(alpha=PROBE_ALPHA).fit(H, Y)
    return m.coef_.astype(np.float64), m.intercept_.astype(np.float64)


def get_decoder_layers(model: Any) -> Any:
    """Locate the LLM decoder-layer ModuleList of Qwen2/2.5-VL."""
    for path in (
        "model.language_model.layers",
        "model.model.language_model.layers",
        "language_model.model.layers",
        "model.model.layers",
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
    raise RuntimeError("could not locate decoder layers on the model")


def digit_token_ids(processor: Any) -> list[int]:
    """Resolve token ids for digits 0-9 in the model's tokenizer."""
    ids: list[int] = []
    for d in "0123456789":
        toks = processor.tokenizer.encode(d, add_special_tokens=False)
        if len(toks) != 1:
            raise RuntimeError(f"digit '{d}' tokenizes to {len(toks)} tokens: {toks}")
        ids.append(toks[0])
    return ids


def run(
    model_id: str,
    tag: str,
    coord_mode: str,
    loss_kind: str,
    probe_layer: int,
    n_samples: int,
    device: str,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {model_id} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    model.eval()

    layers = get_decoder_layers(model)
    num_layers = len(layers)
    cfg = model.config
    # Many Qwen-VL configs expose num_attention_heads / hidden_size at the
    # text-config sub-namespace.
    text_cfg = getattr(cfg, "text_config", cfg)
    num_heads = getattr(text_cfg, "num_attention_heads", None) or cfg.num_attention_heads
    hidden_dim = getattr(text_cfg, "hidden_size", None) or cfg.hidden_size
    head_dim = hidden_dim // num_heads
    print(
        f"model: L={num_layers}, H={num_heads}, head_dim={head_dim}, d={hidden_dim}",
        flush=True,
    )

    digit_ids = digit_token_ids(processor)
    print(f"digit token ids: {digit_ids}", flush=True)

    # Probe fit (only for probe-loss variant)
    w_probe: torch.Tensor | None = None
    b_probe: torch.Tensor | None = None
    if loss_kind == "probe":
        W, b = fit_probe_at_layer(tag, probe_layer)
        w_probe = torch.tensor(W, dtype=torch.float32, device=device)
        b_probe = torch.tensor(b, dtype=torch.float32, device=device)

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

    abs_score = np.zeros((num_layers, num_heads), dtype=np.float64)
    signed_score = np.zeros((num_layers, num_heads), dtype=np.float64)
    n_obs = 0

    # Per-layer o_proj input capture (with retain_grad)
    saved_oproj: dict[int, torch.Tensor] = {}

    def make_pre_hook(L: int):
        def fn(module: torch.nn.Module, args: tuple) -> None:
            x = args[0]
            x.retain_grad()
            saved_oproj[L] = x
            return None

        return fn

    handles = []
    for L in range(num_layers):
        h = layers[L].self_attn.o_proj.register_forward_pre_hook(make_pre_hook(L))
        handles.append(h)

    # For probe loss, capture the residual at probe_layer (output of layer)
    saved_probe_h: dict[str, torch.Tensor] = {}

    def probe_hook(module: torch.nn.Module, args: tuple, output: Any) -> None:
        h = output[0] if isinstance(output, tuple) else output
        h.retain_grad()
        saved_probe_h["h"] = h

    if loss_kind == "probe":
        h_probe_handle = layers[probe_layer].register_forward_hook(probe_hook)
        handles.append(h_probe_handle)

    t0 = time.time()
    for s_idx, r in enumerate(eval_samples):
        action = actions[r["task_id"]]
        img = Image.open(AGENTNET_IMG_DIR / r["image"]).convert("RGB")
        xn, yn = r["click_xy_norm"]
        cropped, xn_c, yn_c = click_aware_crop(img, xn, yn)
        gt_text = build_gt_output(xn_c, yn_c, coord_mode)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": cropped},
                    {"type": "text", "text": build_prompt(action, coord_mode)},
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
        gt_token_ids = input_ids[len(prompt_ids) :].tolist()
        gt_token_strs = [
            processor.tokenizer.decode([t], skip_special_tokens=False) for t in gt_token_ids
        ]
        digit_emit_positions = [
            i for i, t in enumerate(gt_token_strs) if any(c.isdigit() for c in t)
        ]
        if not digit_emit_positions:
            continue

        if loss_kind == "probe":
            xy_gt = torch.tensor([xn_c, yn_c], dtype=torch.float32, device=device)

        for emit_idx in digit_emit_positions:
            saved_oproj.clear()
            saved_probe_h.clear()
            for p in model.parameters():
                if p.grad is not None:
                    p.grad = None
            absolute_pos = len(prompt_ids) + emit_idx
            with torch.enable_grad():
                out = model(**inputs, use_cache=False)
                logit_pos = absolute_pos - 1
                if loss_kind == "digit":
                    logits = out.logits[0, logit_pos, :]
                    target = input_ids[absolute_pos]
                    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                    loss = -log_probs[target]
                else:  # probe
                    h_at_probe = saved_probe_h["h"][0, logit_pos, :].float()
                    p_pred = w_probe @ h_at_probe + b_probe  # (2,)
                    loss = ((p_pred - xy_gt) ** 2).sum()
                loss.backward()

            for L in range(num_layers):
                x = saved_oproj.get(L)
                if x is None:
                    continue
                g = x.grad
                if g is None:
                    continue
                x_last = x[0, logit_pos, :].detach().to(torch.float64)
                g_last = g[0, logit_pos, :].detach().to(torch.float64)
                prod = (x_last * g_last).view(num_heads, head_dim)
                per_head = prod.sum(dim=1).cpu().numpy()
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
    for L in range(num_layers):
        for h in range(num_heads):
            rows.append(
                {
                    "layer": L,
                    "head": h,
                    "atp_abs": float(mean_abs[L, h]),
                    "atp_signed": float(mean_signed[L, h]),
                }
            )
    rows_by_abs = sorted(rows, key=lambda d: -d["atp_abs"])

    layer_part = f"_L{probe_layer}" if loss_kind == "probe" else ""
    out_path = OUT_DIR / f"atp_{tag}_{loss_kind}{layer_part}_n{n_obs}.json"
    out_path.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "tag": tag,
                "loss": loss_kind,
                "probe_layer": probe_layer if loss_kind == "probe" else None,
                "coord_mode": coord_mode,
                "n_obs": int(n_obs),
                "n_samples_used": len(eval_samples),
                "num_layers": int(num_layers),
                "num_heads": int(num_heads),
                "head_dim": int(head_dim),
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-id", default=os.environ.get("VLM_GS_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
    )
    ap.add_argument("--tag", default=os.environ.get("VLM_GS_TAG", "qwen25vl_base"))
    ap.add_argument(
        "--coord-mode",
        default=os.environ.get("VLM_GS_COORD_MODE", "point"),
        choices=["point", "bbox"],
    )
    ap.add_argument("--loss", default="probe", choices=["digit", "probe"])
    ap.add_argument(
        "--probe-layer",
        type=int,
        default=14,
        help="layer at which probe loss is evaluated (ignored for digit loss)",
    )
    ap.add_argument("--n-samples", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    run(
        model_id=args.model_id,
        tag=args.tag,
        coord_mode=args.coord_mode,
        loss_kind=args.loss,
        probe_layer=args.probe_layer,
        n_samples=args.n_samples,
        device=args.device,
    )


if __name__ == "__main__":
    main()
