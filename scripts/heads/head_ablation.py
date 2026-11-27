"""Cumulative head ablation: probe error and click hit rate, multi-model.

An ablation zeroes a head's contribution to the residual stream with an o_proj
forward-pre-hook that sets the head's input slice to zero at all token positions.
For every head set of the ablation specification, the script regenerates the click
and measures the probe error at --probe-layer and the click hit rate.

  --model-id      : Hugging Face repository id; loaded via AutoModelForImageTextToText.
  --tag           : output file-name tag (the tag of the collection run).
  --coord-mode    : point | bbox.
  --ablation-json : JSON dict {condition name: [[L, H], ...], ...} written by
                    scripts/heads/select_top_heads.py. Conditions run in the listed
                    order; a "baseline" entry with [] is prepended.
  --probe-layer   : layer at which the probe error is measured.
  --digit-layer   : layer at which the logit-lens digit mass is measured (default: last layer).
  --n-samples     : sample budget.

Outputs:
  <RESULTS_DIR>/artifacts/head_attribution/head_ablation_{tag}_L{probe_layer}_n{N}.json

Usage:
    uv run python scripts/heads/head_ablation.py --model-id Qwen/Qwen2.5-VL-7B-Instruct \
        --tag qwen25vl_base --coord-mode point --probe-layer 18 --n-samples 1000 \
        --ablation-json results/artifacts/atp_attribution/ablation_spec_qwen25vl_base_L18.json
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
OUT_DIR = RESULTS_DIR / "artifacts" / "head_attribution"

DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
RMSNORM_EPS = 1e-6
MAX_NEW_TOKENS = 64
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


def parse_xy(text: str, coord_mode: str) -> tuple[float, float] | None:
    if coord_mode == "bbox":
        m = BBOX_RE.search(text)
        if not m:
            return None
        x1, y1, x2, y2 = (int(v) for v in m.groups())
        return (x1 + x2) / 2000.0, (y1 + y2) / 2000.0
    m = POINT_RE.search(text)
    if not m:
        return None
    return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0


def find_collection_npz(tag: str) -> Path:
    cands = sorted(COLLECT_DIR.glob(f"failure_conditional_probe_{tag}_centered_n*.npz"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    if not cands:
        raise SystemExit(
            f"no collection npz under {COLLECT_DIR} for tag={tag} — run collect_states_and_probe.py first"
        )
    return cands[-1]


def fit_probe(tag: str, layer: int) -> tuple[np.ndarray, np.ndarray]:
    npz_path = find_collection_npz(tag)
    print(f"fitting probe from {npz_path} at L={layer}", flush=True)
    d = np.load(npz_path, allow_pickle=True)
    H = d["H"][:, layer, :].astype(np.float64)
    rows = [dict(r) for r in d["rows"]]
    Y = np.array([list(r["xy_true"]) for r in rows], dtype=np.float64)
    m = Ridge(alpha=PROBE_ALPHA).fit(H, Y)
    return m.coef_.astype(np.float64), m.intercept_.astype(np.float64)


def get_decoder_layers(model: Any) -> Any:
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


def get_lm_head_and_gain(model: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Pull lm_head weight and final RMSNorm gain from the loaded model."""
    lm_head = None
    for name in ("lm_head", "language_model.lm_head", "model.language_model.lm_head"):
        obj = model
        ok = True
        for part in name.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok:
            lm_head = obj
            break
    if lm_head is None:
        raise RuntimeError("could not find lm_head on the model")

    gain = None
    for name in (
        "model.norm",
        "model.language_model.norm",
        "model.model.norm",
        "model.model.language_model.norm",
    ):
        obj = model
        ok = True
        for part in name.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "weight"):
            gain = obj
            break
    if gain is None:
        raise RuntimeError("could not find final RMSNorm on the model")

    return (
        lm_head.weight.detach().to(torch.float32).cpu(),
        gain.weight.detach().to(torch.float32).cpu(),
    )


def digit_token_ids(processor: Any) -> list[int]:
    ids: list[int] = []
    for d in "0123456789":
        toks = processor.tokenizer.encode(d, add_special_tokens=False)
        if len(toks) != 1:
            raise RuntimeError(f"digit '{d}' tokenizes to {len(toks)} tokens: {toks}")
        ids.append(toks[0])
    return ids


def logit_lens_digit_mass(
    h: np.ndarray, lm_head: np.ndarray, gain: np.ndarray, digit_ids: list[int]
) -> float:
    rms = float(np.sqrt((h**2).mean() + RMSNORM_EPS))
    h_eff = (h / rms) * gain
    logits = lm_head @ h_eff
    z = logits - logits.max()
    p = np.exp(z)
    p /= p.sum()
    return float(p[digit_ids].sum())


def run(
    model_id: str,
    tag: str,
    coord_mode: str,
    ablation_json: Path,
    probe_layer: int,
    digit_layer: int | None,
    n_samples: int,
    device: str,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading {model_id} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=DTYPE, device_map=device, attn_implementation="sdpa"
    )
    model.eval()

    layers = get_decoder_layers(model)
    num_layers = len(layers)
    cfg = model.config
    text_cfg = getattr(cfg, "text_config", cfg)
    num_heads = getattr(text_cfg, "num_attention_heads", None) or cfg.num_attention_heads
    hidden_dim = getattr(text_cfg, "hidden_size", None) or cfg.hidden_size
    head_dim = hidden_dim // num_heads
    last_layer = num_layers - 1
    if digit_layer is None:
        digit_layer = last_layer
    print(
        f"model: L={num_layers}, H={num_heads}, head_dim={head_dim}, d={hidden_dim} | "
        f"probe_L={probe_layer}, digit_L={digit_layer}",
        flush=True,
    )

    print("fitting probe + extracting lm_head/gain ...", flush=True)
    W_probe, b_probe = fit_probe(tag, probe_layer)
    lm_head_t, gain_t = get_lm_head_and_gain(model)
    lm_head = lm_head_t.numpy().astype(np.float64)
    gain = gain_t.numpy().astype(np.float64)
    digit_ids = digit_token_ids(processor)
    print(f"digit token ids: {digit_ids}", flush=True)

    # Load ablation sets
    ab_spec = json.loads(ablation_json.read_text())
    if "baseline" not in ab_spec:
        ab_spec = {"baseline": [], **ab_spec}
    print(f"ablation conditions: {list(ab_spec.keys())}", flush=True)

    # Data
    actions = load_action_lookup()
    samples_all = [json.loads(line) for line in AGENTNET_SAMPLES.read_text().splitlines()]
    eval_samples: list[dict[str, Any]] = []
    for r in samples_all:
        if not actions.get(r["task_id"]):
            continue
        if not (AGENTNET_IMG_DIR / r["image"]).exists():
            continue
        eval_samples.append(r)
        if len(eval_samples) >= n_samples:
            break
    print(f"prepared {len(eval_samples)} eval samples", flush=True)

    # Ablation pre-hook on every o_proj
    ablation_heads_active: list[tuple[int, int]] = []

    def make_oproj_prehook(L: int):
        def fn(module: torch.nn.Module, args: tuple) -> tuple | None:
            x = args[0]
            for lh, hh in ablation_heads_active:
                if lh != L:
                    continue
                start = hh * head_dim
                end = start + head_dim
                x[:, :, start:end] = 0.0
            return None

        return fn

    captured_h_probe: list[torch.Tensor] = []
    captured_h_digit: list[torch.Tensor] = []

    def make_layer_hook(sink: list[torch.Tensor]):
        def fn(module: torch.nn.Module, args: tuple, output: Any) -> None:
            h = output[0] if isinstance(output, tuple) else output
            sink.append(h[:, -1, :].detach().clone())

        return fn

    handles = []
    for L in range(num_layers):
        h = layers[L].self_attn.o_proj.register_forward_pre_hook(make_oproj_prehook(L))
        handles.append(h)
    hp = layers[probe_layer].register_forward_hook(make_layer_hook(captured_h_probe))
    handles.append(hp)
    if digit_layer != probe_layer:
        hd = layers[digit_layer].register_forward_hook(make_layer_hook(captured_h_digit))
        handles.append(hd)

    results_by_condition: list[dict[str, Any]] = []
    for cond_name, head_list in ab_spec.items():
        ablation_heads_active.clear()
        ablation_heads_active.extend([tuple(hh) for hh in head_list])
        per_sample: list[dict[str, Any]] = []
        n_ok = 0
        n_parsed = 0
        n_digit_emit = 0
        t0 = time.time()
        for r in eval_samples:
            action = actions[r["task_id"]]
            img = Image.open(AGENTNET_IMG_DIR / r["image"]).convert("RGB")
            xn, yn = r["click_xy_norm"]
            cropped, xn_c, yn_c = click_aware_crop(img, xn, yn)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": cropped},
                        {"type": "text", "text": build_prompt(action, coord_mode)},
                    ],
                }
            ]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(text=[text], images=[cropped], return_tensors="pt", padding=True).to(
                device
            )

            captured_h_probe.clear()
            captured_h_digit.clear()

            eos_id = processor.tokenizer.eos_token_id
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
                processor.tokenizer.decode([gid], skip_special_tokens=False)
                for gid in generated_ids
            ]
            gen_text = "".join(generated_strs)

            digit_idx = [i for i, t in enumerate(generated_strs) if any(c.isdigit() for c in t)]
            shifted = [i + 1 for i in digit_idx if i + 1 < len(captured_h_probe)]
            if shifted:
                n_digit_emit += 1
                h_probe_vec = (
                    torch.stack([captured_h_probe[i] for i in shifted], dim=0)
                    .float()
                    .cpu()
                    .numpy()
                    .mean(axis=0)
                    .squeeze()
                )
                if digit_layer != probe_layer:
                    h_digit_vec = (
                        torch.stack([captured_h_digit[i] for i in shifted], dim=0)
                        .float()
                        .cpu()
                        .numpy()
                        .mean(axis=0)
                        .squeeze()
                    )
                else:
                    h_digit_vec = h_probe_vec
            else:
                h_probe_vec = captured_h_probe[-1].float().cpu().numpy().squeeze()
                if digit_layer != probe_layer:
                    h_digit_vec = captured_h_digit[-1].float().cpu().numpy().squeeze()
                else:
                    h_digit_vec = h_probe_vec

            xy_hat_probe = W_probe @ h_probe_vec.astype(np.float64) + b_probe
            xy_true = np.array([xn_c, yn_c])
            err_probe = float(np.linalg.norm(xy_hat_probe - xy_true))

            parsed = parse_xy(gen_text, coord_mode)
            if parsed is not None:
                n_parsed += 1
                xy_pred = np.array(parsed)
                err_gen = float(np.linalg.norm(xy_pred - xy_true))
                ok = err_gen <= NEAR_RADIUS / GRID
                if ok:
                    n_ok += 1
            else:
                err_gen = float("nan")
                ok = False

            dm_probe = logit_lens_digit_mass(h_probe_vec, lm_head, gain, digit_ids)
            dm_digit = (
                dm_probe
                if digit_layer == probe_layer
                else logit_lens_digit_mass(h_digit_vec, lm_head, gain, digit_ids)
            )

            per_sample.append(
                {
                    "task_id": r["task_id"],
                    "xy_true": [float(xn_c), float(yn_c)],
                    "xy_probe": xy_hat_probe.tolist(),
                    "err_probe": err_probe,
                    "parsed_xy": parsed,
                    "err_gen": err_gen,
                    "ok": ok,
                    f"digit_mass_L{probe_layer}": dm_probe,
                    f"digit_mass_L{digit_layer}": dm_digit,
                    "n_digit_steps": len(digit_idx),
                    "gen_text": gen_text[:200],
                }
            )

        n = len(per_sample)
        err_probes = [s["err_probe"] for s in per_sample]
        err_gens = [s["err_gen"] for s in per_sample if not np.isnan(s["err_gen"])]
        dm_p = [s[f"digit_mass_L{probe_layer}"] for s in per_sample]
        dm_d = [s[f"digit_mass_L{digit_layer}"] for s in per_sample]
        summary = {
            "name": cond_name,
            "ablated_heads": head_list,
            "n_samples": n,
            "n_ok": n_ok,
            "n_parsed": n_parsed,
            "n_digit_emit": n_digit_emit,
            "ok_rate": n_ok / max(n, 1),
            "parse_rate": n_parsed / max(n, 1),
            "digit_emit_rate": n_digit_emit / max(n, 1),
            "err_probe_mean": float(np.mean(err_probes)),
            "err_gen_mean": float(np.mean(err_gens)) if err_gens else float("nan"),
            f"digit_mass_L{probe_layer}_mean": float(np.mean(dm_p)),
            f"digit_mass_L{digit_layer}_mean": float(np.mean(dm_d)),
            "elapsed_s": time.time() - t0,
            "per_sample": per_sample,
        }
        results_by_condition.append(summary)
        print(
            f"  [{cond_name:<22}] n={n} ok={summary['ok_rate']:.3f} "
            f"parse={summary['parse_rate']:.3f} err_probe={summary['err_probe_mean']:.4f} "
            f"dm_L{probe_layer}={summary[f'digit_mass_L{probe_layer}_mean']:.4f} "
            f"dm_L{digit_layer}={summary[f'digit_mass_L{digit_layer}_mean']:.4f} "
            f"({summary['elapsed_s']:.0f}s)",
            flush=True,
        )

    for h in handles:
        h.remove()

    out_path = OUT_DIR / f"head_ablation_{tag}_L{probe_layer}_n{len(eval_samples)}.json"
    stripped: list[dict[str, Any]] = []
    for r in results_by_condition:
        rr = {k: v for k, v in r.items() if k != "per_sample"}
        rr["per_sample_count"] = len(r["per_sample"])
        stripped.append(rr)
    out_path.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "tag": tag,
                "coord_mode": coord_mode,
                "probe_layer": probe_layer,
                "digit_layer": digit_layer,
                "num_layers": int(num_layers),
                "num_heads": int(num_heads),
                "head_dim": int(head_dim),
                "summary": stripped,
                "detailed": results_by_condition,
            },
            indent=2,
        )
    )
    print(f"\nwrote {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model-id",
        default=os.environ.get("VLM_GS_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct"),
    )
    ap.add_argument("--tag", default=os.environ.get("VLM_GS_TAG", "qwen25vl_base"))
    ap.add_argument(
        "--coord-mode",
        default=os.environ.get("VLM_GS_COORD_MODE", "point"),
        choices=["point", "bbox"],
    )
    ap.add_argument("--ablation-json", type=Path, required=True)
    ap.add_argument("--probe-layer", type=int, required=True)
    ap.add_argument("--digit-layer", type=int, default=None)
    ap.add_argument("--n-samples", type=int, default=1000)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    run(
        model_id=args.model_id,
        tag=args.tag,
        coord_mode=args.coord_mode,
        ablation_json=args.ablation_json,
        probe_layer=args.probe_layer,
        digit_layer=args.digit_layer,
        n_samples=args.n_samples,
        device=args.device,
    )


if __name__ == "__main__":
    main()
