"""Ablation of the digit-logit attribution clusters, Qwen2.5-VL-7B.

Reads the signed attribution scores written by scripts/heads/atp_digit_logit_7b.py,
ranks the heads with a positive mean signed score ("suppressors" in the condition
names: zeroing them is predicted to lower the digit cross-entropy) and those with a
negative one ("promoters"), and regenerates the click under cumulative ablation.
The two clusters are ordered by the mean signed score itself, the positive heads in
descending and the negative heads in ascending order (most negative first); this is
not the mean-absolute ranking that scripts/heads/select_top_heads.py uses.


    baseline            no ablation
    supp_top{1,3,5,8}   zero the top-k positive-signed heads
    supp_top5_damp0.5   scale (not zero) the top-5 positive-signed heads by 0.5
    promo_top3_ablate   zero the top-3 negative-signed heads
    random5             zero 5 random heads (seeded)

Ablation zeroes (or scales) the o_proj per-head input slice at all positions. The
summary reports the click hit rate with a bootstrap interval and the parse rate
per condition.

Usage:
    uv run python scripts/heads/ablate_attribution_clusters.py [n_samples=40] [atp_json]
    (atp_json defaults to the attribution file with the most digit positions)
Output: <RESULTS_DIR>/artifacts/suppressor_ablation/suppressor_ablation_n{N}.json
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
ATP_DIR = RESULTS_DIR / "artifacts" / "atp_attribution"
OUT_DIR = RESULTS_DIR / "artifacts" / "suppressor_ablation"

BASE_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3

NUM_HEADS = 28
HEAD_DIM = 128
NUM_LAYERS = 28
MAX_NEW_TOKENS = 64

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


def parse_xy(text: str) -> tuple[float, float] | None:
    """Parse the click from the output text."""
    m = POINT_RE.search(text)
    if not m:
        return None
    return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0


def latest_atp_json() -> Path:
    """Find the highest-n_obs AtP-style JSON in ATP_DIR."""
    cands = sorted(ATP_DIR.glob("atp_attribution_qwen25vl_base_n*.json"))
    if not cands:
        raise SystemExit(f"no AtP-style json found in {ATP_DIR}")

    def n_of(p: Path) -> int:
        m = re.search(r"_n(\d+)\.json$", p.name)
        return int(m.group(1)) if m else 0

    return max(cands, key=n_of)


def load_head_sets(atp_path: Path) -> dict[str, list[tuple[int, int]]]:
    """Read AtP-style JSON; return ranked suppressor / promoter head lists."""
    blob = json.loads(atp_path.read_text())
    rows = blob["all"]
    # Suppressors: positive signed, ranked by signed descending.
    supp = sorted(
        (r for r in rows if r["atp_signed"] > 0),
        key=lambda r: -r["atp_signed"],
    )
    # Promoters: negative signed, ranked by signed ascending (most negative first).
    promo = sorted(
        (r for r in rows if r["atp_signed"] < 0),
        key=lambda r: r["atp_signed"],
    )
    return {
        "suppressors": [(r["layer"], r["head"]) for r in supp],
        "promoters": [(r["layer"], r["head"]) for r in promo],
    }


def run(n_samples: int, atp_path: Path) -> None:
    """Cumulative suppressor-head ablation across configured conditions."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    print(f"Reading AtP-style head sets from {atp_path}", flush=True)
    head_sets = load_head_sets(atp_path)
    supp = head_sets["suppressors"]
    promo = head_sets["promoters"]
    print(f"  top-8 suppressors: {supp[:8]}")
    print(f"  top-3 promoters:   {promo[:3]}")

    rng = np.random.default_rng(0)
    random5 = [
        (int(rng.integers(0, NUM_LAYERS)), int(rng.integers(0, NUM_HEADS))) for _ in range(5)
    ]

    conditions: list[dict[str, Any]] = [
        {"name": "baseline", "heads": [], "scale": 0.0},
        {"name": "supp_top1", "heads": supp[:1], "scale": 0.0},
        {"name": "supp_top3", "heads": supp[:3], "scale": 0.0},
        {"name": "supp_top5", "heads": supp[:5], "scale": 0.0},
        {"name": "supp_top8", "heads": supp[:8], "scale": 0.0},
        {"name": "supp_top5_damp0.5", "heads": supp[:5], "scale": 0.5},
        {"name": "promo_top3_ablate", "heads": promo[:3], "scale": 0.0},
        {"name": "random5", "heads": random5, "scale": 0.0},
    ]

    print(f"Loading base {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    model.eval()

    # Mutable ablation state honoured by the o_proj pre-hooks.
    ablation_state: dict[str, Any] = {"heads": [], "scale": 0.0}

    def make_pre_hook(L: int):
        def fn(module: torch.nn.Module, args: tuple) -> None:
            x = args[0]  # (b, q, num_heads * HD)
            for lh, hh in ablation_state["heads"]:
                if lh != L:
                    continue
                sl = slice(hh * HEAD_DIM, (hh + 1) * HEAD_DIM)
                x[:, :, sl] = x[:, :, sl] * ablation_state["scale"]
            return None

        return fn

    handles = []
    for L in range(NUM_LAYERS):
        h = model.model.language_model.layers[L].self_attn.o_proj.register_forward_pre_hook(
            make_pre_hook(L)
        )
        handles.append(h)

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

    eos_id = processor.tokenizer.eos_token_id

    def generate(inputs: dict[str, torch.Tensor]) -> str:
        """Greedy generation via model.generate(). The ablation hook continues to
        fire on every step via the registered forward_pre_hook.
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
        new_ids = gen_out[0, prompt_len:].tolist()
        return "".join(
            processor.tokenizer.decode([gid], skip_special_tokens=False) for gid in new_ids
        )

    results: list[dict[str, Any]] = []
    t0 = time.time()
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
            ablation_state["heads"] = [tuple(h) for h in cond["heads"]]
            ablation_state["scale"] = cond["scale"]
            gen_text = generate(inputs)
            parsed = parse_xy(gen_text)
            if parsed is not None:
                err_gen = float(np.linalg.norm(np.array(parsed) - np.array([xn_c, yn_c])))
                ok = err_gen <= NEAR_RADIUS / GRID
            else:
                err_gen = float("nan")
                ok = False
            per_cond.append(
                {
                    "name": cond["name"],
                    "parsed": parsed,
                    "err_gen": err_gen,
                    "ok": ok,
                    "gen_text": gen_text[:100],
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

    for h in handles:
        h.remove()

    # Aggregate with bootstrap CI on OK rate.
    def bootstrap_ci(flags: list[bool], n_boot: int = 2000) -> tuple[float, float]:
        arr = np.array(flags, dtype=np.float64)
        if len(arr) == 0:
            return (float("nan"), float("nan"))
        boot = np.array(
            [rng.choice(arr, size=len(arr), replace=True).mean() for _ in range(n_boot)]
        )
        return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    summary = []
    for c_idx, cond in enumerate(conditions):
        rows = [s["per_cond"][c_idx] for s in results]
        n = len(rows)
        ok_flags = [r["ok"] for r in rows]
        n_ok = sum(ok_flags)
        n_parsed = sum(1 for r in rows if r["parsed"] is not None)
        errs = [r["err_gen"] for r in rows if not np.isnan(r["err_gen"])]
        lo, hi = bootstrap_ci(ok_flags)
        summary.append(
            {
                "name": cond["name"],
                "ablated_heads": [list(h) for h in cond["heads"]],
                "scale": cond["scale"],
                "n_samples": n,
                "ok_rate": n_ok / max(n, 1),
                "ok_ci95": [lo, hi],
                "parse_rate": n_parsed / max(n, 1),
                "err_gen_mean": float(np.mean(errs)) if errs else float("nan"),
            }
        )

    out_path = OUT_DIR / f"suppressor_ablation_n{len(results)}.json"
    out_path.write_text(
        json.dumps(
            {
                "atp_json": str(atp_path),
                "conditions": [
                    {"name": c["name"], "heads": [list(h) for h in c["heads"]], "scale": c["scale"]}
                    for c in conditions
                ],
                "summary": summary,
                "results": results,
            },
            indent=2,
        )
    )
    print(f"\nwrote {out_path}", flush=True)

    print()
    print(f"{'condition':<22} {'ok':<7} {'ok_ci95':<18} {'parse':<7} {'err_gen':<9}")
    print("-" * 70)
    for s in summary:
        ci = f"[{s['ok_ci95'][0]:.2f}, {s['ok_ci95'][1]:.2f}]"
        print(
            f"{s['name']:<22} {s['ok_rate']:<7.3f} {ci:<18} "
            f"{s['parse_rate']:<7.3f} {s['err_gen_mean']:<9.4f}"
        )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 40
    atp = Path(sys.argv[2]) if len(sys.argv) >= 3 else latest_atp_json()
    run(n, atp)
