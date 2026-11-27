"""Build the LoRA fine-tuning data from AgentNet trajectories outside the sample file.

Extracts the first-click step of each AgentNet Ubuntu trajectory that is not in
<DATA_DIR>/samples_agentnet.jsonl. For each remaining trajectory:
    1. Parse click(x=<float>, y=<float>) from the first step whose code has one.
    2. Open the screenshot.
    3. Compute the click position in the crop and build a
       bounding-box target ``(cx-K,cy-K),(cx+K,cy+K)`` (K = 10).
    4. Assemble an {image, prompt, response} entry and group it by main domain.

Then writes, under <DATA_DIR>/sft/:
    sft_data_balanced.jsonl      200 per domain (N=800)
    sft_data_all.jsonl           every extracted sample

Run this script on the pilot view
(VLM_GS_DATA=data/pilot200, written by scripts/data/build_pilot_view.py), after
`scripts/data/extract_agentnet_images.py --lora-train` has extracted the screenshots
of the remaining trajectories. A trajectory whose screenshot is missing is skipped;
the script stops if a domain has fewer than 200 usable samples.

Order of the balanced file: one generator (seed 42) shuffles the per-domain pools,
then shuffles a draw that is not written, then the balanced draw.

Usage:
    uv run python scripts/heads/build_lora_sft_data.py
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict

from PIL import Image

from probe_handle.paths import DATA_DIR

TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
EVAL_FILE = DATA_DIR / "samples_agentnet.jsonl"
IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = DATA_DIR / "sft"
OUT_DIR.mkdir(exist_ok=True)

CLICK_RE = re.compile(r"click\([^)]*x\s*=\s*([\d.]+)\s*,\s*y\s*=\s*([\d.]+)")
BBOX_HALFWIDTH = 10

GRID = 24
EFFECTIVE_PATCH = 28


def click_aware_crop_norm(xn: float, yn: float, w: int, h: int) -> tuple[float, float]:
    """Return crop-normalized (xn_c, yn_c) given full-image (xn, yn) and (w, h)."""
    if w == h:
        return xn, yn
    side = min(w, h)
    tx, ty = xn * w, yn * h
    x0 = max(0.0, min(float(w - side), tx - side / 2.0))
    y0 = max(0.0, min(float(h - side), ty - side / 2.0))
    return (tx - x0) / side, (ty - y0) / side


def build_response(xn_c: float, yn_c: float) -> str:
    """Bbox response from normalized click in crop."""
    cx = round(xn_c * 1000)
    cy = round(yn_c * 1000)
    x1 = max(0, min(999, cx - BBOX_HALFWIDTH))
    y1 = max(0, min(999, cy - BBOX_HALFWIDTH))
    x2 = max(0, min(999, cx + BBOX_HALFWIDTH))
    y2 = max(0, min(999, cy + BBOX_HALFWIDTH))
    return f"({x1},{y1}),({x2},{y2})"


def build_prompt(action: str) -> str:
    """OS-Atlas grounding prompt."""
    return (
        f"In this UI screenshot, what is the position of the element "
        f'corresponding to the command "{action}" (with bbox)?'
    )


def main() -> None:
    """Extract first-click samples and build the balanced training set."""
    # 1. Build domain -> mega_domain map from eval set
    eval_samples = [json.loads(line) for line in EVAL_FILE.read_text().splitlines()]
    d2m: dict[str, str] = {r["domain"]: r["mega_domain"] for r in eval_samples}
    eval_ids = {r["task_id"] for r in eval_samples}
    print(f"domain->mega map: {len(d2m)} domains, eval ids: {len(eval_ids)}")

    # 2. Extract samples from trajectories
    trajs = [json.loads(line) for line in TRAJ_FILE.read_text().splitlines()]
    all_samples: list[dict] = []
    skipped_no_click = 0
    skipped_no_image = 0
    skipped_no_mega = 0
    skipped_in_eval = 0
    skipped_oob = 0  # out of bounds after the crop

    for t in trajs:
        if t["task_id"] in eval_ids:
            skipped_in_eval += 1
            continue
        mega = d2m.get(t.get("domain", ""))
        if mega is None:
            skipped_no_mega += 1
            continue
        # Find first step with a parseable click code
        chosen_step = None
        for step in t.get("traj", []):
            code = step.get("value", {}).get("code", "") or ""
            m = CLICK_RE.search(code)
            if m:
                chosen_step = (step, float(m.group(1)), float(m.group(2)))
                break
        if chosen_step is None:
            skipped_no_click += 1
            continue
        step, xn, yn = chosen_step
        if not (0.0 <= xn <= 1.0 and 0.0 <= yn <= 1.0):
            skipped_oob += 1
            continue
        image_name = step.get("image")
        if not image_name:
            skipped_no_image += 1
            continue
        img_path = IMG_DIR / image_name
        if not img_path.exists():
            skipped_no_image += 1
            continue
        # Get image size for the crop
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            skipped_no_image += 1
            continue
        xn_c, yn_c = click_aware_crop_norm(xn, yn, w, h)
        if not (0.0 <= xn_c < 1.0 and 0.0 <= yn_c < 1.0):
            skipped_oob += 1
            continue
        action = step["value"].get("action", "") or ""
        if not action:
            continue
        response = build_response(xn_c, yn_c)
        all_samples.append(
            {
                "task_id": t["task_id"],
                "domain": t["domain"],
                "mega_domain": mega,
                "image": image_name,
                "image_size": [w, h],
                "click_xy_full": [xn, yn],
                "click_xy_in_crop": [xn_c, yn_c],
                "action": action,
                "prompt": build_prompt(action),
                "response": response,
            }
        )

    print(
        f"extracted {len(all_samples)} usable samples; "
        f"skipped: in_eval={skipped_in_eval} no_mega={skipped_no_mega} "
        f"no_click={skipped_no_click} no_image={skipped_no_image} "
        f"oob={skipped_oob}"
    )

    # 3. Bucket by mega
    by_mega: dict[str, list[dict]] = defaultdict(list)
    for s in all_samples:
        by_mega[s["mega_domain"]].append(s)
    print("per-mega: " + " ".join(f"{m}={len(v)}" for m, v in sorted(by_mega.items())))

    # 4. Balanced set (the first draw only advances the generator; see the docstring)
    rng = random.Random(42)
    for v in by_mega.values():
        rng.shuffle(v)

    recipes = {
        "unwritten_draw": {"Daily": 480, "Professional": 107, "System": 107, "Work": 107},
        "balanced": {"Daily": 200, "Professional": 200, "System": 200, "Work": 200},
    }

    # Master file
    master = OUT_DIR / "sft_data_all.jsonl"
    master.write_text("\n".join(json.dumps(s) for s in all_samples) + "\n")
    print(f"wrote {master} (n={len(all_samples)})")

    for name, mix in recipes.items():
        subset: list[dict] = []
        for mega, n in mix.items():
            pool = by_mega.get(mega, [])
            if len(pool) < n and name == "balanced":
                raise SystemExit(
                    f"{mega}: {len(pool)} usable samples, {n} needed; extract the training "
                    "screenshots first (extract_agentnet_images.py --lora-train)"
                )
            if len(pool) < n:
                n = len(pool)
            subset.extend(pool[:n])
        rng.shuffle(subset)
        if name != "balanced":
            continue
        out = OUT_DIR / f"sft_data_{name}.jsonl"
        out.write_text("\n".join(json.dumps(s) for s in subset) + "\n")
        print(f"wrote {out} (n={len(subset)}, mix={mix})")


if __name__ == "__main__":
    main()
