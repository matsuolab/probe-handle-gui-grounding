"""Build an AgentNet-layout view of ScreenSpot-Pro for the intervention scripts.

The collection and intervention scripts resolve their sample list, instruction
lookup, and image directory from DATA_DIR (env VLM_GS_DATA). This script
converts the ScreenSpot-Pro annotations into that layout, so the same scripts
run on ScreenSpot-Pro with no code changes:

    <DATA_DIR>/ssp_shadow/samples_agentnet.jsonl    task_id / image / click_xy_norm
    <DATA_DIR>/ssp_shadow/agentnet_ubuntu_5k.jsonl  task_id -> instruction (traj[0].value.action)
    <DATA_DIR>/ssp_shadow/agentnet_imgs             symlink -> ../screenspot_pro/images

The scripts' click_aware_crop cuts the same min(W, H) square as on AgentNet,
and the hit radius (3/24 in the cropped frame) is unchanged. Extra fields
(group, ui_type, bbox, img_size) are carried through.

Then run the other scripts with:
    VLM_GS_DATA=<DATA_DIR>/ssp_shadow  VLM_GS_TAG=<model>_ssp

Usage:
    uv run python scripts/data/build_screenspot_pro_view.py
"""

from __future__ import annotations

import json
import os

from probe_handle.paths import DATA_DIR
from probe_handle.screenspot_pro import load_samples

SHADOW_DIR = DATA_DIR / "ssp_shadow"


def main() -> None:
    samples = load_samples()
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)

    img_link = SHADOW_DIR / "agentnet_imgs"
    if not img_link.exists() and not img_link.is_symlink():
        # relative target, so the link also resolves when DATA_DIR is a relative path
        os.symlink(os.path.join("..", "screenspot_pro", "images"), img_link)

    seen: set[str] = set()
    sample_rows: list[str] = []
    traj_rows: list[str] = []
    for it in samples:
        tid = it["id"]
        if tid in seen:
            raise SystemExit(f"duplicate ScreenSpot-Pro id: {tid}")
        seen.add(tid)
        w, h = it["img_size"]
        cx, cy = it["click_xy_pixel"]
        sample_rows.append(
            json.dumps(
                {
                    "task_id": tid,
                    "image": it["img_filename"],
                    "click_xy_norm": [cx / w, cy / h],
                    "bbox": it["bbox"],
                    "img_size": it["img_size"],
                    "group": it["group"],
                    "ui_type": it["ui_type"],
                    "application": it["application"],
                    "platform": it["platform"],
                }
            )
        )
        traj_rows.append(
            json.dumps({"task_id": tid, "traj": [{"value": {"action": it["instruction"]}}]})
        )

    (SHADOW_DIR / "samples_agentnet.jsonl").write_text("\n".join(sample_rows) + "\n")
    (SHADOW_DIR / "agentnet_ubuntu_5k.jsonl").write_text("\n".join(traj_rows) + "\n")
    print(f"wrote {len(sample_rows)} SSP samples to {SHADOW_DIR}")


if __name__ == "__main__":
    main()
