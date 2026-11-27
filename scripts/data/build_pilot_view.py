"""Build the 200-task pilot view of the AgentNet sample.

The 200-task pilot set holds the first 50 tasks of each domain of the 1,000-task
sample, in domain-blocked order (Daily, Professional, System, Work). It is not the
first 200 rows of the interleaved sample file: the members are the same, the order
is not, and fold assignments, pair draws and "first n" subsets follow the order.
The recorded order is sample_ids/agentnet_pilot_200_task_ids.json. This script
writes that set in the AgentNet layout:

    <DATA_DIR>/pilot200/samples_agentnet.jsonl    the 200 rows, in the recorded order
    <DATA_DIR>/pilot200/agentnet_ubuntu_5k.jsonl  symlink -> ../agentnet_ubuntu_5k.jsonl
    <DATA_DIR>/pilot200/agentnet_imgs             symlink -> ../agentnet_imgs

Run a script on the pilot set with VLM_GS_DATA=<DATA_DIR>/pilot200.

Usage:
    uv run python scripts/data/build_pilot_view.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from probe_handle.paths import DATA_DIR

REPO_ROOT = Path(__file__).resolve().parents[2]
PILOT_IDS = REPO_ROOT / "sample_ids" / "agentnet_pilot_200_task_ids.json"
SAMPLES_FILE = DATA_DIR / "samples_agentnet.jsonl"
VIEW_DIR = DATA_DIR / "pilot200"


def main() -> None:
    ids = json.loads(PILOT_IDS.read_text())
    rows = {}
    for line in SAMPLES_FILE.read_text().splitlines():
        row = json.loads(line)
        rows[row["task_id"]] = line
    missing = [t for t in ids if t not in rows]
    if missing:
        raise SystemExit(
            f"{len(missing)} pilot task ids are not in {SAMPLES_FILE} (first: {missing[0]}); "
            "build the 1,000-task sample first (VLM_GS_TOTAL=1000 sample_agentnet.py)"
        )
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    (VIEW_DIR / "samples_agentnet.jsonl").write_text("\n".join(rows[t] for t in ids) + "\n")
    for name in ("agentnet_ubuntu_5k.jsonl", "agentnet_imgs"):
        link = VIEW_DIR / name
        if not link.exists() and not link.is_symlink():
            os.symlink(os.path.join("..", name), link)
    print(f"wrote {len(ids)} pilot samples to {VIEW_DIR}")


if __name__ == "__main__":
    main()
