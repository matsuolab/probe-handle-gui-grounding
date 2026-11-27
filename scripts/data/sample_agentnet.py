"""Sample AgentNet (Ubuntu) trajectories across the four main domains.

Filters:
    - traj[0].value.code matches pyautogui.click(x=..., y=...)
    - row.task_completed is True
    - traj[0].value.last_step_correct is True
    - row.domain maps to one of 4 main domains (Work / Professional / Daily / System)

Outputs:
    <DATA_DIR>/samples_agentnet.jsonl
    Size: VLM_GS_PER_DOMAIN per domain (default 50), or VLM_GS_TOTAL spread
    across domains by water-filling and capped by eligibility. The paper's
    evaluation split is VLM_GS_TOTAL=1000; its task
    ids are listed in sample_ids/agentnet_1000_task_ids.json. An existing sample
    file is renamed to samples_agentnet_n<old>.jsonl before overwrite, unless that file
    exists.
    The file interleaves the domains. The 200-task pilot set has the first 50
    tasks of each domain in domain-blocked order; scripts/data/build_pilot_view.py
    writes it from sample_ids/agentnet_pilot_200_task_ids.json.

Each output entry contains:
    task_id, instruction, domain, mega_domain, image (filename), code,
    click_xy_norm (tuple of float)

Usage:
    VLM_GS_TOTAL=1000 uv run python scripts/data/sample_agentnet.py
    uv run python scripts/data/sample_agentnet.py --counts   # eligibility only
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from typing import Any

from probe_handle.paths import DATA_DIR

TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
OUT_FILE = DATA_DIR / "samples_agentnet.jsonl"

PYAUTO_RE = re.compile(r"pyautogui\.click\s*\(\s*x\s*=\s*([0-9.]+)\s*,\s*y\s*=\s*([0-9.]+)")

DOMAIN_MAP: dict[str, str] = {
    "libreoffice_writer": "Work",
    "libreoffice_calc": "Work",
    "libreoffice_impress": "Work",
    "Thunderbird": "Work",
    "VScode": "Professional",
    "Gimp": "Professional",
    "Chrome": "Daily",
    "VLC": "Daily",
    "OS": "System",
    "MultiApp": "System",
}
PER_DOMAIN_TARGET = int(os.environ.get("VLM_GS_PER_DOMAIN", "50"))
# VLM_GS_TOTAL: if set, distribute that many samples across megas (capped per
# mega by eligibility), overriding the per-mega target above.
TOTAL_TARGET = int(os.environ["VLM_GS_TOTAL"]) if os.environ.get("VLM_GS_TOTAL") else None
SEED = 42


def iter_eligible() -> list[dict[str, Any]]:
    """Return all rows that pass the eligibility filters."""
    out: list[dict[str, Any]] = []
    with TRAJ_FILE.open() as fh:
        for line in fh:
            row = json.loads(line)
            if not row.get("task_completed"):
                continue
            traj = row.get("traj") or []
            if not traj:
                continue
            step0 = traj[0]
            v = step0.get("value", {})
            if not v.get("last_step_correct"):
                continue
            code = v.get("code", "")
            m = PYAUTO_RE.search(code)
            if not m:
                continue
            domain = row.get("domain") or ""
            if domain not in DOMAIN_MAP:
                continue
            x, y = float(m.group(1)), float(m.group(2))
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                continue
            out.append(
                {
                    "task_id": row["task_id"],
                    "instruction": row.get("instruction"),
                    "domain": domain,
                    "mega_domain": DOMAIN_MAP[domain],
                    "image": step0.get("image"),
                    "code": code,
                    "click_xy_norm": [x, y],
                }
            )
    return out


def water_fill(counts: dict[str, int], total: int) -> dict[str, int]:
    """Spread ``total`` over megas as evenly as possible, capped per mega."""
    targets = dict.fromkeys(counts, 0)
    remaining, active = total, set(counts)
    while remaining > 0 and active:
        share = remaining // len(active)
        if share == 0:
            for m in sorted(active, key=lambda k: counts[k] - targets[k], reverse=True):
                if remaining == 0:
                    break
                targets[m] += 1
                remaining -= 1
            break
        for m in list(active):
            add = min(share, counts[m] - targets[m])
            targets[m] += add
            remaining -= add
            if targets[m] >= counts[m]:
                active.discard(m)
    return targets


def main() -> None:
    """Sample the eval set. ``--counts`` prints eligibility and exits.

    SEED and the per-mega shuffle order are fixed, so a larger
    PER_DOMAIN_TARGET yields a superset of a smaller one.
    """
    random.seed(SEED)
    eligible = iter_eligible()
    print(f"Eligible total: {len(eligible)}")
    by_mega: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        by_mega[r["mega_domain"]].append(r)
    print("Eligible by mega-domain:")
    for k, v in sorted(by_mega.items()):
        print(f"  {k}: {len(v)} (sub-domains: {Counter(r['domain'] for r in v)})")

    counts = {m: len(v) for m, v in by_mega.items()}
    if TOTAL_TARGET is not None:
        targets = water_fill(counts, TOTAL_TARGET)
    else:
        targets = {m: min(PER_DOMAIN_TARGET, counts[m]) for m in counts}

    if "--counts" in sys.argv:
        ceiling = min(counts.values(), default=0)
        print(f"\nbalanced ceiling: {ceiling}/mega -> {ceiling * len(by_mega)} total")
        plan = ", ".join(f"{m}:{targets[m]}" for m in sorted(targets))
        print(f"plan ({sum(targets.values())} total): {plan}")
        return

    chosen: dict[str, list[dict[str, Any]]] = {}
    for mega, rows in sorted(by_mega.items()):
        random.shuffle(rows)
        picked = rows[: targets[mega]]
        if len(picked) < targets[mega]:
            print(f"WARNING: only {len(picked)} samples for {mega}")
        chosen[mega] = picked

    # Round-robin interleave so any prefix of the file stays ~balanced.
    samples: list[dict[str, Any]] = []
    for i in range(max((len(v) for v in chosen.values()), default=0)):
        for mega in sorted(chosen):
            if i < len(chosen[mega]):
                samples.append(chosen[mega][i])

    if OUT_FILE.exists():
        old_n = sum(1 for _ in OUT_FILE.open())
        bak = OUT_FILE.with_name(f"samples_agentnet_n{old_n}.jsonl")
        if not bak.exists():
            OUT_FILE.rename(bak)
            print(f"backed up existing {old_n}-sample file -> {bak.name}")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Wrote {len(samples)} samples to {OUT_FILE}")


if __name__ == "__main__":
    main()
