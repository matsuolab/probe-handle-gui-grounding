"""Steering cell files of one tag, and whether a baseline cell is a cell's unedited run.

Rates conditioned on the baseline outcome (repair on the baseline's failures,
retention on its hits) pair every task of an edited cell with the unedited
generation of the same run. A baseline cell of another run (the same tasks under
another attention backend or prompt, say) gives wrong conditional rates, so the two
steering summaries read their cells through `steering_cells` and give conditional
rates only to the cells for which `is_own_run` holds.

The rule has no inferred step. scripts/steering_erasure/probe_direction_steering.py
writes a block `run` into every cell of one invocation: an identifier generated once
per invocation (or taken from VLM_GS_RUN_ID, to tie several processes of one run
together), the tag and the protocol (checkpoint, model family, prompt format,
attention backend). A cell passes when it has the task ids of the baseline cell and
its `run` block equals the baseline's. The decision is made per file.

Cells without the block carry no evidence and do not pass. For such
records the user can assert the pairing: VLM_GS_OWN_BASELINE_CELLS lists, separated
by commas, the specs of the cells whose unedited run is the baseline cell
(e.g. "14:gt:1,14:gt:10"). The assertion is honoured only where a `run` block is
missing; the task ids must still be equal; the summaries record the asserted specs.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

RUN_KEY = "run"
ASSERT_ENV = "VLM_GS_OWN_BASELINE_CELLS"
# probe_steering_{tag}_L{layer}_{cond}_a{alpha}.json; the tag group is greedy, so a file
# of a longer tag that merely starts with the requested one is recognised as such
CELL_FILE = re.compile(
    r"probe_steering_(?P<tag>.+)_L(?P<layer>\d+)_(?P<cond>gt|probe|random|wrong)_a[0-9.eE+-]+\.json"
)


def _check_tag(c: dict[str, Any], tag: str, name: str) -> None:
    recorded = (c.get(RUN_KEY) or {}).get("tag")
    if recorded is not None and recorded != tag:
        raise SystemExit(f"{name}: recorded tag {recorded!r}, expected {tag!r}")


def steering_baseline(out_dir: Path, tag: str) -> dict[str, Any] | None:
    """The baseline cell of exactly `tag`, or None if the file is absent."""
    p = out_dir / f"probe_steering_{tag}_baseline.json"
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    if not isinstance(c, dict) or "per_sample" not in c:
        raise SystemExit(f"{p.name}: not a steering cell record")
    _check_tag(c, tag, p.name)
    return c


def steering_cells(out_dir: Path, tag: str, layer: int | None = None) -> list[dict[str, Any]]:
    """Edited steering cells of exactly `tag` (optionally of one layer).

    Only canonical cell files of this tag are used; the summary file, the baseline
    file and the files of another tag that starts with `tag` do not qualify. The
    recorded layer and condition must agree with the file name, a recorded tag with
    `tag`, and a spec may occur in one file only.
    """
    cells: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for p in sorted(out_dir.glob(f"probe_steering_{tag}_L*.json")):
        m = CELL_FILE.fullmatch(p.name)
        if m is None or m["tag"] != tag or (layer is not None and int(m["layer"]) != layer):
            continue
        c = json.loads(p.read_text())
        if not isinstance(c, dict) or "per_sample" not in c or "spec" not in c:
            raise SystemExit(f"{p.name}: not a steering cell record")
        if c.get("layer") != int(m["layer"]) or c.get("cond") != m["cond"]:
            raise SystemExit(f"{p.name}: recorded layer / condition differ from the file name")
        _check_tag(c, tag, p.name)
        if c["spec"] in seen:
            raise SystemExit(f"steering cell {c['spec']} found in {seen[c['spec']]} and {p.name}")
        seen[c["spec"]] = p.name
        cells.append(c)
    return cells


def asserted_specs() -> set[str]:
    """Cell specs the user declares to be edits of the baseline cell's run."""
    return {s.strip() for s in os.environ.get(ASSERT_ENV, "").split(",") if s.strip()}


def is_own_run(
    base: dict[str, Any], cell: dict[str, Any], asserted: set[str] | frozenset[str] = frozenset()
) -> bool:
    """Whether the baseline cell `base` is the unedited run of the edited cell `cell`."""
    if {r["task_id"] for r in cell["per_sample"]} != {r["task_id"] for r in base["per_sample"]}:
        return False
    run, base_run = cell.get(RUN_KEY), base.get(RUN_KEY)
    if run is not None and base_run is not None:
        return run == base_run
    return cell["spec"] in asserted
