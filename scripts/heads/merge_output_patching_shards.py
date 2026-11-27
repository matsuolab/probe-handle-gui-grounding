"""Merge the shard files of scripts/heads/head_output_patching.py (run with
VLM_GS_SHARD_START / VLM_GS_SHARD_END) into one file with re-aggregated summaries.

Usage: uv run python scripts/heads/merge_output_patching_shards.py <n_target>
"""

from __future__ import annotations

import json
import sys

import numpy as np

from probe_handle.paths import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "artifacts" / "head_output_patching"


def main(n_target: int) -> None:
    shard_paths = sorted(OUT_DIR.glob(f"head_output_patching_n{n_target}_shard*.json"))
    if not shard_paths:
        print(f"no shards found at {OUT_DIR}/head_output_patching_n{n_target}_shard*.json")
        sys.exit(1)
    print(f"merging {len(shard_paths)} shards:")
    for p in shard_paths:
        print(f"  {p.name}")

    all_results: list[dict] = []
    conditions = None
    for p in shard_paths:
        d = json.loads(p.read_text())
        if conditions is None:
            conditions = d["conditions"]
        all_results.extend(d["results"])

    n = len(all_results)
    print(f"\ntotal merged samples: {n}")

    # Re-aggregate summary per condition (same logic as head_output_patching.py)
    summary = []
    assert conditions is not None
    for c_idx, cond in enumerate(conditions):
        rows = [s["per_cond"][c_idx] for s in all_results]
        n_ok = sum(1 for r in rows if r["ok"])
        n_parsed = sum(1 for r in rows if r["parsed"] is not None)
        errs = [r["err_gen"] for r in rows if not np.isnan(r["err_gen"])]
        n_digit_total = sum(r["n_digit_emit"] for r in rows)
        n_match_total = sum(r["target_digit_match"] for r in rows)
        summary.append(
            {
                "name": cond["name"],
                "n_samples": n,
                "ok_rate": n_ok / max(n, 1),
                "parse_rate": n_parsed / max(n, 1),
                "err_gen_mean": float(np.mean(errs)) if errs else float("nan"),
                "target_digit_hit_rate": (
                    n_match_total / max(n_digit_total, 1)
                    if cond.get("kind") == "fixed_digit"
                    else None
                ),
                "n_digit_emit_total": n_digit_total,
            }
        )

    out_path = OUT_DIR / f"head_output_patching_n{n_target}.json"
    out_path.write_text(
        json.dumps(
            {"conditions": conditions, "summary": summary, "results": all_results}, indent=2
        )
    )
    print(f"\nwrote {out_path}")
    print()
    print(f"{'condition':<22} {'ok':<6} {'parse':<7} {'err':<8} {'tgt_hit':<10} {'n_dig':<6}")
    print("-" * 70)
    for s in summary:
        thr = f"{s['target_digit_hit_rate']:.3f}" if s["target_digit_hit_rate"] is not None else "-"
        err = f"{s['err_gen_mean']:.3f}" if not np.isnan(s["err_gen_mean"]) else "nan"
        print(
            f"{s['name']:<22} {s['ok_rate']:<6.3f} {s['parse_rate']:<7.3f} "
            f"{err:<8} {thr:<10} {s['n_digit_emit_total']:<6}"
        )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) >= 2 else 1000
    main(n)
