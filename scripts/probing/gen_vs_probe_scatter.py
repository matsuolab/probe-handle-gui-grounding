"""Per-sample generation error versus probe error at the probe-best layer (CPU).

This script recomputes the
out-of-fold probe prediction (clipped to [0, 1]) at each model's probe-best layer
from the collection npz and writes, per model, the per-sample pair
(err_gen, err_probe), the 2x2 ok / fail cell counts at the hit radius over parsed
generations, and the Pearson correlation of the two errors.

Inputs (any subset that exists is processed), under <RESULTS_DIR>/artifacts/probe/: the
npz and json files named in TARGETS.

Output:

    <RESULTS_DIR>/artifacts/probe/gen_vs_probe_scatter.json

Usage:

    uv run python scripts/probing/gen_vs_probe_scatter.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from probe_handle.paths import RESULTS_DIR

PROBE_DIR = RESULTS_DIR / "artifacts" / "probe"
OUT = PROBE_DIR / "gen_vs_probe_scatter.json"

# (tag, display, npz, json) — the JSON gives us the best_layer for that NPZ.
TARGETS = [
    (
        "qwen25vl_base",
        "Qwen2.5-VL-7B",
        "failure_conditional_probe_qwen25vl_base_centered_n978.npz",
        "failure_conditional_probe_qwen25vl_base_centered_n978.json",
    ),
    (
        "qwen25vl_3b",
        "Qwen2.5-VL-3B",
        "failure_conditional_probe_qwen25vl_3b_centered_n1000.npz",
        "failure_conditional_probe_qwen25vl_3b_centered_n1000.json",
    ),
    (
        "osatlas",
        "OS-Atlas-7B",
        "failure_conditional_probe_osatlas_centered_n1000.npz",
        "failure_conditional_probe_osatlas_centered_n1000.json",
    ),
]

N_SPLITS = 5
PROBE_ALPHA = 1.0
NEAR_RADIUS = int(os.environ.get("VLM_GS_NEAR_RADIUS", "3"))
OK_THRESHOLD = NEAR_RADIUS / 24.0  # hit radius τ (default 3/24)


def fit_oof(h: np.ndarray, y: np.ndarray) -> np.ndarray:
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    yhat = np.zeros_like(y)
    for tr, te in kf.split(h):
        yhat[te] = Ridge(alpha=PROBE_ALPHA).fit(h[tr], y[tr]).predict(h[te])
    return np.clip(yhat, 0.0, 1.0)


def process(tag: str, disp: str, npz_path: Path, json_path: Path) -> dict | None:
    if not npz_path.exists():
        print(f"skip {tag}: {npz_path.name} not present")
        return None
    if not json_path.exists():
        print(f"skip {tag}: {json_path.name} not present (need best_layer)")
        return None

    summary = json.loads(json_path.read_text())["summary"]
    best_L = int(summary["best_layer"])

    d = np.load(npz_path, allow_pickle=True)
    rows = [dict(r) for r in d["rows"]]
    H = d["H"]  # (N, n_layers, hidden_dim)
    y = np.array([r["xy_true"] for r in rows], dtype=np.float64)
    gen_err = np.array([r["err_gen"] for r in rows], dtype=np.float64)
    gen_ok = np.array([bool(r["ok"]) for r in rows], dtype=bool)

    h = H[:, best_L, :].astype(np.float64)
    yhat = fit_oof(h, y)
    probe_err = np.sqrt(((yhat - y) ** 2).sum(axis=1))

    finite = np.isfinite(gen_err)
    quadrants = {
        "gen_ok_probe_ok": int(((gen_err <= OK_THRESHOLD) & (probe_err <= OK_THRESHOLD) & finite).sum()),
        "gen_ok_probe_fail": int(((gen_err <= OK_THRESHOLD) & (probe_err > OK_THRESHOLD) & finite).sum()),
        "gen_fail_probe_ok": int(((gen_err > OK_THRESHOLD) & (probe_err <= OK_THRESHOLD) & finite).sum()),
        "gen_fail_probe_fail": int(((gen_err > OK_THRESHOLD) & (probe_err > OK_THRESHOLD) & finite).sum()),
        "gen_parsefail": int((~finite).sum()),
    }
    # Pearson r on parse-ok samples.
    if finite.sum() >= 3:
        r = float(np.corrcoef(gen_err[finite], probe_err[finite])[0, 1])
    else:
        r = None

    fail_mask = gen_err > OK_THRESHOLD
    fail_probe_ok = (probe_err[fail_mask] <= OK_THRESHOLD).mean() if fail_mask.any() else None

    return {
        "display": disp,
        "tag": tag,
        "best_layer": best_L,
        "n": len(rows),
        "ok_threshold": OK_THRESHOLD,
        "per_sample": [
            {
                "task_id": rows[i]["task_id"],
                "err_gen": float(gen_err[i]) if finite[i] else None,
                "err_probe": float(probe_err[i]),
                "gen_ok": bool(gen_ok[i]),
            }
            for i in range(len(rows))
        ],
        "quadrants": quadrants,
        "pearson_gen_probe": r,
        "fail_probe_hit_rate": float(fail_probe_ok) if fail_probe_ok is not None else None,
    }


def main() -> None:
    out: dict = {}
    for tag, disp, npz_name, json_name in TARGETS:
        rec = process(tag, disp, PROBE_DIR / npz_name, PROBE_DIR / json_name)
        if rec is None:
            continue
        out[tag] = rec
        q = rec["quadrants"]
        n_fail = q["gen_fail_probe_ok"] + q["gen_fail_probe_fail"]
        rate = (rec["fail_probe_hit_rate"] or 0.0) * 100
        print(
            f"{tag:18s} L{rec['best_layer']:<2d} n={rec['n']:4d}  "
            f"fail n={n_fail:4d}  probe-on-fail {rate:5.1f}%  "
            f"pearson(gen,probe)={rec['pearson_gen_probe']:.3f}"
        )

    OUT.write_text(json.dumps(out, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
