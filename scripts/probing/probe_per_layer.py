"""Per-layer ridge probe on a hidden-state file (CPU).

Reads ``<RESULTS_DIR>/artifacts/hidden_states/hidden_states_<tag>.npz`` (digit-averaged
last-position states, written by the pilot and ScreenSpot-Pro collectors). For each
decoder layer, fits a 5-fold cross-validated ridge regression (alpha=1.0) to the
target coordinate and reports R^2 and the Euclidean click error; the probe-best
layer is the one with the highest mean R^2.

Output: ``<RESULTS_DIR>/artifacts/probe/probe_per_layer_<tag>.json``

Usage:
    uv run python scripts/probing/probe_per_layer.py <tag>
"""

from __future__ import annotations

import json
import sys

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from probe_handle.paths import RESULTS_DIR

N_FOLDS = 5
ALPHA = 1.0


def probe_one_layer(features: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """5-fold CV. Return R^2, click err, per-coord R^2."""
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    r2s: list[float] = []
    r2_x: list[float] = []
    r2_y: list[float] = []
    errs: list[float] = []
    for tr, te in kf.split(features):
        clf = Ridge(alpha=ALPHA).fit(features[tr], targets[tr])
        y_hat = clf.predict(features[te])
        ss_res = ((targets[te] - y_hat) ** 2).sum(axis=0)
        ss_tot = ((targets[te] - targets[te].mean(axis=0, keepdims=True)) ** 2).sum(axis=0) + 1e-12
        r2_per = 1.0 - ss_res / ss_tot
        r2s.append(float(r2_per.mean()))
        r2_x.append(float(r2_per[0]))
        r2_y.append(float(r2_per[1]))
        errs.append(float(np.sqrt(((targets[te] - y_hat) ** 2).sum(axis=1)).mean()))
    return {
        "r2_mean": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s)),
        "r2_x": float(np.mean(r2_x)),
        "r2_y": float(np.mean(r2_y)),
        "err_mean": float(np.mean(errs)),
        "err_std": float(np.std(errs)),
    }


def main() -> None:
    """Per-layer probe summary."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    tag = sys.argv[1]
    path = RESULTS_DIR / "artifacts" / "hidden_states" / f"hidden_states_{tag}.npz"
    data = np.load(path, allow_pickle=True)
    h = data["H"]
    y = data["Y"]
    n_samples, n_layers, hidden_dim = h.shape
    print(f"{tag}: H={h.shape} Y={y.shape}")

    rows: list[dict[str, float]] = []
    for layer in range(n_layers):
        stats = probe_one_layer(h[:, layer, :].astype(np.float64), y)
        stats["layer"] = layer
        rows.append(stats)
        print(
            f"  L{layer:2d}  R²={stats['r2_mean']:+.3f}±{stats['r2_std']:.3f}  "
            f"err={stats['err_mean']:.4f}±{stats['err_std']:.4f}"
        )

    best = max(rows, key=lambda r: r["r2_mean"])
    summary = {
        "tag": tag,
        "n_samples": int(n_samples),
        "n_layers": int(n_layers),
        "hidden_dim": int(hidden_dim),
        "alpha": ALPHA,
        "best_layer": int(best["layer"]),
        "best_r2": float(best["r2_mean"]),
        "best_err": float(best["err_mean"]),
        "per_layer": rows,
    }
    out = RESULTS_DIR / "artifacts" / "probe" / f"probe_per_layer_{tag}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}  best=L{best['layer']} R²={best['r2_mean']:.3f}")


if __name__ == "__main__":
    main()
