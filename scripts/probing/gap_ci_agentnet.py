"""Paired generation-versus-probe gap on AgentNet, with bootstrap intervals (CPU).

Reads the collection files
``<RESULTS_DIR>/artifacts/probe/failure_conditional_probe_<tag>_centered_n1000.npz``
(the full H stack plus per-sample ``rows`` with ``xy_true`` and ``err_gen``).
At the layer fixed in CONFIG for each model it recomputes the out-of-fold probe prediction
(not clipped to [0, 1]) and bootstraps the mean / median of the generation error,
the probe error, and the paired gap (``gen_err - probe_err``) over the samples
whose generation parsed (B=10,000; one generator, seed 42, shared across statistics).

Usage:
    uv run python scripts/probing/gap_ci_agentnet.py
Output: <RESULTS_DIR>/artifacts/probe/gap_ci_agentnet.json
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from probe_handle.paths import RESULTS_DIR

RESULTS = RESULTS_DIR
PROBE = RESULTS / "artifacts" / "probe"
OUT = PROBE / "gap_ci_agentnet.json"

CONFIG: dict[str, dict] = {
    "osatlas": {
        "best_L": 19,
        "npz": "failure_conditional_probe_osatlas_centered_n1000.npz",
        "disp": "OS-Atlas",
    },
    "qwen25vl_base": {
        "best_L": 14,
        "npz": "failure_conditional_probe_qwen25vl_base_centered_n1000.npz",
        "disp": "Qwen2.5-VL-7B",
    },
    "qwen25vl_3b": {
        "best_L": 21,
        "npz": "failure_conditional_probe_qwen25vl_3b_centered_n1000.npz",
        "disp": "Qwen2.5-VL-3B",
    },
}
N_BOOT = 10000
RNG = np.random.default_rng(42)


def boot_ci(x: np.ndarray) -> dict[str, dict[str, float]]:
    """Percentile bootstrap 95% CI for both the mean and the median."""
    x = np.asarray(x, dtype=np.float64)
    samp = x[RNG.integers(0, len(x), size=(N_BOOT, len(x)))]
    out: dict[str, dict[str, float]] = {}
    for name, point, stat in [
        ("mean", float(x.mean()), samp.mean(axis=1)),
        ("median", float(np.median(x)), np.median(samp, axis=1)),
    ]:
        out[name] = {
            "point": point,
            "lo": float(np.percentile(stat, 2.5)),
            "hi": float(np.percentile(stat, 97.5)),
        }
    return out


def main() -> None:
    out: dict[str, dict] = {}
    for tag, cfg in CONFIG.items():
        ly = cfg["best_L"]
        npz_path = PROBE / cfg["npz"]
        if not npz_path.exists():
            print(f"skip {tag}: missing {npz_path.name}")
            continue
        npz = np.load(npz_path, allow_pickle=True)
        h = npz["H"][:, ly, :].astype(np.float64)
        rows = npz["rows"]
        y = np.array([r["xy_true"] for r in rows], dtype=np.float64)
        # err_gen is baked in per sample; NaN means the generated click was
        # unparseable (the only parse-fail signal in the rows schema).
        gen_err = np.array(
            [
                float(r["err_gen"])
                if (r.get("err_gen") is not None and np.isfinite(float(r["err_gen"])))
                else np.nan
                for r in rows
            ]
        )

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        yhat = np.zeros_like(y)
        for tr, te in kf.split(h):
            yhat[te] = Ridge(alpha=1.0).fit(h[tr], y[tr]).predict(h[te])
        probe_err = np.linalg.norm(yhat - y, axis=1)

        ok = ~np.isnan(gen_err)
        gen = boot_ci(gen_err[ok])
        probe = boot_ci(probe_err[ok])
        gap = boot_ci(gen_err[ok] - probe_err[ok])
        out[tag] = {
            "display": cfg["disp"],
            "best_L": ly,
            "n": int(len(rows)),
            "n_parse_ok": int(ok.sum()),
            "gen_err": gen,
            "probe_err": probe,
            "gap_paired": gap,
        }
        for st in ("mean", "median"):
            g, p, a = gen[st], probe[st], gap[st]
            print(
                f"{tag:14s} {st:6s} gen {g['point']:.3f}[{g['lo']:.3f},{g['hi']:.3f}]  "
                f"probe {p['point']:.3f}[{p['lo']:.3f},{p['hi']:.3f}]  "
                f"gap {a['point']:+.3f}[{a['lo']:+.3f},{a['hi']:+.3f}]"
            )

    OUT.write_text(json.dumps(out, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
