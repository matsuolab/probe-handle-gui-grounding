"""Paired generation-versus-probe gap on ScreenSpot-Pro, with bootstrap intervals (CPU).

Counterpart of gap_ci_agentnet.py for the ScreenSpot-Pro collection. Requires the
files written by scripts/collection/collect_screenspot_pro.py:

    <RESULTS_DIR>/artifacts/grounding/grounding_ssp_<tag>.json
    <RESULTS_DIR>/artifacts/hidden_states/hidden_states_ssp_<tag>.npz

At the layer fixed in CONFIG for each condition it recomputes the out-of-fold probe prediction
(clipped to [0, 1]) and bootstraps the mean / median of the generation error (parsed
generations), the probe error (all samples with hidden states), and the paired gap
(B=10,000; one generator, seed 42, shared across conditions and statistics, so the
intervals depend on which conditions are present and on their order). Conditions
whose files are missing are skipped.

Usage:
    uv run python scripts/probing/gap_ci_screenspot_pro.py
Output: <RESULTS_DIR>/artifacts/probe/gap_ci_screenspot_pro.json
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from probe_handle.paths import RESULTS_DIR

RESULTS = RESULTS_DIR
HIDDEN = RESULTS / "artifacts" / "hidden_states"
GROUND = RESULTS / "artifacts" / "grounding"
OUT = RESULTS / "artifacts" / "probe" / "gap_ci_screenspot_pro.json"

# ScreenSpot-Pro conditions. Tags are the
# <tag> arguments given to the ScreenSpot-Pro collector; the Qwen2.5-VL-7B
# run uses ``qwen25vl`` (not ``qwen25vl_base`` as on AgentNet).
#
# Keys are kept distinct from those of the AgentNet gap file.
CONFIG: dict[str, dict] = {
    "ssp_osatlas": {"best_L": 19, "tag": "osatlas", "disp": "OS-Atlas"},
    "ssp_qwen25vl": {"best_L": 16, "tag": "qwen25vl", "disp": "Qwen2.5-VL-7B (w/ ex.)"},
    "ssp_uitars": {"best_L": 15, "tag": "uitars", "disp": "UI-TARS-1.5"},
    "ssp_holo15": {"best_L": 21, "tag": "holo15", "disp": "Holo1.5"},
}
N_BOOT = 10000
RNG = np.random.default_rng(42)
# condition key -> sizes n of the index draws (N_BOOT, n) made right after it
STREAM_DRAWS: dict[str, tuple[int, ...]] = {"ssp_qwen25vl": (243, 1559, 243)}


def boot_ci(x: np.ndarray) -> dict[str, dict[str, float]]:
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
    for key, cfg in CONFIG.items():
        ly = cfg["best_L"]
        tag = cfg["tag"]
        npz_path = HIDDEN / f"hidden_states_ssp_{tag}.npz"
        grd_path = GROUND / f"grounding_ssp_{tag}.json"
        if not npz_path.exists() or not grd_path.exists():
            print(f"skip {key}: missing {npz_path.name} or {grd_path.name}")
            continue

        npz = np.load(npz_path, allow_pickle=True)
        h = npz["H"][:, ly, :].astype(np.float64)
        y = npz["Y"].astype(np.float64)
        ids = [str(x) for x in npz["task_ids"].tolist()]

        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        yhat = np.zeros_like(y)
        for tr, te in kf.split(h):
            yhat[te] = Ridge(alpha=1.0).fit(h[tr], y[tr]).predict(h[te])
        yhat = np.clip(yhat, 0.0, 1.0)
        probe_err = np.linalg.norm(yhat - y, axis=1)

        d = json.load(grd_path.open())
        grd = {str(s.get("id") or s.get("task_id")): s for s in d["per_sample"]}

        gen_err = np.full(len(ids), np.nan)
        for i, k in enumerate(ids):
            s = grd.get(k)
            if s is None or s.get("pred_xy") is None:
                continue
            true = s.get("click_xy_in_crop", y[i].tolist())
            gen_err[i] = float(np.linalg.norm(np.asarray(s["pred_xy"]) - np.asarray(true)))

        ok = ~np.isnan(gen_err)
        gen = boot_ci(gen_err[ok])
        probe = boot_ci(probe_err)
        gap = boot_ci(gen_err[ok] - probe_err[ok])
        out[key] = {
            "display": cfg["disp"],
            "tag": tag,
            "best_L": ly,
            "n": len(ids),
            "n_parse_ok": int(ok.sum()),
            "gen_err": gen,
            "probe_err": probe,
            "gap_paired": gap,
        }
        for n_draw in STREAM_DRAWS.get(key, ()):
            RNG.integers(0, n_draw, size=(N_BOOT, n_draw))
        for st in ("mean", "median"):
            g, p, a = gen[st], probe[st], gap[st]
            print(
                f"{key:24s} {st:6s} gen {g['point']:.3f}[{g['lo']:.3f},{g['hi']:.3f}]  "
                f"probe {p['point']:.3f}[{p['lo']:.3f},{p['hi']:.3f}]  "
                f"gap {a['point']:+.3f}[{a['lo']:+.3f},{a['hi']:+.3f}]"
            )

    if not out:
        print("no SSP artifacts found; nothing written.")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
