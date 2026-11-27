"""Overlap of independently fitted k=32 DAS bases (CPU).

Compares orthonormal bases of the same model and layer by their principal angles
and reports the mean squared cosine; two random k=32 subspaces of R^d give k/d in
expectation. Principal angles are only defined within one model (same d).

Compared pairs, per model tag:
  seed pairs    refined_correction_{tag}_subspace_L{L}_k32[_seed{s}].npz
                (routing bases of scripts/routing/fit_routing_basis.py at the same
                layer, split seeds 0/1/2)
  cross-run     the seed-0 routing basis against the interchange basis
                das_interchange_{tag}_L{L}_das_k32_P.npz of the same layer (different
                split fraction, same training objective)
  random        the reference k/d (expected_k_over_d).

Also compares the rank-2 planes Q_C = P C across seeds.

Usage:
    uv run python scripts/das/das_seed_overlap.py
Output: <RESULTS_DIR>/artifacts/probe/das_seed_geometry.json
"""

from __future__ import annotations

import json
from itertools import combinations
from typing import Any

import numpy as np

from probe_handle.paths import RESULTS_DIR

OUT_DIR = RESULTS_DIR / "artifacts" / "probe"

# layer per tag (the layer of the multi-seed routing bundles)
LAYERS: dict[str, list[int]] = {
    "qwen25vl_base": [14],
    "qwen25vl_3b": [21],
    "osatlas": [19],
}


def principal_cos(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Cosines of principal angles between two orthonormal bases (d, k)."""
    s = np.linalg.svd(p1.T @ p2, compute_uv=False)
    return np.clip(s, 0.0, 1.0)


def pair_stats(p1: np.ndarray, p2: np.ndarray) -> dict[str, Any]:
    cos = principal_cos(p1, p2)
    ang = np.degrees(np.arccos(cos))
    return {
        "mean_cos2": float((cos**2).mean()),
        "n_axes_below_30deg": int((ang < 30.0).sum()),
        "n_axes_below_60deg": int((ang < 60.0).sum()),
        "angles_deg_q": [float(np.percentile(ang, q)) for q in (0, 25, 50, 75, 100)],
    }


def load_seed_bundles(tag: str, layer: int) -> dict[str, dict[str, np.ndarray]]:
    """All routing bundles at (tag, layer), keyed by seed label."""
    out: dict[str, dict[str, np.ndarray]] = {}
    base = OUT_DIR / f"refined_correction_{tag}_subspace_L{layer}_k32.npz"
    if base.exists():
        b = np.load(base)
        out["seed0"] = {"P": b["P"].astype(np.float64), "C": b["C"].astype(np.float64)}
    for p in sorted(OUT_DIR.glob(f"refined_correction_{tag}_subspace_L{layer}_k32_seed*.npz")):
        seed = p.stem.rsplit("_seed", 1)[-1]
        b = np.load(p)
        out[f"seed{seed}"] = {"P": b["P"].astype(np.float64), "C": b["C"].astype(np.float64)}
    return out


def main() -> None:
    report: dict[str, Any] = {}
    for tag, layers in LAYERS.items():
        for layer in layers:
            key = f"{tag}_L{layer}"
            bundles = load_seed_bundles(tag, layer)
            entry: dict[str, Any] = {"seeds_found": sorted(bundles)}
            if not bundles:
                report[key] = entry
                continue
            d = next(iter(bundles.values()))["P"].shape[0]

            # ---- seed x seed (routing bases) ------------------------------
            seed_pairs: dict[str, Any] = {}
            for (s1, b1), (s2, b2) in combinations(sorted(bundles.items()), 2):
                seed_pairs[f"{s1}x{s2}"] = pair_stats(b1["P"], b2["P"])
                qc1 = b1["P"] @ b1["C"]
                qc2 = b2["P"] @ b2["C"]
                seed_pairs[f"{s1}x{s2}"]["coordplane"] = pair_stats(qc1, qc2)
            entry["seed_pairs"] = seed_pairs

            # ---- cross-run: routing P vs interchange P --------------------
            das_p_path = OUT_DIR / f"das_interchange_{tag}_L{layer}_das_k32_P.npz"
            if das_p_path.exists() and "seed0" in bundles:
                p_inter = np.load(das_p_path)["P"].astype(np.float64)
                # the interchange P may be non-orthonormal after the cast; re-orthonormalise
                q_inter, _ = np.linalg.qr(p_inter)
                entry["cross_run_routing_x_interchange"] = pair_stats(bundles["seed0"]["P"], q_inter)

            # ---- random reference: k/d in expectation ----------------------
            k = 32
            entry["random_baseline"] = {"expected_k_over_d": k / d}
            report[key] = entry

    out_path = OUT_DIR / "das_seed_geometry.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"wrote {out_path}\n")

    for key, entry in report.items():
        print(f"=== {key} (seeds: {', '.join(entry.get('seeds_found', [])) or 'none'}) ===")
        for name, st in (entry.get("seed_pairs") or {}).items():
            print(
                f"  {name:<14} mean_cos2={st['mean_cos2']:.3f}  "
                f"axes<30deg={st['n_axes_below_30deg']}  <60deg={st['n_axes_below_60deg']}  "
                f"angle_q={[f'{a:.0f}' for a in st['angles_deg_q']]}"
            )
            cp = st["coordplane"]
            print(
                f"  {'':<14} coord-plane mean_cos2={cp['mean_cos2']:.3f}  "
                f"angle_q={[f'{a:.0f}' for a in cp['angles_deg_q']]}"
            )
        cr = entry.get("cross_run_routing_x_interchange")
        if cr:
            print(
                f"  cross-run      mean_cos2={cr['mean_cos2']:.3f}  "
                f"axes<30deg={cr['n_axes_below_30deg']}  <60deg={cr['n_axes_below_60deg']}"
            )
        rb = entry.get("random_baseline")
        if rb:
            print(f"  random         expected mean_cos2 = k/d = {rb['expected_k_over_d']:.4f}")
        print()


if __name__ == "__main__":
    main()
