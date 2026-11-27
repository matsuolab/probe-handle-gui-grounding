"""Bootstrap 95% confidence intervals from saved per-sample / per-pair records (CPU).

Resamples the records written by the collection, steering and interchange scripts
with replacement (B=10,000, seed 0) and reports percentile intervals for

  - probe-direction steering at layer VLM_GS_LAYER: hit rate overall and, for the
    cells whose unedited run is the baseline cell, conditioned on the baseline
    outcome. A cell qualifies when it has the task ids of the baseline cell and
    the same `run` block (src/probe_handle/unedited_run.py). Cells without the block
    get the overall rate only, unless VLM_GS_OWN_BASELINE_CELLS lists their specs;
  - DAS interchange: donor-match rate (success_b) of every cell, and the paired
    differences of DAS k=32 against each same-layer condition (random subspace, probe
    row space, shuffled-label DAS, PCA, k=2), resampling the shared pairs jointly; a
    difference is computed only when the two cells hold the same pairs with the same
    recipient and donor targets;
  - failure-conditional decodability at the probe-best layer.

Hits are re-derived from the stored continuous distances at the current threshold.
No GPU and no generation: the fitted components are held fixed.

Cells are keyed by their spec (layer included); a spec found in two files is an
error. Intervals of the routing cells are computed by aggregate_records.py, on the
failure labels of the collection run.

Environment: VLM_GS_TAG (default qwen25vl_base); VLM_GS_LAYER, the layer of the
steering cells and of the DAS-versus-control differences (default 19).

Usage:
    VLM_GS_TAG=qwen25vl_base VLM_GS_LAYER=14 uv run python scripts/analysis/bootstrap_ci.py
Output: <RESULTS_DIR>/artifacts/probe/bootstrap_ci_{TAG}.json
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

# --- paths / env ---
from probe_handle.paths import RESULTS_DIR
from probe_handle.unedited_run import (
    asserted_specs,
    is_own_run,
    steering_baseline,
    steering_cells,
)

OUT_DIR = RESULTS_DIR / "artifacts" / "probe"
TAG = os.environ.get("VLM_GS_TAG", "qwen25vl_base")
DAS_LAYER = int(os.environ.get("VLM_GS_LAYER", "19"))  # for the das-vs-control diffs

N_BOOT = 10000
CI_SEED = 0
GRID = 24
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID  # Euclidean, cropped frame
PROBE_ALPHA = 1.0
N_SPLITS = 5


def _f(v: Any) -> float | None:
    """JSON-safe float (NaN -> None)."""
    if v is None:
        return None
    v = float(v)
    return None if np.isnan(v) else v


def ci(fn: Callable[[np.ndarray], float], n: int) -> dict[str, float | None]:
    """Bootstrap point estimate + 95% CI of `fn` over n resampled units.

    `fn` maps a resampled index array (length n) to a scalar; it may return
    NaN when a conditioned subset is empty in a resample.
    """
    rng = np.random.default_rng(CI_SEED)
    point = fn(np.arange(n))
    boots = np.array([fn(rng.integers(0, n, n)) for _ in range(N_BOOT)])
    if np.all(np.isnan(boots)):
        return {"point": _f(point), "lo": None, "hi": None}
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"point": _f(point), "lo": _f(lo), "hi": _f(hi)}


def _rate(flags: np.ndarray) -> Callable[[np.ndarray], float]:
    """fn(idx) = mean of `flags` over the resample."""
    return lambda idx: float(flags[idx].mean())


def _cond_rate(flags: np.ndarray, mask: np.ndarray) -> Callable[[np.ndarray], float]:
    """fn(idx) = mean of `flags` over the resampled units that satisfy `mask`."""

    def fn(idx: np.ndarray) -> float:
        sel = mask[idx]
        return float(flags[idx][sel].mean()) if sel.any() else float("nan")

    return fn


def _ok_from_err(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    """Re-classify per-sample/per-pair hits at the current OK_THRESHOLD.

    The per-sample ``ok`` flags stored in the cell files reflect the threshold
    at generation time; ``ok`` is derived here from the saved continuous
    distance ``key`` (``err_gt``, ``err_gen``, ``err``, or ``to_b``).
    NaN/None distances ⇒ ok=False.
    """
    flags = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        v = r.get(key)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isnan(fv):
            continue
        flags[i] = fv <= OK_THRESHOLD
    return flags


def load_cells(
    pattern: str, drop: tuple[str, ...] = (), name_re: str | None = None
) -> list[dict[str, Any]]:
    """Load every artifact JSON matching `pattern`, skipping `drop` substrings."""
    out: list[dict[str, Any]] = []
    for p in sorted(OUT_DIR.glob(pattern)):
        if any(d in p.name for d in drop):
            continue
        if name_re is not None and not re.fullmatch(name_re, p.name):
            continue
        out.append(json.loads(p.read_text()))
    return out


# --------------------------------------------------------------------------
# probe steering — overall / FAIL-subset / OK-subset ok-rate
# --------------------------------------------------------------------------
def ci_probe_steering() -> dict[str, Any]:
    """CIs for every probe-steering cell, conditioned on the baseline outcome."""
    base = steering_baseline(OUT_DIR, TAG)
    if base is None:
        return {}
    # τ-coherent baseline_ok: derive from continuous err_gt at the current OK_THRESHOLD.
    base_ok = {
        r["task_id"]: bool(_ok_from_err([r], "err_gt")[0])
        for r in base["per_sample"]
    }

    cells = [base, *steering_cells(OUT_DIR, TAG, DAS_LAYER)]
    own = {c["spec"] for c in cells[1:] if is_own_run(base, c, asserted_specs())}
    res: dict[str, Any] = {}
    for c in cells:
        rows = c["per_sample"]
        ok = _ok_from_err(rows, "err_gt")
        n = len(rows)
        if c["spec"] in res:
            raise SystemExit(f"steering cell {c['spec']} found in two files")
        res[c["spec"]] = {
            "n": n,
            "overall_ok": ci(_rate(ok), n),
        }
        # rates conditioned on the baseline outcome need the cell's own unedited run
        if c is base or c["spec"] in own:
            is_fail = np.array([not base_ok[r["task_id"]] for r in rows])
            res[c["spec"]]["fail_ok"] = ci(_cond_rate(ok, is_fail), n)
            res[c["spec"]]["ok_retain"] = ci(_cond_rate(ok, ~is_fail), n)
    return res


# --------------------------------------------------------------------------
# DAS interchange — success_B, moved + paired differences
# --------------------------------------------------------------------------
def ci_das_interchange() -> tuple[dict[str, Any], dict[str, Any]]:
    """CIs for each interchange cell + bootstrapped das-vs-control differences."""
    # canonical cell files of this exact tag (a longer tag that starts with it is excluded)
    cells = load_cells(
        f"das_interchange_{TAG}_L*.json",
        name_re=rf"das_interchange_{re.escape(TAG)}_L\d+_(das|none|full|random|probe|pca|placebo)_k\d+\.json",
    )
    by_spec: dict[str, dict[str, Any]] = {}
    ends: dict[str, dict[Any, Any]] = {}  # pair -> (recipient target, donor target)
    res: dict[str, Any] = {}
    for c in cells:
        rows = c["per_pair"]
        # τ-coherent success_b from continuous to_b. `moved` is τ-independent
        # (donor-vs-recipient relative-distance flag) so it stays as-is.
        succ = _ok_from_err(rows, "to_b")
        moved = np.array([bool(r.get("moved", False)) for r in rows], dtype=bool)
        n = len(rows)
        if c["spec"] in res:
            raise SystemExit(f"interchange cell {c['spec']} found in two files")
        res[c["spec"]] = {
            "n": n,
            "success_b": ci(_rate(succ), n),
            "moved": ci(_rate(moved), n),
        }
        by_spec[c["spec"]] = {
            (r["a"], r["b"]): bool(succ[i]) for i, r in enumerate(rows)
        }
        ends[c["spec"]] = {
            (r["a"], r["b"]): (tuple(r["xy_a"]), tuple(r["xy_b"])) for r in rows
        }

    # paired differences — das vs each control shares the fixed (a,b) pairs.
    diffs: dict[str, Any] = {}
    dl = DAS_LAYER
    contrasts = [
        (f"L{dl} das:32 - random:32", f"{dl}:das:32", f"{dl}:random:32"),
        (f"L{dl} das:32 - probe:2", f"{dl}:das:32", f"{dl}:probe:2"),
        (f"L{dl} das:32 - placebo:32", f"{dl}:das:32", f"{dl}:placebo:32"),
        (f"L{dl} das:32 - pca:32", f"{dl}:das:32", f"{dl}:pca:32"),
        (f"L{dl} das:32 - das:2", f"{dl}:das:32", f"{dl}:das:2"),
    ]
    for label, sa, sb in contrasts:
        if sa not in by_spec or sb not in by_spec:
            continue
        if ends[sa] != ends[sb]:
            print(f"skipped {label}: the two cells do not hold the same pairs", flush=True)
            continue
        keys = sorted(set(by_spec[sa]) & set(by_spec[sb]))
        if not keys:
            continue
        va = np.array([by_spec[sa][k] for k in keys], dtype=float)
        vb = np.array([by_spec[sb][k] for k in keys], dtype=float)
        diffs[label] = ci(
            lambda idx, va=va, vb=vb: float(va[idx].mean() - vb[idx].mean()),
            len(keys),
        )
    return res, diffs


# --------------------------------------------------------------------------
# failure-conditional decodability at the probe-best layer
# --------------------------------------------------------------------------
def _oof_probe_ok(h_layer: np.ndarray, y: np.ndarray) -> np.ndarray:
    """5-fold OOF ridge readout -> per-sample within-threshold flag."""
    pred = np.zeros_like(y)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    for tr, te in kf.split(h_layer):
        pred[te] = Ridge(alpha=PROBE_ALPHA).fit(h_layer[tr], y[tr]).predict(h_layer[te])
    pred = np.clip(pred, 0.0, 1.0)
    return np.sqrt(((pred - y) ** 2).sum(axis=1)) <= OK_THRESHOLD


def ci_decodability() -> dict[str, Any]:
    """CI for the failure-conditional probe-ok rate at the best layer."""
    # collection files are named ..._{crop}_n{N}; the centered-crop set is used.
    js = sorted(OUT_DIR.glob(f"failure_conditional_probe_{TAG}_centered_n*.json"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    npzs = sorted(OUT_DIR.glob(f"failure_conditional_probe_{TAG}_centered_n*.npz"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    if not js or not npzs:
        return {}
    best_layer = json.loads(js[-1].read_text())["summary"]["best_layer"]
    d = np.load(npzs[-1], allow_pickle=True)
    rows = [dict(r) for r in d["rows"]]
    h_arr = d["H"].astype(np.float64)
    y = np.array([[float(v) for v in r["xy_true"]] for r in rows])
    # τ-coherent gen_fail from continuous err_gen (the per-sample ``ok`` in the
    # npz row is frozen at generation-time τ).
    gen_fail = ~_ok_from_err(rows, "err_gen")
    probe_ok = _oof_probe_ok(h_arr[:, best_layer, :], y)
    n = len(rows)
    return {
        "best_layer": int(best_layer),
        "n_fail": int(gen_fail.sum()),
        "fail_probe_ok": ci(_cond_rate(probe_ok, gen_fail), n),
        "overall_probe_ok": ci(_rate(probe_ok), n),
    }


# --------------------------------------------------------------------------
def _fmt(c: dict[str, float | None] | None) -> str:
    """Render a CI dict as 'point [lo, hi]'."""
    if not c or c.get("point") is None:
        return "-"
    lo = "?" if c["lo"] is None else f"{c['lo']:.3f}"
    hi = "?" if c["hi"] is None else f"{c['hi']:.3f}"
    return f"{c['point']:.3f} [{lo}, {hi}]"


def main() -> None:
    """Bootstrap every rate, write JSON, print CI tables."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    steering = ci_probe_steering()
    das, das_diffs = ci_das_interchange()
    decod = ci_decodability()

    summary = {
        "tag": TAG,
        "n_boot": N_BOOT,
        "probe_steering": steering,
        "das_interchange": das,
        "das_interchange_diffs": das_diffs,
        "decodability": decod,
    }
    if asserted_specs():  # pairings declared by the user, not read from the records
        summary["own_baseline_asserted_for"] = sorted(
            s for s in asserted_specs() if "fail_ok" in steering.get(s, {})
        )
    out_path = OUT_DIR / f"bootstrap_ci_{TAG}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_path}  (B={N_BOOT})\n", flush=True)

    if decod:
        print("=== failure-conditional decodability ===")
        print(
            f"  L{decod['best_layer']}  fail probe-ok  "
            f"{_fmt(decod['fail_probe_ok'])}   (n_fail={decod['n_fail']})"
        )

    if steering:
        print("\n=== probe steering: overall / FAIL / OK ok-rate ===")
        for spec, v in steering.items():
            print(
                f"  {spec:<20} overall={_fmt(v['overall_ok'])}  "
                f"FAIL={_fmt(v.get('fail_ok'))}  OK={_fmt(v.get('ok_retain'))}"
            )

    if das:
        print("\n=== DAS interchange: success_B ===")
        for spec, v in sorted(das.items()):
            print(f"  {spec:<20} success_B={_fmt(v['success_b'])}")
        print("\n--- paired differences (share the fixed interchange pairs) ---")
        for label, v in das_diffs.items():
            print(f"  {label:<26} {_fmt(v)}")

    print("\n(point [lo, hi] = estimate with a 95% bootstrap CI.)")


if __name__ == "__main__":
    main()
