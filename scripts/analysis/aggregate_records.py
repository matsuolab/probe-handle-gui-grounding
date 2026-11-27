"""CPU statistics on saved records (no model, no GPU).

Every number is recomputed from the files written by the other scripts (collection
npz/json, interchange cells, routing bundles and cells, erasure cells, sampling and
margin cells, pre-emission states, greedy and beam files) under one failure
definition (the "canonical" failures):

    fail  <=>  not parsed, or err_gen is NaN/None, or err_gen > 3/24.

Sections (prefixes of the keys of the output json):

  A  decodability controls   constant-location priors against the out-of-fold probe
                             at the handle layer: the per-fold best constant point
                             on a 51x51 grid, re-tuned for every radius in
                             {3, 2, 1}/24, tuned on all training-fold samples and on
                             the training-fold failures only (the failure-tuned
                             prior); a mean-target predictor; the launcher and
                             non-launcher strata.
  B  interchange re-scoring  donor-match at {3, 2, 1}/24 on all pairs and on
                             well-separated pairs (targets more than 6/24 apart);
                             for failing donors, whether the patched click lands on
                             the donor's target or on the donor's emitted click, and
                             the donor-permutation reference (200 permutations,
                             overall and inside the launcher / non-launcher strata).
                             Eligibility is fixed by the donor alone, so every
                             condition shares one denominator; an unparsed patched
                             output counts as "neither". Intervals resample donors.
  D  routing ladder          held-out repair at {3, 2, 1}/24 (seed 0), and the
                             per-seed ladder split by launcher column, with the
                             constant-point comparator tuned on the failures of the
                             routing training half.
  E  output distribution     any-of-8 sampling hits and sequence log-probability
                             margins on the canonical failures.
  F  erasure on unseen       erasure hit rates restricted to the samples outside the
                             split on which the erased DAS basis was fitted.
                             `baseline` is the erasure script's own baseline cell;
                             `baseline_matched` is the saved unedited generation
                             whose clicks agree most often with the erasure cells.
  I  coord-PE controls       the control cells of scripts/routing/routing_controls.py
                             on the held-out canonical failures of every seed:
                             rates, paired differences to the handle coord-PE write,
                             to no edit and to probe-coord with the probe fitted
                             inside the training half, run-time edit norms, and
                             the three random bases pooled (count and rate; no
                             interval, since the pooled cells repeat each task).
  J  OS-Atlas protocols      (OS-Atlas only) every routing cell under the
                             bounding-box protocol (`_bbox` files) and under the
                             point protocol, held-out and all-sample rates, and the
                             launcher split of the bounding-box cells.
  P  pre-emission decoders   target and emitted-coordinate ridge decoders fitted on
                             the routing training half (seed 0) and scored on the
                             held-out parsed failures of the rerun written by
                             scripts/collection/collect_preemission_states.py, on
                             the pre-x, pre-y and digit-averaged states, against
                             constant priors tuned on the training half's failures.
  Q  decoding variants       greedy decoding with / without the repetition
                             penalty and beam search (files of
                             scripts/decoding/greedy_beam_search.py): top-beam and
                             any-beam rates on the canonical failures and overall,
                             paired differences to greedy, first-token digit
                             distributions.
  ssp                        ScreenSpot-Pro: crop-centring rate and out-of-fold
                             constant priors from the collection json.

The interchange basis (70/30 split) and the routing basis (50/50 split) are
different fits; the margin of section E compares two canonical coordinate strings.

Inputs are read from <RESULTS_DIR>/artifacts/probe/. Required: the collection
json and npz and the seed-0 routing bundle of the three Qwen-lineage tags, and the
collection json of molmo2_base; cells whose files are missing are skipped. The npz of
a collection is read under the stem of its json (`MODELS`).

Usage:
    uv run python scripts/analysis/aggregate_records.py
Output:
    <RESULTS_DIR>/artifacts/probe/aggregate_records.json + stdout tables.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from probe_handle.paths import RESULTS_DIR

ART = RESULTS_DIR / "artifacts" / "probe"
GRID = 24
TAU = 3 / GRID
TAUS = (3, 2, 1)  # numerators over GRID
BOOT_B = 10_000
CONST_GRID = np.linspace(0.0, 1.0, 51)
LAUNCHER_X = 0.10  # Ubuntu launcher column, crop coordinates

# tag -> (collection stem, handle layer, readout layer, routing cell suffix)
MODELS: dict[str, tuple[str, int, int, str]] = {
    "qwen25vl_base": ("failure_conditional_probe_qwen25vl_base_centered_n978", 14, 25, "_L14"),
    "qwen25vl_3b": ("failure_conditional_probe_qwen25vl_3b_centered_n1000", 21, 25, "_L21"),
    "osatlas": ("failure_conditional_probe_osatlas_centered_n1000", 19, 18, ""),
}
# interchange-only streams (only the collection json is needed)
EXTRA_INTERCHANGE = {"molmo2_base": ("failure_conditional_probe_molmo2_base_centered_n1000", 19)}


def is_hit(err: float | None, tau: float = TAU) -> bool:
    return err is not None and not (isinstance(err, float) and math.isnan(err)) and err <= tau


def boot_ci(values: np.ndarray) -> list[float]:
    """Percentile 95% CI of a rate (B=10,000, seed 0)."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(v), size=(BOOT_B, len(v)))
    means = v[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def rate(values: np.ndarray) -> dict[str, Any]:
    v = np.asarray(values, dtype=bool)
    r = round(float(v.mean()), 4) if len(v) else None
    return {"rate": r, "k": int(v.sum()), "n": len(v), "ci95": boot_ci(v)}


def rate_clustered(values: np.ndarray, clusters: np.ndarray) -> dict[str, Any]:
    """Rate with a 95% CI that resamples clusters (donors), not pairs."""
    v = np.asarray(values, dtype=np.float64)
    ids = np.unique(clusters)
    if len(v) == 0:
        return {"rate": None, "k": 0, "n": 0, "n_clusters": 0, "ci95": [float("nan")] * 2}
    sums = np.array([v[clusters == c].sum() for c in ids])
    cnts = np.array([(clusters == c).sum() for c in ids], dtype=np.float64)
    draw = np.random.default_rng(0).integers(0, len(ids), size=(BOOT_B, len(ids)))
    means = sums[draw].sum(axis=1) / cnts[draw].sum(axis=1)
    ci = [round(float(np.percentile(means, q)), 4) for q in (2.5, 97.5)]
    r = round(float(v.mean()), 4)
    return {"rate": r, "k": int(v.sum()), "n": len(v), "n_clusters": len(ids), "ci95": ci}


def paired_diff(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Mean of a - b over the same samples, with a paired percentile bootstrap CI."""
    d = a.astype(np.float64) - b.astype(np.float64)
    idx = np.random.default_rng(0).integers(0, len(d), size=(BOOT_B, len(d)))
    means = d[idx].mean(axis=1)
    ci = [round(float(np.percentile(means, q)), 6) for q in (2.5, 97.5)]
    return {"diff": round(float(d.mean()), 6), "k_a": int(a.sum()), "k_b": int(b.sum()), "ci95": ci}


def load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def load_collection(stem: str) -> list[dict[str, Any]]:
    d = load_json(ART / f"{stem}.json")
    if d is None:
        raise SystemExit(f"missing collection json {stem}")
    return d["per_sample"]


def fail_mask(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array([not (bool(r.get("gen_parsed")) and is_hit(r.get("err_gen"))) for r in rows])


def oof_ridge(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """5-fold OOF ridge (the collection script's protocol: shuffle, random_state=42, clip to [0,1])."""
    pred = np.zeros_like(y)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(x):
        pred[te] = Ridge(alpha=1.0).fit(x[tr], y[tr]).predict(x[te])
    return np.clip(pred, 0.0, 1.0)


def dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(((a - b) ** 2).sum(axis=1))


def best_constant(y: np.ndarray, tau: float = TAU) -> np.ndarray:
    """Grid point maximising hit@tau on y."""
    best, arg = -1.0, np.zeros(2)
    for gx in CONST_GRID:
        for gy in CONST_GRID:
            h = float((dist(y, np.array([gx, gy])) <= tau).mean())
            if h > best:
                best, arg = h, np.array([gx, gy])
    return arg


# --------------------------------------------------------------------------
# A. decodability controls
# --------------------------------------------------------------------------
def decodability_controls(h: np.ndarray, y: np.ndarray, fail: np.ndarray) -> dict[str, Any]:
    pred = oof_ridge(h, y)
    mean_b = np.zeros_like(y)
    mode_b = {k: np.zeros_like(y) for k in TAUS}  # the constant is re-tuned for every radius
    mode_f = {k: np.zeros_like(y) for k in TAUS}  # ... and tuned on training-fold failures only
    launcher = y[:, 0] < LAUNCHER_X
    strata = (("launcher", launcher), ("non_launcher", ~launcher))
    # ... and tuned on the training fold's failures of the same stratum (tau = TAU)
    mode_fs = {name: np.zeros_like(y) for name, _ in strata}
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(h):
        mean_b[te] = y[tr].mean(axis=0)
        for k in TAUS:
            mode_b[k][te] = best_constant(y[tr], k / GRID)
            mode_f[k][te] = best_constant(y[tr][fail[tr]], k / GRID)
        for name, m in strata:
            mode_fs[name][te] = best_constant(y[tr][fail[tr] & m[tr]], TAU)
    e_probe, e_mean = dist(pred, y), dist(mean_b, y)
    e_mode = dist(mode_b[TAUS[0]], y)
    out: dict[str, Any] = {
        "frac_target_in_launcher_col": {
            "all": round(float(launcher.mean()), 4),
            "fail": round(float(launcher[fail].mean()), 4),
        },
        "frac_target_at_crop_center_x": round(float((np.abs(y[:, 0] - 0.5) < 0.005).mean()), 4),
        "probe_err_median_fail": round(float(np.median(e_probe[fail])), 4),
    }
    for k in TAUS:
        t = k / GRID
        out[f"fail@{k}/{GRID}"] = {
            "probe": rate(e_probe[fail] <= t),
            "best_constant_prior": rate(dist(mode_b[k], y)[fail] <= t),
            "best_constant_prior_failure_tuned": rate(dist(mode_f[k], y)[fail] <= t),
            "probe_minus_failure_tuned_prior": paired_diff(
                e_probe[fail] <= t, dist(mode_f[k], y)[fail] <= t
            ),
            "mean_target_prior": rate(e_mean[fail] <= t),
        }
    prior_miss = fail & (e_mode > TAU)
    out["prior_miss_failures"] = {"probe": rate(e_probe[prior_miss] <= TAU)}
    for name, m in strata:
        mf = fail & m
        e_fs = dist(mode_fs[name], y)
        out[f"stratum_{name}"] = {
            "probe": rate(e_probe[mf] <= TAU),
            "best_constant_prior": rate(e_mode[mf] <= TAU),  # all-sample constant, in stratum
            "best_constant_prior_stratum_failure_tuned": rate(e_fs[mf] <= TAU),
            "probe_minus_stratum_failure_tuned_prior": paired_diff(
                e_probe[mf] <= TAU, e_fs[mf] <= TAU
            ),
        }
    return out


# --------------------------------------------------------------------------
# B. interchange re-scoring
# --------------------------------------------------------------------------
def interchange_rescoring(tag: str, layer: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    xy_true = [r["xy_true"] for r in rows]
    emit = [r["gen_parsed"] for r in rows]
    fail = fail_mask(rows)
    out: dict[str, Any] = {}
    for cond in (
        "das_k32",
        "das_k2",
        "probe_k2",
        "random_k32",
        "pca_k32",
        "placebo_k32",
        "none_k0",
    ):
        d = load_json(ART / f"das_interchange_{tag}_L{layer}_{cond}.json")
        if d is None:
            continue
        pairs = d["per_pair"]
        for p in pairs:  # index alignment between the interchange pairs and the collection rows
            b = xy_true[p["b"]]
            assert math.hypot(p["xy_b"][0] - b[0], p["xy_b"][1] - b[1]) < 1e-6
        to_b = np.array(
            [p["to_b"] if p["parsed"] and p["to_b"] is not None else np.inf for p in pairs],
            dtype=np.float64,
        )
        sep = np.array([math.hypot(*(np.array(p["xy_a"]) - np.array(p["xy_b"]))) for p in pairs])
        far = sep > 2 * TAU
        cell: dict[str, Any] = {"to_b_median": round(float(np.median(to_b[np.isfinite(to_b)])), 4)}
        for k in TAUS:
            cell[f"donor_match@{k}/{GRID}"] = {
                "all_pairs": rate(to_b <= k / GRID),
                "far_pairs": rate(to_b[far] <= k / GRID),
            }
        # Failing donors: does the patched click land on the donor's target or on its error?
        # Eligibility depends on the donor only (failed, emitted coordinate parseable), so all
        # conditions share one denominator; an unparsed patched output counts as "neither".
        ok_donor = []
        recs: list[tuple[int, bool, bool, bool, bool, bool]] = []
        clicks: list[list[float]] = []  # patched click per eligible pair (NaN when unparsed)
        for p, is_far in zip(pairs, far, strict=True):
            b = p["b"]
            if not fail[b]:
                ok_donor.append(bool(p["parsed"]) and is_hit(p["to_b"]))
                continue
            if emit[b] is None:
                continue
            parsed = bool(p["parsed"]) and p["gen"] is not None
            g = np.array(p["gen"]) if parsed else None
            on_t = parsed and math.hypot(*(g - np.array(xy_true[b]))) <= TAU
            on_e = parsed and math.hypot(*(g - np.array(emit[b]))) <= TAU
            recs.append((b, parsed, on_t, on_e, bool(is_far), xy_true[b][0] >= LAUNCHER_X))
            clicks.append(list(p["gen"]) if parsed else [np.nan, np.nan])
        cell["success_donors_land_on_donor"] = rate(np.array(ok_donor))
        # Donor-label permutation: score each patched click against the target of a DIFFERENT
        # failing donor.
        click_arr = np.array(clicks, dtype=np.float64).reshape(-1, 2)
        donor_xy = np.array([xy_true[rec[0]] for rec in recs], dtype=np.float64).reshape(-1, 2)
        donor_id = np.array([rec[0] for rec in recs], dtype=np.int64)
        perm_rng = np.random.default_rng(0)
        perm_hits = []
        for _ in range(200):
            perm = perm_rng.permutation(len(donor_xy))
            moved = donor_id[perm] != donor_id  # skip draws that map a donor to itself
            perm_hits.append(float((dist(click_arr, donor_xy[perm])[moved] <= TAU).mean()))
        cell["failing_donors_true_vs_permuted_target"] = {
            "true_donor_target": round(float((dist(click_arr, donor_xy) <= TAU).mean()), 4),
            "permuted_donor_target": round(float(np.mean(perm_hits)), 4),
        }
        r = np.array(recs, dtype=np.int64).reshape(-1, 6)
        donor, parsed_ok, on_t, on_e = r[:, 0], r[:, 1] > 0, r[:, 2] > 0, r[:, 3] > 0
        # The same permutation inside each stratum.
        by_stratum: dict[str, Any] = {}
        for name, m in (("launcher_donors", r[:, 5] == 0), ("non_launcher_donors", r[:, 5] > 0)):
            if m.sum() < 2:
                continue
            c_s, d_s, id_s = click_arr[m], donor_xy[m], donor_id[m]
            hits_s = []
            for _ in range(200):
                perm = perm_rng.permutation(len(d_s))
                moved = id_s[perm] != id_s  # another donor (it may share the coordinate)
                hits_s.append(float((dist(c_s, d_s[perm])[moved] <= TAU).mean()))
            by_stratum[name] = {
                "n_pairs": int(m.sum()),
                "n_donors": len(np.unique(donor[m])),
                "true_donor_target": round(float((dist(c_s, d_s) <= TAU).mean()), 4),
                "permuted_within_stratum": round(float(np.mean(hits_s)), 4),
            }
        cell["failing_donors_true_vs_permuted_target_by_stratum"] = by_stratum
        subsets = {"all": np.ones(len(r), dtype=bool), "far_pairs": r[:, 4] > 0}
        subsets["non_launcher_donors"] = r[:, 5] > 0
        cell["failing_donors"] = {
            name: {
                "target_only": rate_clustered((on_t & ~on_e)[m], donor[m]),
                "emitted_only": rate_clustered((on_e & ~on_t)[m], donor[m]),
                "both": round(float((on_t & on_e)[m].mean()), 4),
                "patched_parse_rate": round(float(parsed_ok[m].mean()), 4),
            }
            for name, m in subsets.items()
        }
        out[cond] = cell
    return out


# --------------------------------------------------------------------------
# decoder verdict helper (used by section P)
# --------------------------------------------------------------------------
def _verdict(pred: np.ndarray, y: np.ndarray, y_emit: np.ndarray, m: np.ndarray) -> dict[str, Any]:
    on_t = dist(pred, y)[m] <= TAU
    on_e = dist(pred, y_emit)[m] <= TAU
    return {
        "emitted_only": round(float((on_e & ~on_t).mean()), 4),
        "target_only": round(float((on_t & ~on_e).mean()), 4),
        "both": round(float((on_t & on_e).mean()), 4),
        "neither": round(float((~on_t & ~on_e).mean()), 4),
    }


# --------------------------------------------------------------------------
# D. routing ladder at stricter radii (canonical held-out failures, seed 0)
# --------------------------------------------------------------------------
LADDER = (
    ("nonoracle_correction", "baseline"),
    ("routing_controls", "routedrand"),
    ("nonoracle_correction", "probecoord"),
    ("nonoracle_correction", "oracle"),
    ("nonoracle_correction", "directhidden"),
    ("routing_controls", "oraclepe"),
)


def ladder_strict(tag: str, suffix: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    fail_ids = {r["task_id"] for r, f in zip(rows, fail_mask(rows), strict=True) if f}
    out: dict[str, Any] = {}
    for prefix, spec in LADDER:
        d = load_json(ART / f"{prefix}_{tag}_{spec}{suffix}.json")
        if d is None:
            continue
        held = [r for r in d["per_sample"] if r["task_id"] in fail_ids and not r["in_train_split"]]
        out[spec] = {
            f"corr@{k}/{GRID}": rate(np.array([is_hit(r.get("err"), k / GRID) for r in held]))
            for k in TAUS
        }
    return out


LAUNCHER_CELLS = (
    *LADDER,
    ("routing_controls", "probepe"),
    ("routing_controls", "randpe"),
    ("routing_controls", "constpefail"),
    ("routing_controls", "shufpe"),
    ("routing_controls", "oraclepe_rt"),
)


def ladder_by_launcher(tag: str, suffix: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Held-out ladder split by whether the target lies in the launcher column, per seed.

    `prior_failure_tuned` scores, per radius, the constant point chosen on the train
    half's canonical failures (of the stratum, or of all failures) on the stratum's
    held-out canonical failures; `minus_stratum_prior_by_tau` is each cell's paired
    difference against it. Rates are within stratum ("all" = no split); `minus_baseline_*`
    are paired differences within the stratum. `clicks_in_launcher_col` counts parsed
    clicks with x < LAUNCHER_X among the stratum's held-out samples (unparsed generations
    stay in the denominator).
    """
    xy = {r["task_id"]: np.array(r["xy_true"], dtype=np.float64) for r in rows}
    fail_ids = {r["task_id"] for r, f in zip(rows, fail_mask(rows), strict=True) if f}
    out: dict[str, Any] = {}
    for seed in (0, 1, 2):
        sfx = suffix + ("" if seed == 0 else f"_seed{seed}")
        cells = {
            spec: d["per_sample"]
            for prefix, spec in LAUNCHER_CELLS
            if (d := load_json(ART / f"{prefix}_{tag}_{spec}{sfx}.json")) is not None
        }
        if "baseline" not in cells:
            continue
        ids_all = [r["task_id"] for r in cells["baseline"]]
        assert len(set(ids_all)) == len(ids_all), (tag, seed)
        train = {r["task_id"] for r in cells["baseline"] if r["in_train_split"]}
        held = [t for t in ids_all if t not in train]
        fail = np.array([t in fail_ids for t in held])
        launcher = np.array([xy[t][0] < LAUNCHER_X for t in held])
        strata = (
            ("all", np.ones(len(held), dtype=bool)),
            ("launcher", launcher),
            ("non_launcher", ~launcher),
        )
        y_held = np.array([xy[t] for t in held])
        y_tr = np.array([xy[t] for t in ids_all if t in train and t in fail_ids])
        tr_masks = {
            "all": np.ones(len(y_tr), dtype=bool),
            "launcher": y_tr[:, 0] < LAUNCHER_X,
            "non_launcher": y_tr[:, 0] >= LAUNCHER_X,
        }
        res: dict[str, Any] = {
            "frac_launcher_train_half": round(
                float(np.mean([xy[t][0] < LAUNCHER_X for t in train])), 4
            ),
            "prior_failure_tuned": {},
        }
        prior_hit: dict[tuple[str, int], np.ndarray] = {}  # held-out x (stratum, radius)
        for name, _ in strata:
            res["prior_failure_tuned"][name] = {}
            for k in TAUS:
                c_s = best_constant(y_tr[tr_masks[name]], k / GRID)
                prior_hit[name, k] = dist(y_held, c_s) <= k / GRID
        for name, m in strata:
            for k in TAUS:
                c_a = best_constant(y_tr, k / GRID)
                res["prior_failure_tuned"][name][f"{k}/{GRID}"] = {
                    "tuned_on_stratum": rate(prior_hit[name, k][fail & m]),
                    "tuned_on_all_failures": rate((dist(y_held, c_a) <= k / GRID)[fail & m]),
                }
        base = np.array(
            [is_hit(r.get("err")) for r in cells["baseline"] if r["task_id"] not in train]
        )
        for spec, per in cells.items():
            by_id = {r["task_id"]: r for r in per}
            assert set(by_id) == set(ids_all), (tag, seed, spec)  # same samples as baseline
            assert {t for t, r in by_id.items() if r["in_train_split"]} == train, (tag, seed, spec)
            rs = [by_id[t] for t in held]
            hit = np.array([is_hit(r.get("err")) for r in rs])
            hit_k = {k: np.array([is_hit(r.get("err"), k / GRID) for r in rs]) for k in TAUS}
            click_l = np.array([bool(r.get("gen")) and r["gen"][0] < LAUNCHER_X for r in rs])
            res[spec] = {}
            for name, m in strata:
                sel = fail & m
                cell = {
                    "corr_heldout_fail": rate(hit[sel]),
                    "corr_heldout_fail_by_tau": {f"{k}/{GRID}": rate(hit_k[k][sel]) for k in TAUS},
                    "minus_stratum_prior_by_tau": {
                        f"{k}/{GRID}": paired_diff(hit_k[k][sel], prior_hit[name, k][sel])
                        for k in TAUS
                    },
                    "retained_heldout_ok": rate(hit[~fail & m]),
                    "overall_heldout": rate(hit[m]),
                    "clicks_in_launcher_col": rate(click_l[m]),
                }
                if spec != "baseline":
                    cell["minus_baseline_heldout_fail"] = paired_diff(hit[sel], base[sel])
                    cell["minus_baseline_overall_heldout"] = paired_diff(hit[m], base[m])
                res[spec][name] = cell
        out[f"seed{seed}"] = res
    return out


# --------------------------------------------------------------------------
# E. output distribution on canonical failures
# --------------------------------------------------------------------------
def output_distribution(tag: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    xy = {r["task_id"]: np.array(r["xy_true"]) for r in rows}
    fail_ids = {r["task_id"] for r, f in zip(rows, fail_mask(rows), strict=True) if f}
    out: dict[str, Any] = {}
    bo = load_json(ART / f"behavioral_triangulation_{tag}_bestofn.json")
    if bo is not None:
        frac = []
        for r in bo["per_sample"]:
            if r["task_id"] not in fail_ids:
                continue
            hits = [
                math.hypot(*(np.array(s) - xy[r["task_id"]])) <= TAU
                for s in r["samples"]
                if s is not None
            ]
            frac.append(sum(hits) / bo["n_samples"])
        f = np.array(frac)
        out["bestof8"] = {
            "any_hit": rate(f > 0),
            "mean_mass_in_hit_region": round(float(f.mean()), 4),
            "frac_zero_hits": round(float((f == 0).mean()), 4),
        }
    mg = load_json(ART / f"behavioral_triangulation_{tag}_margin.json")
    if mg is not None:
        m = np.array(
            [
                r["margin"]
                for r in mg["per_sample"]
                if r["task_id"] in fail_ids and r.get("margin") is not None
            ]
        )
        out["margin"] = {
            "n": len(m),
            "compares": "canonical GT string vs canonical emitted-coordinate string (coord_str)",
            "emitted_string_is_greedy_output": tag != "osatlas",  # bbox: zero-area canonical box
            "median_nats": round(float(np.median(m)), 3),
            "frac_gt_string_more_likely": round(float((m > 0).mean()), 4),
            "frac_within_1_nat": round(float((m > -1).mean()), 4),
        }
    return out


# --------------------------------------------------------------------------
# F. erasure restricted to samples the DAS basis never saw
# --------------------------------------------------------------------------

def _click(v: Any) -> tuple[float, ...] | None:
    return tuple(round(float(x), 6) for x in v) if v else None


def matched_unedited_run(
    tag: str, layer: int, rows: list[dict[str, Any]]
) -> tuple[str, dict[str, bool], dict[str, float]] | None:
    """The saved unedited generation whose clicks agree most often with the erasure cells.

    Candidates: the baseline cell of the steering script, the baseline cell of the
    erasure script, and the collection run. The one whose clicks agree most often with
    the erasure cells is taken. Returns
    (name, {task_id: hit}, {candidate: click agreement}).
    """
    runs: dict[str, dict[str, tuple[Any, bool]]] = {}
    for name, stem in (
        ("steering baseline cell", f"probe_steering_{tag}_baseline"),
        ("erasure baseline cell", f"amnesic_probing_{tag}_baseline"),
    ):
        d = load_json(ART / f"{stem}.json")
        if d is not None:
            runs[name] = {
                r["task_id"]: (_click(r.get("gen_parsed")), is_hit(r.get("err_gt")))
                for r in d["per_sample"]
            }
    runs["collection run"] = {
        r["task_id"]: (
            _click(r.get("gen_parsed")),
            bool(r.get("gen_parsed")) and is_hit(r.get("err_gen")),
        )
        for r in rows
    }
    cells = {
        cond: d["per_sample"]
        for cond in ("amnesic", "rand2", "dasamnesic", "dasrank2", "dasrand32")
        if (d := load_json(ART / f"amnesic_probing_{tag}_L{layer}_{cond}.json")) is not None
    }
    if not cells:
        return None
    group = {k: v for k, v in cells.items() if k in ("amnesic", "rand2")} or cells
    agree: dict[str, float] = {}
    for name, run in runs.items():
        same = [
            _click(r.get("gen_parsed")) == run[r["task_id"]][0]
            for per in group.values()
            for r in per
            if r["task_id"] in run
        ]
        agree[name] = round(float(np.mean(same)), 4) if same else 0.0
    best = max(agree, key=lambda n: agree[n])
    return best, {t: hit for t, (_, hit) in runs[best].items()}, agree


def erasure_unseen(tag: str, layer: int, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    pos = {r["task_id"]: i for i, r in enumerate(rows)}
    perm = np.random.default_rng(0).permutation(n)
    unseen = {  # k=32 basis: routing bundle (50/50); k=2 basis: interchange cell (70/30)
        "dasamnesic": set(perm[: round(n * 0.5)].tolist()),
        "dasrank2": set(perm[: round(n * 0.3)].tolist()),
    }
    out: dict[str, Any] = {}
    for cond in ("baseline", f"L{layer}_dasamnesic", f"L{layer}_dasrank2", f"L{layer}_amnesic"):
        d = load_json(ART / f"amnesic_probing_{tag}_{cond}.json")
        if d is None:
            continue
        hits = np.array([is_hit(r.get("err_gt")) for r in d["per_sample"]])
        idx = [pos[r["task_id"]] for r in d["per_sample"]]
        cell = {"all": rate(hits)}
        for key, keep in unseen.items():
            cell[f"unseen_by_{key}_basis"] = rate(hits[[i in keep for i in idx]])
        out[cond] = cell
    matched = matched_unedited_run(tag, layer, rows)
    if matched is not None:
        name, hit_by_id, agree = matched
        ids = [r["task_id"] for r in rows if r["task_id"] in hit_by_id]
        hits = np.array([hit_by_id[t] for t in ids])
        cell = {"run": name, "click_agreement": agree, "all": rate(hits)}
        for key, keep in unseen.items():
            cell[f"unseen_by_{key}_basis"] = rate(hits[[pos[t] in keep for t in ids]])
        out["baseline_matched"] = cell
    return out


# --------------------------------------------------------------------------
# I. coord-PE control cells (routing_controls.py) on held-out canonical failures
# --------------------------------------------------------------------------
CONTROL_CELLS = (
    ("nonoracle_correction", "baseline"),
    ("routing_controls", "routedrand"),
    ("routing_controls", "randpe"),
    ("routing_controls", "randpe_b1"),
    ("routing_controls", "randpe_b2"),
    ("routing_controls", "randpenm"),
    ("routing_controls", "randpenm_b1"),
    ("routing_controls", "randpenm_b2"),
    ("routing_controls", "pcape"),
    ("routing_controls", "pcapenm"),
    ("routing_controls", "oraclepe"),
    ("routing_controls", "oraclepe_rt"),
    ("routing_controls", "oraclepenm"),
    ("nonoracle_correction", "probecoord"),
    ("routing_controls", "probecoordot"),
    ("routing_controls", "probepe"),
    ("nonoracle_correction", "directhidden"),
    ("routing_controls", "constpe"),
    ("routing_controls", "constpefail"),
    ("routing_controls", "shufpe"),
)


def coordpe_controls(tag: str, suffix: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    fail_ids = {r["task_id"] for r, f in zip(rows, fail_mask(rows), strict=True) if f}
    out: dict[str, Any] = {}
    for seed in (0, 1, 2):
        sfx = suffix + ("" if seed == 0 else f"_seed{seed}")
        cells = {
            spec: d
            for prefix, spec in CONTROL_CELLS
            if (d := load_json(ART / f"{prefix}_{tag}_{spec}{sfx}.json")) is not None
        }
        if not any(spec.startswith(("randpe", "probepe")) for spec in cells):
            continue
        # one held-out set per seed: task ids outside the train split, in canonical order
        ref = next(iter(cells.values()))["per_sample"]
        held = [r["task_id"] for r in ref if not r["in_train_split"]]
        held_fail = np.array([t in fail_ids for t in held])
        hits: dict[str, np.ndarray] = {}
        res: dict[str, Any] = {"n_heldout": len(held), "n_heldout_fail": int(held_fail.sum())}
        for spec, d in cells.items():
            by_id = {r["task_id"]: r for r in d["per_sample"]}
            assert all(not by_id[t]["in_train_split"] for t in held), (tag, seed, spec)
            hit = np.array([is_hit(by_id[t].get("err")) for t in held])
            hits[spec] = hit
            sel = [by_id[t] for t, f in zip(held, held_fail, strict=True) if f]
            res[spec] = {
                "corr_heldout_fail": rate(hit[held_fail]),
                "retained_heldout_ok": rate(hit[~held_fail]),
                "overall_heldout": rate(hit),
                "parse_rate_heldout_fail": round(float(np.mean([r["parsed"] for r in sel])), 4),
            }
            if sel and "edit_norm" in sel[0]:
                norms = {
                    "applied_first_step": [r["edit_norm"][0] for r in sel],
                    "applied_per_step_mean": [float(np.mean(r["edit_norm"])) for r in sel],
                    "applied_cumulative": [float(np.sum(r["edit_norm"])) for r in sel],
                    "state_first_step": [r["h_norm"][0] for r in sel],
                    "n_gen_tokens": [r["n_gen_tokens"] for r in sel],
                }
                for key in ("edit_norm_natural", "edit_norm_reference"):
                    if key in sel[0]:
                        norms[f"{key[10:]}_first_step"] = [r[key][0] for r in sel]
                res[spec]["median_heldout_fail"] = {
                    k: round(float(np.median(v)), 3) for k, v in norms.items()
                }
        # oraclepe_rt is the DAS coord-PE arm re-run in the control cells' environment
        for base in ("oraclepe", "oraclepe_rt", "baseline", "directhidden", "probecoordot"):
            if base in hits:
                for spec in cells:
                    if spec != base:
                        res[spec][f"minus_{base}_heldout_fail"] = paired_diff(
                            hits[spec][held_fail], hits[base][held_fail]
                        )
                        if base in ("baseline", "directhidden"):
                            res[spec][f"minus_{base}_overall_heldout"] = paired_diff(
                                hits[spec], hits[base]
                            )
        # the three random bases pooled: cells x bases, not independent tasks
        for fam in ("randpe", "randpenm"):
            trio = [f for f in (fam, f"{fam}_b1", f"{fam}_b2") if f in hits]
            if len(trio) == 3:
                # count and rate only: an interval over the pooled cells would treat
                # the three scores of one task as independent
                res[f"{fam}_pooled3"] = {
                    name: {"rate": round(float(v.mean()), 4), "k": int(v.sum()), "n": len(v)}
                    for name, v in (
                        ("corr_heldout_fail", np.concatenate([hits[f][held_fail] for f in trio])),
                        ("retained_heldout_ok", np.concatenate([hits[f][~held_fail] for f in trio])),
                        ("overall_heldout", np.concatenate([hits[f] for f in trio])),
                    )
                }
        out[f"seed{seed}"] = res
    return out


# --------------------------------------------------------------------------
# P. decoders on the states that precede the first coordinate digit
# --------------------------------------------------------------------------
def preemission_decoders(
    tag: str, layer: int, read_layer: int, p: np.ndarray, rows: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Decoders fitted on the routing training half, on the states of the pre-emission rerun.

    States, failure labels and emitted clicks all come from the
    re-run itself; agreement with the canonical labels is reported. Decoders are fitted
    on parsed train-split samples and scored on parsed held-out failures (seed-0 routing
    split over the canonical sample order, so the handle basis P saw no scored sample).
    """
    cands = sorted(ART.glob(f"preemission_states_{tag}_n*.npz"), key=lambda q: q.stat().st_size)
    if not cands:
        return None
    d = np.load(cands[-1], allow_pickle=True)
    prow = [dict(r) for r in d["rows"]]
    pos = {r["task_id"]: i for i, r in enumerate(prow)}
    if any(r["task_id"] not in pos for r in rows):
        return {"error": f"{cands[-1].name} does not cover the canonical collection"}
    sel = np.array([pos[r["task_id"]] for r in rows])
    rerun = [prow[i] for i in sel]

    y = np.array([r["xy_true"] for r in rerun], dtype=np.float64)
    assert np.allclose(y, np.array([r["xy_true"] for r in rows]), atol=1e-9)
    fail = fail_mask(rerun)
    usable = np.array([r["gen_parsed"] is not None and r["has_span"] for r in rerun])
    y_emit = np.array([r["gen_parsed"] or [0.0, 0.0] for r in rerun], dtype=np.float64)
    n = len(rows)
    in_train = np.zeros(n, dtype=bool)
    in_train[np.random.default_rng(0).permutation(n)[round(n * 0.5) :]] = True
    tr, te = usable & in_train, usable & ~in_train & fail

    out: dict[str, Any] = {
        "source": cands[-1].name,
        "rerun_vs_canonical": {
            "same_text": rate(np.array([bool(r.get("canon_text_match")) for r in rerun])),
            "same_failure_label": rate(fail == fail_mask(rows)),
            "n_fail_rerun": int(fail.sum()),
        },
        "pre_x_token_index_counts": {
            str(t): int(sum(r["t_pre_x"] == t for r in rerun))
            for t in sorted({r["t_pre_x"] for r in rerun if r["t_pre_x"] is not None})
        },
        "n_train": int(tr.sum()),
        "n_heldout_parsed_failures": int(te.sum()),
        "prior_best_constant": {
            "hits_target": rate(dist(y, best_constant(y[tr]))[te] <= TAU),
            "hits_emitted": rate(dist(y_emit, best_constant(y_emit[tr]))[te] <= TAU),
        },
    }
    # the stricter comparator: constants tuned on the train split's FAILURES
    prior_t = dist(y, best_constant(y[tr & fail]))[te] <= TAU
    prior_e = dist(y_emit, best_constant(y_emit[tr & fail]))[te] <= TAU
    out["prior_best_constant_failure_tuned"] = {
        "n_train_failures": int((tr & fail).sum()),
        "hits_target": rate(prior_t),
        "hits_emitted": rate(prior_e),
    }
    for name, key in (("pre_x", "H_pre_x"), ("pre_y", "H_pre_y"), ("digit_avg", "H_digit")):
        h_all = d[key][sel]
        feats = (
            ("handle_k32", h_all[:, layer, :].astype(np.float64) @ p),
            ("full_hidden_handle_layer", h_all[:, layer, :].astype(np.float64)),
            ("full_hidden_readout_layer", h_all[:, read_layer, :].astype(np.float64)),
        )
        out[name] = {}
        for feat, x in feats:
            pt = np.clip(Ridge(alpha=1.0).fit(x[tr], y[tr]).predict(x), 0.0, 1.0)
            pe = np.clip(Ridge(alpha=1.0).fit(x[tr], y_emit[tr]).predict(x), 0.0, 1.0)
            out[name][feat] = {
                "target_decoder_hits_target": rate(dist(pt, y)[te] <= TAU),
                "emitted_decoder_hits_emitted": rate(dist(pe, y_emit)[te] <= TAU),
                "target_minus_failure_tuned_prior": paired_diff(dist(pt, y)[te] <= TAU, prior_t),
                "emitted_minus_failure_tuned_prior": paired_diff(
                    dist(pe, y_emit)[te] <= TAU, prior_e
                ),
                "verdict_target_trained_decoder": _verdict(pt, y, y_emit, te),
                "verdict_emitted_trained_decoder": _verdict(pe, y, y_emit, te),
            }
    return out


SSP_STEMS = {
    "qwen25vl_ssp": "failure_conditional_probe_qwen25vl_ssp_centered_n1567",
    "osatlas_ssp": "failure_conditional_probe_osatlas_ssp_centered_n1581",
}


def ssp_priors(stem: str) -> dict[str, Any]:
    d = load_json(ART / f"{stem}.json")
    if d is None:
        return {}
    rows = d["per_sample"]
    y = np.array([r["xy_true"] for r in rows], dtype=np.float64)
    fail = fail_mask(rows)
    mode_b, mode_f, mean_b = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(y):
        mode_b[te], mean_b[te] = best_constant(y[tr]), y[tr].mean(axis=0)
        mode_f[te] = best_constant(y[tr][fail[tr]])  # tuned on training-fold failures
    best = next(r for r in d["summary"]["per_layer"] if r["layer"] == d["summary"]["best_layer"])
    return {
        "n": len(rows),
        "n_fail": int(fail.sum()),
        "frac_x_exactly_centred": round(float((y[:, 0] == 0.5).mean()), 4),
        "frac_x_within_0.005_of_centre": round(float((np.abs(y[:, 0] - 0.5) < 0.005).mean()), 4),
        "probe_fail_hit_at_collection_labels": best["gen_fail"].get("probe_ok_rate"),
        "best_constant_prior_fail": rate(dist(mode_b, y)[fail] <= TAU),
        "best_constant_prior_failure_tuned_fail": rate(dist(mode_f, y)[fail] <= TAU),
        "mean_target_prior_fail": rate(dist(mean_b, y)[fail] <= TAU),
    }


# --------------------------------------------------------------------------
# J. OS-Atlas routing under its bounding-box protocol vs the point-prompt cells
# --------------------------------------------------------------------------
PROTOCOL_CELLS = (
    ("nonoracle_correction", "baseline"),
    ("routing_controls", "routedrand"),
    ("nonoracle_correction", "probecoord"),
    ("nonoracle_correction", "oracle"),
    ("nonoracle_correction", "directhidden"),
    ("routing_controls", "oraclepe"),
    ("routing_controls", "probecoordot"),  # probe fitted inside the train half (strict)
)


def routing_protocols(tag: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Every routing cell under both prompt protocols, held-out and all-sample rates.

    `bbox_*` cells (the routing scripts with VLM_GS_COORD_MODE=bbox) generate under the
    protocol the OS-Atlas states, subspace and maps were built with; `point_*` are the
    cross-format cells (point prompt). Failures are the canonical (bbox-collection) set.
    Per seed the two protocols share the split, so bbox-minus-point is a paired
    difference on the same samples. `probecoord` uses the all-sample 5-fold
    cross-fitted probe (its training folds include labels of other held-out samples);
    `probecoordot` is the strict version.
    """
    fail_ids = {r["task_id"] for r, f in zip(rows, fail_mask(rows), strict=True) if f}
    out: dict[str, Any] = {}
    held_ids: dict[tuple[str, int], list[str]] = {}
    hits_held: dict[tuple[str, int, str], np.ndarray] = {}
    for proto, suffix in (("bbox", "_bbox"), ("point", "")):
        for seed in (0, 1, 2):
            sfx = suffix + ("" if seed == 0 else f"_seed{seed}")
            cells = {
                spec: d
                for prefix, spec in PROTOCOL_CELLS
                if (d := load_json(ART / f"{prefix}_{tag}_{spec}{sfx}.json")) is not None
            }
            if "baseline" not in cells:
                continue
            ref = cells["baseline"]["per_sample"]
            ids = [r["task_id"] for r in ref]
            held = [r["task_id"] for r in ref if not r["in_train_split"]]
            held_ids[(proto, seed)] = held
            all_fail = np.array([t in fail_ids for t in ids])
            held_fail = np.array([t in fail_ids for t in held])
            res: dict[str, Any] = {
                "n": len(ids),
                "n_fail": int(all_fail.sum()),
                "n_heldout": len(held),
                "n_heldout_fail": int(held_fail.sum()),
            }
            hit_all: dict[str, np.ndarray] = {}
            for spec, d in cells.items():
                by_id = {r["task_id"]: r for r in d["per_sample"]}
                assert all(not by_id[t]["in_train_split"] for t in held), (tag, proto, seed, spec)
                ha = np.array([is_hit(by_id[t].get("err")) for t in ids])
                hh = np.array([is_hit(by_id[t].get("err")) for t in held])
                hit_all[spec] = ha
                hits_held[(proto, seed, spec)] = hh
                sel = [by_id[t] for t, f in zip(held, held_fail, strict=True) if f]
                res[spec] = {
                    "corr_heldout_fail": rate(hh[held_fail]),
                    "retained_heldout_ok": rate(hh[~held_fail]),
                    "overall_heldout": rate(hh),
                    "corr_fail_all": rate(ha[all_fail]),
                    "retained_ok_all": rate(ha[~all_fail]),
                    "overall_all": rate(ha),
                    "parse_rate_heldout_fail": round(float(np.mean([r["parsed"] for r in sel])), 4),
                    "corr_heldout_fail_by_tau": {
                        f"{k}/{GRID}": rate(np.array([is_hit(r.get("err"), k / GRID) for r in sel]))
                        for k in TAUS
                    },
                }
            for spec in cells:
                if spec != "baseline":
                    res[spec]["minus_baseline_heldout_fail"] = paired_diff(
                        hits_held[(proto, seed, spec)][held_fail],
                        hits_held[(proto, seed, "baseline")][held_fail],
                    )
                    res[spec]["minus_baseline_overall_all"] = paired_diff(
                        hit_all[spec], hit_all["baseline"]
                    )
            out[f"{proto}_seed{seed}"] = res
    for seed in (0, 1, 2):
        if ("bbox", seed) not in held_ids or ("point", seed) not in held_ids:
            continue
        assert held_ids[("bbox", seed)] == held_ids[("point", seed)], ("split differs", seed)
        hf = np.array([t in fail_ids for t in held_ids[("bbox", seed)]])
        out[f"bbox_minus_point_seed{seed}"] = {
            spec: {
                "heldout_fail": paired_diff(
                    hits_held[("bbox", seed, spec)][hf], hits_held[("point", seed, spec)][hf]
                ),
                "heldout_all": paired_diff(
                    hits_held[("bbox", seed, spec)], hits_held[("point", seed, spec)]
                ),
            }
            for _, spec in PROTOCOL_CELLS
            if ("bbox", seed, spec) in hits_held and ("point", seed, spec) in hits_held
        }
    return out


# --------------------------------------------------------------------------
# Q. greedy / beam search and the first coordinate token under the greedy prefix
# --------------------------------------------------------------------------
def first_digit(v: float) -> str:
    """First character of the coordinate string of v."""
    return str(round(min(1.0, max(0.0, v)) * 1000))[0]


def compatible_first_digits(x: float, tau: float = TAU) -> set[str]:
    """First digits an x coordinate within tau of `x` can start with (x-marginal)."""
    lo, hi = max(0.0, x - tau), min(1.0, x + tau)
    return {first_digit(v / 1000.0) for v in range(math.ceil(lo * 1000), math.floor(hi * 1000) + 1)}


DECODINGS = (
    ("1", "native"),
    ("1", "1.0"),
    ("4", "native"),
    ("4", "1.0"),
    ("8", "native"),
    ("8", "1.0"),
)


def _entropy(p: np.ndarray) -> float:
    return float(-(p * np.log(p + 1e-12)).sum())


def digit_distribution(sel: list[dict[str, Any]], fail: np.ndarray, point: bool) -> dict[str, Any]:
    """Pre-x digit distributions of a greedy run (raw logits vs processed scores)."""
    groups: dict[str, Any] = {}
    for name, mask in (("canon_fail", fail), ("canon_ok", ~fail)):
        st: dict[str, list[float]] = {
            k: []
            for k in (
                "h_raw",
                "h_proc",
                "pe_raw",
                "pe_proc",
                "flip",
                "flip_y",
                "pt_raw",
                "pt_proc",
                "mc",
                "sh",
            )
        }
        n_group = int(mask.sum())
        for r, m in zip(sel, mask, strict=True):
            if not m or "digit_dist" not in r:
                continue
            dy = r["digit_dist"]["pre_y"]
            st["flip_y"].append(
                float(int(np.argmax(dy["digits_raw"])) != int(np.argmax(dy["digits_processed"])))
            )
            dx = r["digit_dist"]["pre_x"]
            xt = dx["token"]
            if not (len(xt) == 1 and xt.isdigit()):
                continue
            raw = np.exp(np.array(dx["digits_raw"], dtype=np.float64))
            proc = np.exp(np.array(dx["digits_processed"], dtype=np.float64))
            rn, pn = raw / raw.sum(), proc / proc.sum()
            e = int(xt)
            st["h_raw"].append(_entropy(rn))
            st["h_proc"].append(_entropy(pn))
            st["pe_raw"].append(float(rn[e]))
            st["pe_proc"].append(float(pn[e]))
            st["flip"].append(float(int(np.argmax(rn)) != int(np.argmax(pn))))
            if point:
                td = int(first_digit(r["xy_true"][0]))
                st["pt_raw"].append(float(rn[td]))
                st["pt_proc"].append(float(pn[td]))
                comp = compatible_first_digits(r["xy_true"][0])
                st["mc"].append(float(sum(pn[int(c)] for c in comp)))
                st["sh"].append(float(e == td))
        g: dict[str, Any] = {"n": len(st["h_raw"]), "n_group": n_group}
        if st["flip_y"]:
            g["pre_y_raw_vs_processed_argmax_flip_rate"] = round(float(np.mean(st["flip_y"])), 4)
        if st["h_raw"]:
            g.update(
                {
                    "entropy_raw_median": round(float(np.median(st["h_raw"])), 3),
                    "entropy_processed_median": round(float(np.median(st["h_proc"])), 3),
                    "p_emitted_raw_median": round(float(np.median(st["pe_raw"])), 4),
                    "p_emitted_processed_median": round(float(np.median(st["pe_proc"])), 4),
                    "raw_vs_processed_argmax_flip_rate": round(float(np.mean(st["flip"])), 4),
                }
            )
        if point and st["pt_raw"]:
            g.update(
                {
                    "p_target_first_digit_raw_mean": round(float(np.mean(st["pt_raw"])), 4),
                    "p_target_first_digit_processed_mean": round(float(np.mean(st["pt_proc"])), 4),
                    "mass_target_compatible_first_digits_processed_mean": round(
                        float(np.mean(st["mc"])), 4
                    ),
                    "emitted_shares_target_first_digit_rate": round(float(np.mean(st["sh"])), 4),
                }
            )
        groups[name] = g
    return {
        "position": "pre_x: the step that predicts the first coordinate token",
        "target_first_digit_defined": point,
        "note": "conditional on a parsed coordinate span (n of n_group) and renormalised "
        "over the ten digit tokens; first digits do not fix the number of digits, so "
        "target-compatible mass is an x-marginal, coarse quantity; later digits and y "
        "are not scored",
        **groups,
    }


def beam_search(tag: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Decoding variants (greedy_beam_search.py): greedy with / without the repetition
    penalty and beam search, on canonical failures and overall.

    Any-beam is an oracle-selection diagnostic. Differences between decodings are
    paired by task id; the greedy rerun of the pre-emission collection is the reference
    for `vs_greedy_rerun`.
    """
    fail = fail_mask(rows)
    out: dict[str, Any] = {}
    runs: dict[str, tuple[np.ndarray, list[dict[str, Any]]]] = {}
    for b, rp in DECODINGS:
        key = f"b{b}_rp{rp}"
        d = load_json(ART / f"beam_search_{tag}_b{b}_rp{rp}_n1000.json")
        if d is None:
            continue
        per = {r["task_id"]: r for r in d["per_sample"]}
        if any(r["task_id"] not in per for r in rows):
            out[key] = {"error": "beam file does not cover the canonical collection"}
            continue
        sel = [per[r["task_id"]] for r in rows]
        nb = int(b)
        hit_rank = np.array([[is_hit(bm.get("err")) for bm in r["beams"]] for r in sel])
        top, any_ = hit_rank[:, 0], hit_rank.any(axis=1)
        runs[key] = (top, sel)
        n_distinct = np.array([r["n_distinct_clicks"] for r in sel])
        res: dict[str, Any] = {
            "n": len(sel),
            "n_fail": int(fail.sum()),
            "num_beams": nb,
            "repetition_penalty": d["summary"].get("repetition_penalty"),
            "native_repetition_penalty": d["summary"].get("native_repetition_penalty"),
            # with a penalty, HF applies it after log_softmax in beam search: the summed
            # scores are search scores, not normalised sequence log-probabilities
            "logp_is_normalised_logprob": rp == "1.0"
            or d["summary"].get("native_repetition_penalty") in (None, 1.0),
            "top_beam": {
                "corr_fail": rate(top[fail]),
                "retained_ok": rate(top[~fail]),
                "overall": rate(top),
            },
            "parse_rate_top_fail": round(
                float(
                    np.mean(
                        [
                            r["beams"][0]["parsed"] is not None
                            for r, f in zip(sel, fail, strict=True)
                            if f
                        ]
                    )
                ),
                4,
            ),
        }
        if nb > 1:
            res["any_beam"] = {"corr_fail": rate(any_[fail]), "overall": rate(any_)}
            res["corr_fail_by_rank"] = {str(j): rate(hit_rank[fail, j]) for j in range(nb)}
            res["n_distinct_clicks_fail"] = {
                "median": float(np.median(n_distinct[fail])),
                "mean": round(float(n_distinct[fail].mean()), 3),
                "frac_single": round(float((n_distinct[fail] <= 1).mean()), 4),
            }
            res["score_check_abs_max"] = d["summary"].get("score_check_abs_max")
            gaps_logp, gaps_score = [], []
            for r, f, a in zip(sel, fail, any_, strict=True):
                if f and a and not r["beams"][0]["ok"]:
                    j = r["best_rank_ok"]
                    gaps_logp.append(r["beams"][0]["logp_sum"] - r["beams"][j]["logp_sum"])
                    gaps_score.append(r["beams"][0]["score"] - r["beams"][j]["score"])
            res["fail_with_lower_hit_beam"] = {
                "n": len(gaps_logp),
                "logp_gap_top_minus_hit_median": round(float(np.median(gaps_logp)), 3)
                if gaps_logp
                else None,
                "score_gap_top_minus_hit_median": round(float(np.median(gaps_score)), 4)
                if gaps_score
                else None,
            }
        else:
            res["digit_distribution"] = digit_distribution(
                sel, fail, d["summary"].get("coord_mode") == "point"
            )
        if all("greedy_rerun" in r for r in sel):
            g_ok = np.array([r["greedy_rerun"]["ok"] for r in sel])
            same = np.array([r["greedy_rerun"]["same_click_as_top_beam"] for r in sel])
            res["vs_greedy_rerun"] = {
                "greedy_overall": rate(g_ok),
                "greedy_corr_canon_fail": rate(g_ok[fail]),
                "top_minus_greedy_overall": paired_diff(top, g_ok),
                "top_minus_greedy_canon_fail": paired_diff(top[fail], g_ok[fail]),
                "same_click_as_top": rate(same),
                "same_click_as_top_canon_fail": rate(same[fail]),
                "top_corr_fail_rerun_labels": rate(top[~g_ok]),
            }
            if nb > 1:
                res["vs_greedy_rerun"]["any_corr_fail_rerun_labels"] = rate(any_[~g_ok])
        out[key] = res

    # paired comparisons: every run vs the native greedy run, and every beam run vs the
    # greedy run with the SAME penalty
    def versus(top: np.ndarray, sel: list[dict[str, Any]], base: str) -> dict[str, Any]:
        base_top, base_sel = runs[base]
        same = np.array(
            [
                b["beams"][0]["parsed"] is not None
                and r["beams"][0]["parsed"] is not None
                and np.allclose(b["beams"][0]["parsed"], r["beams"][0]["parsed"], atol=1e-6)
                for b, r in zip(base_sel, sel, strict=True)
            ]
        )
        return {
            "top_minus_greedy_overall": paired_diff(top, base_top),
            "top_minus_greedy_canon_fail": paired_diff(top[fail], base_top[fail]),
            "same_click_as_greedy": rate(same),
            "greedy_failures_hit": rate(top[~base_top]),
            "greedy_hits_lost": rate(~top[base_top]),
        }

    for key, (top, sel) in runs.items():
        if key != "b1_rpnative" and "b1_rpnative" in runs:
            out[key]["vs_greedy_native_same_env"] = versus(top, sel, "b1_rpnative")
        rp_key = key.split("_rp")[1]
        if not key.startswith("b1_") and f"b1_rp{rp_key}" in runs:
            out[key]["vs_greedy_same_penalty"] = versus(top, sel, f"b1_rp{rp_key}")
    return out


def main() -> None:
    result: dict[str, Any] = {"tau": TAU, "convention": "fail = unparsed or err_gen > 3/24"}
    for tag, (stem, layer, read_layer, suffix) in MODELS.items():
        rows = load_collection(stem)
        fail = fail_mask(rows)
        y = np.array([r["xy_true"] for r in rows], dtype=np.float64)
        npz = np.load(ART / f"{stem}.npz", allow_pickle=True)
        assert [dict(r)["task_id"] for r in npz["rows"]] == [r["task_id"] for r in rows]
        h_all = npz["H"]
        h = h_all[:, layer, :].astype(np.float64)
        p = np.load(ART / f"refined_correction_{tag}_subspace_L{layer}_k32.npz")["P"].astype(
            np.float64
        )
        print(f"\n=== {tag}: n={len(rows)} fail={int(fail.sum())} (handle L{layer})", flush=True)
        result[tag] = {
            "n": len(rows),
            "n_fail": int(fail.sum()),
            "A_decodability_controls": decodability_controls(h, y, fail),
            "B_interchange": interchange_rescoring(tag, layer, rows),
            "D_ladder_strict": ladder_strict(tag, suffix, rows),
            "D_ladder_by_launcher": ladder_by_launcher(tag, suffix, rows),
            "E_output_distribution": output_distribution(tag, rows),
            "F_erasure_unseen": erasure_unseen(tag, layer, rows),
            "I_coordpe_controls": coordpe_controls(tag, suffix, rows),
            "P_preemission_decoders": preemission_decoders(tag, layer, read_layer, p, rows),
            "Q_beam_search": beam_search(tag, rows),
        }
        if tag == "osatlas":
            result[tag]["J_routing_protocols"] = routing_protocols(tag, rows)
            result[tag]["J_ladder_by_launcher_bbox"] = ladder_by_launcher(tag, "_bbox", rows)
        print(json.dumps(result[tag], indent=1)[:6000], flush=True)
    for tag, (stem, layer) in EXTRA_INTERCHANGE.items():
        rows = load_collection(stem)
        result[tag] = {
            "n": len(rows),
            # no npz needed: probe hit at the collection's labels vs per-fold constant
            # priors (tau = 3/24 only), from the collection json alone
            "A_priors_from_json": ssp_priors(stem),
            "B_interchange": interchange_rescoring(tag, layer, rows),
        }
        print(f"\n=== {tag} (interchange only)\n{json.dumps(result[tag], indent=1)[:3000]}")
    result["ssp"] = {tag: ssp_priors(stem) for tag, stem in SSP_STEMS.items()}
    print(f"\n=== ssp\n{json.dumps(result['ssp'], indent=1)}")
    out_path = ART / "aggregate_records.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
