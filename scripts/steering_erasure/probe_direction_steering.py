"""Probe-direction steering during generation.

The ridge probe at layer L (refit here on all samples of the collection run) spans
a rank-2 row space of the residual stream. A forward hook edits the last-position
residual at layer L during generation so that the probe read-out W h + b moves
toward a chosen coordinate, with the minimum-norm edit in the probe row space,
dh = alpha * M (target - p(h)), M = W^T (W W^T)^-1. The click is then regenerated
and scored against the ground truth.

Conditions (cells):
    baseline      no hook: the matched unedited generation of this configuration.
    L:gt:a        steer the read-out toward the ground-truth coordinate, strength a.
    L:probe:a     steer toward the probe's own out-of-fold prediction.
    L:random:a    add a fixed random unit direction of the full residual space
                  (seed 1000 + sample index), scaled to the per-step norm of the
                  ground-truth edit: the matched random control.
    L:wrong:a     steer toward a deliberately wrong coordinate ((x+.5)%1, (y+.5)%1).

Reads the collection npz (hidden states + samples) written by
scripts/collection/collect_states_and_probe.py; no re-collection.

Every cell file carries a block `run`: an identifier generated once per invocation
(VLM_GS_RUN_ID overrides it, to tie several processes of one run together) and the
protocol (checkpoint, model family, prompt format, attention backend).

The summary of --aggregate scores every cell from its stored distances at the
current radius (3/24), not from the stored `ok` flags. It gives hit rates on the
baseline's failures and hits only for the cells whose unedited run is the baseline
cell (baseline_is_own_run): same task ids and an equal `run` block. Cells without
the block get the overall rate only, unless VLM_GS_OWN_BASELINE_CELLS lists their
specs (src/probe_handle/unedited_run.py).

Environment: VLM_GS_MODEL_ID / VLM_GS_TAG / VLM_GS_COORD_MODE / VLM_GS_MODEL_KIND as
in the collection script.

Usage:
    # one process per GPU, each handles a few cells (model loaded once):
    uv run python scripts/steering_erasure/probe_direction_steering.py cuda:0 baseline 14:gt:1 14:gt:10
    # after all cells finish, aggregate:
    uv run python scripts/steering_erasure/probe_direction_steering.py cuda:0 --aggregate
Output: <RESULTS_DIR>/artifacts/probe/probe_steering_{TAG}_{cell}.json (+ _summary.json)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transformers import AutoModelForImageTextToText, AutoProcessor

from probe_handle import model_registry as registry

# --- paths / env ---
from probe_handle.paths import DATA_DIR, RESULTS_DIR
from probe_handle.unedited_run import (
    RUN_KEY,
    asserted_specs,
    is_own_run,
    steering_baseline,
    steering_cells,
)

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "probe"

BASE_MODEL_ID = os.environ.get("VLM_GS_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
# label of the --aggregate summary: the checkpoint is named only when it is given
# explicitly, not by the default of the aggregating process
MODEL_LABEL = (
    {"model_id": os.environ["VLM_GS_MODEL_ID"]} if "VLM_GS_MODEL_ID" in os.environ else {}
)
TAG = os.environ.get("VLM_GS_TAG", "qwen25vl_base")
COORD_MODE = os.environ.get("VLM_GS_COORD_MODE", "point")  # point | bbox (OS-Atlas)
DTYPE = torch.bfloat16
# attention backend of the model ("sdpa" or "eager")
ATTN_IMPL = os.environ.get("VLM_GS_ATTN", "sdpa")
# identity of this invocation and its protocol, written into every cell it produces; a
# summary pairs an edited cell with a baseline cell only when the two blocks are equal
RUN = {
    "id": os.environ.get("VLM_GS_RUN_ID") or uuid.uuid4().hex,
    "tag": TAG,
    "model_id": BASE_MODEL_ID,
    "model_kind": registry.MODEL_KIND,
    "coord_mode": COORD_MODE,
    "attn_implementation": ATTN_IMPL,
}
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID  # Euclidean, cropped frame
MAX_NEW_TOKENS = registry.max_new_tokens(64)
PROBE_ALPHA = 1.0
N_SPLITS = 5

POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")
BBOX_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)")


# --------------------------------------------------------------------------
# data prep
# --------------------------------------------------------------------------
def load_action_lookup() -> dict[str, str]:
    """Map AgentNet task_id -> first-action text."""
    lookup: dict[str, str] = {}
    with TRAJ_FILE.open() as fh:
        for line in fh:
            row = json.loads(line)
            traj = row.get("traj") or []
            if not traj:
                continue
            action = (traj[0].get("value", {}) or {}).get("action") or ""
            if action:
                lookup[row["task_id"]] = action
    return lookup


def click_aware_crop(img: Image.Image, xn: float, yn: float) -> tuple[Image.Image, float, float]:
    """Square crop centred on (xn, yn)."""
    w, h = img.size
    if w == h:
        return img, xn, yn
    side = min(w, h)
    tx, ty = xn * w, yn * h
    x0 = max(0.0, min(float(w - side), tx - side / 2.0))
    y0 = max(0.0, min(float(h - side), ty - side / 2.0))
    return (
        img.crop((int(x0), int(y0), int(x0) + side, int(y0) + side)),
        (tx - x0) / side,
        (ty - y0) / side,
    )


def build_prompt(action: str) -> str:
    """Grounding prompt — point (Qwen), bbox (OS-Atlas), or Molmo2 XML."""
    if COORD_MODE == "xmlpoint":
        return registry.prompt_xmlpoint(action)
    if COORD_MODE == "bbox":
        return (
            "In this UI screenshot, what is the position of the element "
            f'corresponding to the command "{action}" (with bbox)?'
        )
    return (
        "Look at this UI screenshot. Find the element described below and "
        "output ONLY the click coordinates as a single point (x, y), where x "
        "and y are integers from 0 to 1000 normalised to the image. Do not "
        "include any other text. Example output: (354, 678)\n\n"
        f"Target element: {action}"
    )


def parse_xy(text: str) -> tuple[float, float] | None:
    """Parse the click point — point '(x,y)', bbox centre, or XML point."""
    if COORD_MODE == "xmlpoint":
        return registry.parse_xmlpoint(text)
    if COORD_MODE == "bbox":
        m = BBOX_RE.search(text)
        if not m:
            return None
        x1, y1, x2, y2 = (int(v) for v in m.groups())
        return (x1 + x2) / 2000.0, (y1 + y2) / 2000.0
    m = POINT_RE.search(text)
    if not m:
        return None
    return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0


def find_collection_npz() -> Path:
    """Locate the collection npz."""
    # collection files are named ..._{crop}_n{N}.npz; the centered-crop set is used.
    cands = sorted(OUT_DIR.glob(f"failure_conditional_probe_{TAG}_centered_n*.npz"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    if not cands:
        raise SystemExit(f"no collection npz under {OUT_DIR} — run collect_states_and_probe.py first")
    return cands[-1]


def load_eval_set() -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load the collection rows + hidden states, attach image/action/click for re-gen.

    Driven by the npz `rows` order so H stays aligned by index.
    """
    npz = find_collection_npz()
    print(f"loading collection: {npz}", flush=True)
    d = np.load(npz, allow_pickle=True)
    rows = [dict(r) for r in d["rows"]]
    h_arr = d["H"]  # (N, n_layers, hidden_dim)

    actions = load_action_lookup()
    by_id: dict[str, dict[str, Any]] = {}
    for line in AGENTNET_SAMPLES.read_text().splitlines():
        r = json.loads(line)
        by_id.setdefault(r["task_id"], r)

    eval_set: list[dict[str, Any]] = []
    for row in rows:
        tid = row["task_id"]
        rec = by_id.get(tid)
        act = actions.get(tid)
        if rec is None or not act:
            raise SystemExit(f"cannot re-resolve task_id {tid} for re-generation")
        eval_set.append(
            {
                "task_id": tid,
                "image": rec["image"],
                "click_xy_norm": rec["click_xy_norm"],
                "action": act,
                "xy_true": [float(v) for v in row["xy_true"]],
            }
        )
    print(f"resolved {len(eval_set)} eval samples, H={h_arr.shape}", flush=True)
    return eval_set, h_arr


# --------------------------------------------------------------------------
# probe fitting
# --------------------------------------------------------------------------
def fit_probe(h_layer: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All-sample ridge probe: returns W (2, d) and b (2,)."""
    m = Ridge(alpha=PROBE_ALPHA).fit(h_layer, y)
    return m.coef_.astype(np.float64), m.intercept_.astype(np.float64)


def oof_predict(h_layer: np.ndarray, y: np.ndarray) -> np.ndarray:
    """5-fold OOF ridge prediction (leak-free), clipped to [0,1]."""
    y_pred = np.zeros_like(y)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    for tr, te in kf.split(h_layer):
        m = Ridge(alpha=PROBE_ALPHA).fit(h_layer[tr], y[tr])
        y_pred[te] = m.predict(h_layer[te])
    return np.clip(y_pred, 0.0, 1.0)


# --------------------------------------------------------------------------
# steering hook
# --------------------------------------------------------------------------
class Steerer:
    """Forward-hook steering the last-position residual at one decoder layer.

    The probe read-out p = W h + b is nudged toward `target` with strength
    `alpha` via the minimum-norm edit dh = alpha * M (target - p), where
    M = W^T (W W^T)^-1 maps a read-out delta back into the residual stream.
    """

    def __init__(
        self,
        w: np.ndarray,
        b: np.ndarray,
        cond: str,
        alpha: float,
        device: str,
        dtype: torch.dtype,
    ) -> None:
        self.cond = cond
        self.alpha = alpha
        self.dtype = dtype
        wt = torch.tensor(w, dtype=torch.float32, device=device)  # (2, d)
        self.w = wt
        self.b = torch.tensor(b, dtype=torch.float32, device=device)  # (2,)
        gram = wt @ wt.T  # (2, 2)
        self.m = wt.T @ torch.linalg.inv(gram)  # (d, 2)
        self.target = torch.zeros(2, dtype=torch.float32, device=device)
        self.rand_unit = torch.zeros(wt.shape[1], dtype=torch.float32, device=device)
        self.target_gt = torch.zeros(2, dtype=torch.float32, device=device)
        self.enabled = False

    def set_sample(self, xy_target: list[float], xy_gt: list[float], seed: int) -> None:
        """Per-sample steering target (+ matched random direction)."""
        dev = self.w.device
        self.target = torch.tensor(xy_target, dtype=torch.float32, device=dev)
        self.target_gt = torch.tensor(xy_gt, dtype=torch.float32, device=dev)
        g = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.randn(self.w.shape[1], generator=g)
        self.rand_unit = (v / v.norm()).to(dev)

    def __call__(self, module: Any, inputs: Any, output: Any) -> None:
        """In-place edit of output[0][:, -1, :]; returns None (keeps tuple)."""
        if not self.enabled:
            return None
        hs = output[0]
        h = hs[:, -1, :].float()  # (B, d)
        p = h @ self.w.T + self.b  # (B, 2)
        if self.cond == "random":
            gt_delta = self.alpha * (self.target_gt - p) @ self.m.T
            norms = gt_delta.norm(dim=-1, keepdim=True)  # (B, 1)
            delta = self.rand_unit.unsqueeze(0) * norms
        else:
            delta = self.alpha * (self.target - p) @ self.m.T  # (B, d)
        hs[:, -1, :] = hs[:, -1, :] + delta.to(hs.dtype)
        return None


def get_decoder_layers(model: Any) -> Any:
    """Locate the LLM decoder-layer ModuleList of Qwen2.5-VL."""
    for path in (
        "model.language_model.layers",
        "model.model.language_model.layers",
        "language_model.model.layers",
        "model.model.layers",
        *registry.DECODER_PATHS_EXTRA,
    ):
        obj = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and hasattr(obj, "__len__") and len(obj) > 0:
            print(f"decoder layers at: {path}  (n={len(obj)})", flush=True)
            return obj
    raise RuntimeError("could not locate decoder layers on the model")


# --------------------------------------------------------------------------
# cell runner
# --------------------------------------------------------------------------
def wrong_target(xy_gt: list[float]) -> list[float]:
    """Deliberately-wrong steering target: half-shift each coord."""
    return [(xy_gt[0] + 0.5) % 1.0, (xy_gt[1] + 0.5) % 1.0]


def run_cell(
    spec: str,
    eval_set: list[dict[str, Any]],
    h_arr: np.ndarray,
    model: Any,
    processor: Any,
    layers: Any,
    device: str,
) -> dict[str, Any]:
    """Run one steering cell over the full eval set; write per-cell JSON."""
    baseline = spec == "baseline"
    if baseline:
        layer, cond, alpha = -1, "baseline", 0.0
        steerer = None
        handle = None
    else:
        parts = spec.split(":")
        layer, cond, alpha = int(parts[0]), parts[1], float(parts[2])
        y = np.array([s["xy_true"] for s in eval_set], dtype=np.float64)
        h_layer = h_arr[:, layer, :].astype(np.float64)
        w, b = fit_probe(h_layer, y)
        oof = oof_predict(h_layer, y) if cond == "probe" else None
        steerer = Steerer(w, b, cond, alpha, device, DTYPE)
        handle = layers[layer].register_forward_hook(steerer)

    print(f"\n=== cell '{spec}' (layer={layer} cond={cond} alpha={alpha}) ===", flush=True)
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(eval_set):
        xy_gt = s["xy_true"]
        if cond == "gt":
            tgt = xy_gt
        elif cond == "probe":
            tgt = [float(v) for v in oof[i]]  # type: ignore[index]
        elif cond == "wrong":
            tgt = wrong_target(xy_gt)
        else:  # baseline / random
            tgt = xy_gt
        if steerer is not None:
            steerer.set_sample(tgt, xy_gt, seed=1000 + i)
            steerer.enabled = True

        img = Image.open(AGENTNET_IMG_DIR / s["image"]).convert("RGB")
        xn, yn = s["click_xy_norm"]
        cropped, _, _ = click_aware_crop(img, xn, yn)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": cropped},
                    {"type": "text", "text": build_prompt(s["action"])},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[cropped], return_tensors="pt", padding=True).to(
            device
        )
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        if steerer is not None:
            steerer.enabled = False

        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        gen_text = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
        parsed = parse_xy(gen_text)
        if parsed is not None:
            err_gt = float(np.linalg.norm(np.array(parsed) - np.array(xy_gt)))
            err_wrong = float(np.linalg.norm(np.array(parsed) - np.array(wrong_target(xy_gt))))
            ok = err_gt <= OK_THRESHOLD
        else:
            err_gt = float("nan")
            err_wrong = float("nan")
            ok = False
        rows.append(
            {
                "task_id": s["task_id"],
                "xy_true": xy_gt,
                "steer_target": tgt,
                "gen_parsed": list(parsed) if parsed is not None else None,
                "err_gt": err_gt,
                "err_wrong": err_wrong,
                "ok": bool(ok),
                "parsed": parsed is not None,
                "gen_text": gen_text[:120],
            }
        )
        if (i + 1) % 40 == 0:
            print(f"  ... {i + 1}/{len(eval_set)} in {time.time() - t0:.0f}s", flush=True)

    if handle is not None:
        handle.remove()

    ok = np.array([r["ok"] for r in rows], dtype=bool)
    parsed_ok = np.array([r["parsed"] for r in rows], dtype=bool)
    cell = {
        "spec": spec,
        "layer": layer,
        "cond": cond,
        "alpha": alpha,
        "n": len(rows),
        "ok_rate": float(ok.mean()),
        "parse_rate": float(parsed_ok.mean()),
        RUN_KEY: RUN,
        "per_sample": rows,
    }
    if baseline:
        name = f"probe_steering_{TAG}_baseline.json"
    else:
        name = f"probe_steering_{TAG}_L{layer}_{cond}_a{alpha:g}.json"
    out_path = OUT_DIR / name
    out_path.write_text(json.dumps(cell, indent=2))
    print(
        f"cell '{spec}' done in {time.time() - t0:.0f}s: "
        f"ok_rate={cell['ok_rate']:.3f} parse_rate={cell['parse_rate']:.3f} "
        f"-> {out_path}",
        flush=True,
    )
    return cell


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def is_hit(r: dict[str, Any]) -> bool:
    """Hit at OK_THRESHOLD from the stored distance (a stored `ok` flag keeps the
    radius of the run that wrote the cell)."""
    e = r.get("err_gt")
    return e is not None and not np.isnan(float(e)) and float(e) <= OK_THRESHOLD


def hit_rate(rows: list[dict[str, Any]]) -> float:
    return float(np.mean([is_hit(r) for r in rows]))


def aggregate() -> None:
    """Combine all per-cell JSONs into a summary table."""
    base = steering_baseline(OUT_DIR, TAG)
    if base is None:
        raise SystemExit("baseline cell missing — run the 'baseline' cell first")
    base_by_id = {r["task_id"]: r for r in base["per_sample"]}
    gen_fail_ids = {tid for tid, r in base_by_id.items() if not is_hit(r)}
    gen_ok_ids = {tid for tid, r in base_by_id.items() if is_hit(r)}
    n_fail, n_ok = len(gen_fail_ids), len(gen_ok_ids)

    cells = steering_cells(OUT_DIR, TAG)  # canonical cell files of this exact tag

    def subset_stats(rows: list[dict[str, Any]], ids: set[str]) -> dict[str, Any]:
        sel = [r for r in rows if r["task_id"] in ids]
        if not sel:
            return {"n": 0}
        ok = np.array([is_hit(r) for r in sel], dtype=bool)
        err_gt = np.array([r["err_gt"] for r in sel], dtype=np.float64)
        err_wr = np.array([r["err_wrong"] for r in sel], dtype=np.float64)
        return {
            "n": len(sel),
            "ok_rate": float(ok.mean()),
            "err_gt_median": float(np.nanmedian(err_gt)),
            "err_wrong_median": float(np.nanmedian(err_wr)),
        }

    asserted = asserted_specs()
    own = {c["spec"] for c in cells if is_own_run(base, c, asserted)}  # one file per spec
    table: list[dict[str, Any]] = []
    base_fail = subset_stats(base["per_sample"], gen_fail_ids)
    base_ok = subset_stats(base["per_sample"], gen_ok_ids)
    table.append(
        {
            "spec": "baseline",
            "layer": -1,
            "cond": "baseline",
            "alpha": 0.0,
            "overall_ok": hit_rate(base["per_sample"]),
            "parse_rate": base["parse_rate"],
            "fail_subset": base_fail,
            "ok_subset": base_ok,
            "baseline_is_own_run": True,
        }
    )
    for c in cells:
        table.append(
            {
                "spec": c["spec"],
                "layer": c["layer"],
                "cond": c["cond"],
                "alpha": c["alpha"],
                "overall_ok": hit_rate(c["per_sample"]),
                "parse_rate": c["parse_rate"],
                # conditional subsets only against the cell's own unedited run
                "fail_subset": subset_stats(
                    c["per_sample"], gen_fail_ids if c["spec"] in own else set()
                ),
                "ok_subset": subset_stats(
                    c["per_sample"], gen_ok_ids if c["spec"] in own else set()
                ),
                "baseline_is_own_run": c["spec"] in own,
            }
        )

    summary = {
        "tag": TAG,
        # the checkpoint recorded in the cells; for records without it, the one given
        # explicitly, if any
        **({"model_id": base[RUN_KEY]["model_id"]} if base.get(RUN_KEY) else MODEL_LABEL),
        "n_samples": base["n"],
        "n_gen_fail_baseline": n_fail,
        "n_gen_ok_baseline": n_ok,
        "ok_threshold": OK_THRESHOLD,
        "table": table,
    }
    if asserted:  # pairings declared by the user, not read from the records
        summary["own_baseline_asserted_for"] = sorted(asserted & own)
    out_json = OUT_DIR / f"probe_steering_{TAG}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out_json}\n", flush=True)

    # --- printed report ---
    print(f"N={base['n']}  baseline gen-fail={n_fail}  gen-ok={n_ok}\n")
    header = (
        f"{'cell':<20}{'ovr_ok':<9}{'parse':<8}"
        f"{'FAIL:ok':<10}{'FAIL:errGT':<12}{'FAIL:errWR':<12}"
        f"{'OK:ok':<8}"
    )
    print(header)
    print("-" * len(header))
    for t in table:
        fs, os_ = t["fail_subset"], t["ok_subset"]
        print(
            f"{t['spec']:<20}"
            f"{t['overall_ok']:<9.3f}"
            f"{t['parse_rate']:<8.3f}"
            f"{fs.get('ok_rate', float('nan')):<10.3f}"
            f"{fs.get('err_gt_median', float('nan')):<12.4f}"
            f"{fs.get('err_wrong_median', float('nan')):<12.4f}"
            f"{os_.get('ok_rate', float('nan')):<8.3f}"
        )



# --------------------------------------------------------------------------
def main() -> None:
    """Run requested cells on one device, or aggregate."""
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if "--aggregate" in args:
        aggregate()
        return

    device = args[0]
    cells = args[1:]
    if not cells:
        raise SystemExit("no cells specified")

    eval_set, h_arr = load_eval_set()
    print(f"loading {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, **registry.processor_pixel_kwargs(MIN_PIXELS, MAX_PIXELS)
    )
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        dtype=DTYPE,
        device_map=device,
        attn_implementation=ATTN_IMPL,
        **registry.extra_model_kwargs(),
    )
    model.eval()
    layers = get_decoder_layers(model)

    for spec in cells:
        run_cell(spec, eval_set, h_arr, model, processor, layers, device)
    print("\nall requested cells done.", flush=True)


if __name__ == "__main__":
    main()
