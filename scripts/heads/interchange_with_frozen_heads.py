"""Path patching: a DAS interchange with a set of L27 heads frozen to their clean values.

Tests whether a set of heads at the emission layer (default: L27 heads
H7/H10/H11/H12/H13, "driver heads" in the condition names) is a serial bottleneck
for a DAS interchange applied at an earlier layer (default: layer 19).

Scoring is teacher-forced, so the clean and patched runs stay token-aligned: for an
interchange pair (A, B), run A's image+prompt with B's coordinate string forced and
read the positionwise argmax click off the forced coordinate positions. This is not
the free-generation donor-match of scripts/das/das_interchange.py.

    clean             no patch
    das               DAS interchange patch at the DAS layer
    das_block_drv     das + the driver heads frozen to their clean-run output
    das_block_rand    das + 5 random emission-layer heads frozen

P (k=32) is loaded from the das_interchange_{TAG}_L{layer}_das_k32_P.npz file written
by scripts/das/das_interchange.py; no DAS training happens here. The pairs are the
held-out (recipient, donor) pairs of that script (70/30 split, seed 0).

Environment: VLM_GS_MODEL_ID / VLM_GS_TAG, VLM_GS_LAYER (DAS layer, default 19),
VLM_GS_EMIT_LAYER (default 27), VLM_GS_DRIVER_HEADS (default "7,10,11,12,13").

Usage:
    uv run python scripts/heads/interchange_with_frozen_heads.py cuda:0
    uv run python scripts/heads/interchange_with_frozen_heads.py cuda:0 --aggregate
Output: <RESULTS_DIR>/artifacts/probe/handle_emission_path_{TAG}.json
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

# --- paths / env ---
from probe_handle.paths import DATA_DIR, RESULTS_DIR

AGENTNET_SAMPLES = DATA_DIR / "samples_agentnet.jsonl"
TRAJ_FILE = DATA_DIR / "agentnet_ubuntu_5k.jsonl"
AGENTNET_IMG_DIR = DATA_DIR / "agentnet_imgs"
OUT_DIR = RESULTS_DIR / "artifacts" / "probe"

BASE_MODEL_ID = os.environ.get("VLM_GS_MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
TAG = os.environ.get("VLM_GS_TAG", "qwen25vl_base")
DTYPE = torch.bfloat16
GRID = 24
EFFECTIVE_PATCH = 28
MAX_PIXELS = (GRID * EFFECTIVE_PATCH) ** 2
MIN_PIXELS = MAX_PIXELS
NEAR_RADIUS = 3
OK_THRESHOLD = NEAR_RADIUS / GRID  # Euclidean, cropped frame

DAS_LAYER = int(os.environ.get("VLM_GS_LAYER", "19"))  # layer of the DAS interchange
EMIT_LAYER = int(os.environ.get("VLM_GS_EMIT_LAYER", "27"))  # layer of the frozen heads
K = 32  # DAS subspace dim
DRIVER_HEADS = tuple(
    int(x) for x in os.environ.get("VLM_GS_DRIVER_HEADS", "7,10,11,12,13").split(",")
)
TEST_FRAC = 0.30  # as in das_interchange.py
N_SOURCES_PER_BASE = 3  # as in das_interchange.py
SPLIT_SEED = 0

CONDITIONS = ("clean", "das", "das_block_drv", "das_block_rand")
POINT_RE = re.compile(r"\(\s*(\d+)\s*,\s*(\d+)\s*\)")


# --------------------------------------------------------------------------
# data prep (as in das_interchange.py)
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
    """Point prompt of the Qwen2.5-VL runs."""
    return (
        "Look at this UI screenshot. Find the element described below and "
        "output ONLY the click coordinates as a single point (x, y), where x "
        "and y are integers from 0 to 1000 normalised to the image. Do not "
        "include any other text. Example output: (354, 678)\n\n"
        f"Target element: {action}"
    )


def parse_xy(text: str) -> tuple[float, float] | None:
    """Parse the click from the output text."""
    m = POINT_RE.search(text)
    if not m:
        return None
    return int(m.group(1)) / 1000.0, int(m.group(2)) / 1000.0


def coord_str(xy: list[float]) -> str:
    """Format a coordinate as the string '(x, y)'."""
    x = round(min(1.0, max(0.0, xy[0])) * 1000)
    y = round(min(1.0, max(0.0, xy[1])) * 1000)
    return f"({x}, {y})"


def load_eval_set() -> tuple[list[dict[str, Any]], np.ndarray]:
    """Load the collection rows + hidden states, attach image/action/click for re-gen."""
    # collection files are named ..._{crop}_n{N}.npz; the centered-crop set is used.
    cands = sorted(OUT_DIR.glob(f"failure_conditional_probe_{TAG}_centered_n*.npz"), key=lambda q: int(q.stem.rsplit("_n", 1)[1]))  # largest n last
    if not cands:
        raise SystemExit(f"no collection npz under {OUT_DIR}")
    npz = cands[-1]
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
            raise SystemExit(f"cannot re-resolve task_id {tid}")
        eval_set.append(
            {
                "task_id": tid,
                "image": rec["image"],
                "click_xy_norm": rec["click_xy_norm"],
                "action": act,
                "xy_true": [float(v) for v in row["xy_true"]],
            }
        )
    print(f"resolved {len(eval_set)} samples, H={h_arr.shape}", flush=True)
    return eval_set, h_arr


def make_eval_pairs(n: int) -> list[tuple[int, int]]:
    """Reproduce the held-out (base, source) interchange pairs of das_interchange.py."""
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n)
    n_test = round(n * TEST_FRAC)
    test_idx = np.sort(perm[:n_test])
    pairs: list[tuple[int, int]] = []
    for a in test_idx:
        others = [int(b) for b in test_idx if b != a]
        srcs = rng.choice(others, size=min(N_SOURCES_PER_BASE, len(others)), replace=False)
        for b in srcs:
            pairs.append((int(a), int(b)))
    return pairs


def get_decoder_layers(model: Any) -> Any:
    """Locate the LLM decoder-layer ModuleList of the VLM."""
    for path in (
        "model.language_model.layers",
        "model.model.language_model.layers",
        "model.model.layers",
        "language_model.model.layers",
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
    raise RuntimeError("could not locate decoder layers")


def build_tf_inputs(
    processor: Any, sample: dict[str, Any], xy_target: list[float], device: str
) -> tuple[dict[str, torch.Tensor], int, int]:
    """A's image+prompt with B's coordinate string appended (teacher forcing).

    Returns (inputs, prompt_len, full_len). The coordinate region is the
    position range [prompt_len-1, full_len-1).
    """
    img = Image.open(AGENTNET_IMG_DIR / sample["image"]).convert("RGB")
    xn, yn = sample["click_xy_norm"]
    cropped, _, _ = click_aware_crop(img, xn, yn)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": cropped},
                {"type": "text", "text": build_prompt(sample["action"])},
            ],
        }
    ]
    prompt_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    p_inputs = processor(text=[prompt_text], images=[cropped], return_tensors="pt")
    target_ids = processor.tokenizer(
        coord_str(xy_target), return_tensors="pt", add_special_tokens=False
    )["input_ids"]
    input_ids = torch.cat([p_inputs["input_ids"], target_ids], dim=1)
    inputs = {
        "input_ids": input_ids.to(device),
        "attention_mask": torch.ones_like(input_ids).to(device),
        "pixel_values": p_inputs["pixel_values"].to(device),
        "image_grid_thw": p_inputs["image_grid_thw"].to(device),
    }
    return inputs, int(p_inputs["input_ids"].shape[1]), int(input_ids.shape[1])


# --------------------------------------------------------------------------
# hooks
# --------------------------------------------------------------------------
class InterchangeHook:
    """Forward hook applying the DAS interchange patch of das_interchange.py.

    h' = h + P P^T (h_b - h) over `tf_positions`.
    """

    def __init__(self) -> None:
        self.proj: torch.Tensor | None = None  # (d, k) orthonormal
        self.h_b: torch.Tensor | None = None  # (d,) donor, float32
        self.tf_positions: list[int] = []
        self.enabled = False

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        if not self.enabled:
            return None
        hs = output[0]
        idx = self.tf_positions
        h_orig = hs[0, idx, :].float()  # (m, d)
        diff = self.h_b.unsqueeze(0) - h_orig  # type: ignore[union-attr]
        h_new = h_orig + (diff @ self.proj) @ self.proj.t()  # type: ignore[union-attr]
        new_hs = hs.clone()
        new_hs[0, idx, :] = h_new.to(hs.dtype)
        return (new_hs, *output[1:])


class HeadFreezeHook:
    """o_proj forward-pre-hook for the emission layer.

    'record' caches the per-head o_proj input slices at `positions` (clean run);
    'inject' overwrites the slices of `heads` at `positions` with the cached
    values, freezing those heads to their clean-run output. The o_proj input is
    the concatenation of per-head attention outputs, so slice [h*HD:(h+1)*HD]
    is exactly head h's write.
    """

    def __init__(self, head_dim: int) -> None:
        self.head_dim = head_dim
        self.positions: list[int] = []
        self.heads: list[int] = []
        self.mode = "off"  # off / record / inject
        self.cache: torch.Tensor | None = None  # (n_pos, num_heads*head_dim)

    def __call__(self, module: Any, args: Any) -> None:
        if self.mode == "off":
            return None
        x = args[0]  # (B, seq, num_heads * head_dim) — modified in place
        pos = self.positions
        if self.mode == "record":
            self.cache = x[0, pos, :].detach().clone()
            return None
        for h in self.heads:  # inject
            sl = slice(h * self.head_dim, (h + 1) * self.head_dim)
            x[0, pos, sl] = self.cache[:, sl].to(x.dtype)  # type: ignore[index]
        return None


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def read_click(
    out: Any, processor: Any, p_len: int, f_len: int
) -> tuple[tuple[float, float] | None, float]:
    """Argmax-decode the click off the forced coord positions + mean logprob."""
    logits = out.logits[0, p_len - 1 : f_len - 1, :].float()  # (m, V)
    argmax_ids = logits.argmax(dim=-1).tolist()
    text = processor.tokenizer.decode(argmax_ids, skip_special_tokens=True)
    return parse_xy(text), logits


def run_all(
    device: str,
    model: Any,
    processor: Any,
    eval_set: list[dict[str, Any]],
    h_arr: np.ndarray,
    p_das: torch.Tensor,
    layers: Any,
) -> dict[str, Any]:
    """Run the four path-patching conditions over all interchange pairs."""
    pairs = make_eval_pairs(len(eval_set))
    attn = layers[EMIT_LAYER].self_attn
    head_dim = int(getattr(attn, "head_dim", 128))
    num_heads = attn.o_proj.weight.shape[1] // head_dim
    nondriver = [h for h in range(num_heads) if h not in DRIVER_HEADS]
    rng = np.random.default_rng(SPLIT_SEED + 11)
    rand_heads = sorted(
        int(h) for h in rng.choice(nondriver, size=len(DRIVER_HEADS), replace=False)
    )
    print(
        f"EMIT layer L{EMIT_LAYER}: {num_heads} heads, head_dim={head_dim}; "
        f"driver={list(DRIVER_HEADS)} rand={rand_heads}",
        flush=True,
    )

    l19_hook = InterchangeHook()
    l19_hook.proj = p_das
    l27_hook = HeadFreezeHook(head_dim)
    h19 = layers[DAS_LAYER].register_forward_hook(l19_hook)
    h27 = attn.o_proj.register_forward_pre_hook(l27_hook)

    inject_heads = {
        "das_block_drv": list(DRIVER_HEADS),
        "das_block_rand": rand_heads,
    }
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for pi, (a, b) in enumerate(pairs):
        xy_a, xy_b = eval_set[a]["xy_true"], eval_set[b]["xy_true"]
        inputs, p_len, f_len = build_tf_inputs(processor, eval_set[a], xy_b, device)
        coord_pos = list(range(p_len - 1, f_len - 1))
        targets = inputs["input_ids"][0, p_len:f_len]
        l19_hook.h_b = torch.tensor(h_arr[b, DAS_LAYER], dtype=torch.float32, device=device)
        l19_hook.tf_positions = coord_pos
        l27_hook.positions = coord_pos

        per_cond: dict[str, Any] = {}
        for cond in CONDITIONS:  # 'clean' first so the record cache is ready
            l19_hook.enabled = cond != "clean"
            if cond == "clean":
                l27_hook.mode = "record"
            elif cond == "das":
                l27_hook.mode = "off"
            else:
                l27_hook.mode = "inject"
                l27_hook.heads = inject_heads[cond]
            with torch.inference_mode():
                out = model(**inputs, use_cache=False)
            l19_hook.enabled = False
            l27_hook.mode = "off"

            parsed, logits = read_click(out, processor, p_len, f_len)
            logp = torch.log_softmax(logits, dim=-1)
            logprob_b = float(logp[range(len(targets)), targets].mean())
            if parsed is not None:
                to_a = float(np.linalg.norm(np.array(parsed) - np.array(xy_a)))
                to_b = float(np.linalg.norm(np.array(parsed) - np.array(xy_b)))
            else:
                to_a = to_b = float("nan")
            per_cond[cond] = {
                "parsed": parsed is not None,
                "gen": list(parsed) if parsed is not None else None,
                "to_a": to_a,
                "to_b": to_b,
                "success_b": parsed is not None and to_b <= OK_THRESHOLD,
                "logprob_b": logprob_b,
            }
        rows.append({"a": a, "b": b, "xy_a": xy_a, "xy_b": xy_b, "cond": per_cond})
        if (pi + 1) % 40 == 0:
            print(f"  ... {pi + 1}/{len(pairs)} in {time.time() - t0:.0f}s", flush=True)

    h19.remove()
    h27.remove()

    cond_summary: dict[str, Any] = {}
    for cond in CONDITIONS:
        cells = [r["cond"][cond] for r in rows]
        parsed = np.array([c["parsed"] for c in cells], dtype=bool)
        succ = np.array([c["success_b"] for c in cells], dtype=bool)
        to_b = np.array([c["to_b"] for c in cells], dtype=np.float64)
        to_a = np.array([c["to_a"] for c in cells], dtype=np.float64)
        logp_b = np.array([c["logprob_b"] for c in cells], dtype=np.float64)
        cond_summary[cond] = {
            "parse_rate": float(parsed.mean()),
            "success_b_rate": float(succ.mean()),
            "to_b_median": float(np.nanmedian(to_b)),
            "to_a_median": float(np.nanmedian(to_a)),
            "logprob_b_mean": float(logp_b.mean()),
        }
    return {
        "tag": TAG,
        "model_id": BASE_MODEL_ID,
        "das_layer": DAS_LAYER,
        "emit_layer": EMIT_LAYER,
        "k": K,
        "driver_heads": list(DRIVER_HEADS),
        "rand_heads": rand_heads,
        "n_pairs": len(rows),
        "conditions": cond_summary,
        "per_pair": rows,
    }


def print_report(summary: dict[str, Any]) -> None:
    """Print the condition table and the share of the interchange gain kept."""
    cs = summary["conditions"]
    print(
        f"\nN_pairs={summary['n_pairs']}  DAS L{summary['das_layer']} -> "
        f"emit L{summary['emit_layer']}  drivers={summary['driver_heads']}"
    )
    hdr = (
        f"{'condition':<18}{'parse':<8}{'success_B':<12}"
        f"{'to_B_med':<11}{'to_A_med':<11}{'logprob_B':<11}"
    )
    print(hdr)
    print("-" * len(hdr))
    for cond in CONDITIONS:
        c = cs[cond]
        print(
            f"{cond:<18}{c['parse_rate']:<8.3f}{c['success_b_rate']:<12.3f}"
            f"{c['to_b_median']:<11.4f}{c['to_a_median']:<11.4f}"
            f"{c['logprob_b_mean']:<11.3f}"
        )

    clean, das = cs["clean"]["success_b_rate"], cs["das"]["success_b_rate"]
    block = cs["das_block_drv"]["success_b_rate"]
    rand = cs["das_block_rand"]["success_b_rate"]
    span = max(das - clean, 1e-9)
    print("\n=== share of the interchange gain kept ===")
    print(
        f"interchange effect: clean={clean:.3f} -> das={das:.3f} "
        f"(transfer gain {das - clean:+.3f})."
    )
    print(
        f"freezing the selected heads keeps {(block - clean) / span * 100:.0f}% of "
        f"the gain (success_B={block:.3f}); freezing random heads of the same layer keeps "
        f"{(rand - clean) / span * 100:.0f}% ({rand:.3f})."
    )


# --------------------------------------------------------------------------
def main() -> None:
    """Run path patching on one device, or re-print the saved summary."""
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"handle_emission_path_{TAG}.json"

    if "--aggregate" in args:
        if not out_path.exists():
            raise SystemExit(f"no summary at {out_path} — run the experiment first")
        print_report(json.loads(out_path.read_text()))
        return

    device = args[0]
    eval_set, h_arr = load_eval_set()

    p_path = OUT_DIR / f"das_interchange_{TAG}_L{DAS_LAYER}_das_k{K}_P.npz"
    if not p_path.exists():
        raise SystemExit(
            f"missing DAS subspace {p_path} — run das_interchange.py {DAS_LAYER}:das:{K} first"
        )
    print(f"loading L{DAS_LAYER} k{K} DAS subspace: {p_path}", flush=True)
    p_das = torch.tensor(np.load(p_path)["P"].astype(np.float32), device=device)  # (d, k)

    print(f"loading {BASE_MODEL_ID} on {device} ...", flush=True)
    processor = AutoProcessor.from_pretrained(
        BASE_MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID, dtype=DTYPE, device_map=device, attn_implementation="eager"
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = get_decoder_layers(model)

    summary = run_all(device, model, processor, eval_set, h_arr, p_das, layers)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_path}", flush=True)
    print_report(summary)


if __name__ == "__main__":
    main()
