"""Select the top-k heads of an attribution file and write an ablation specification.

Reads an attribution JSON written by scripts/heads/atp_attribution.py, picks the
top-K heads by mean absolute score, and writes the ablation-spec JSON consumed by
scripts/heads/head_ablation.py.

Usage:
    uv run python scripts/heads/select_top_heads.py \
        --atp-json results/artifacts/atp_attribution/atp_qwen25vl_3b_probe_L24_n{n_positions}.json \
        --out-json results/artifacts/atp_attribution/ablation_spec_qwen25vl_3b_L24.json \
        --k 5 \
        [--digit-atp-json ...]   # second attribution file (digit-logit loss) for the control set

Output schema (consumed by head_ablation.py --ablation-json):
    {
      "probe_writing_top1": [[L, H]],
      "probe_writing_top3": [[L, H], ...],
      "probe_writing_top5": [[L, H], ...],
      "digit_logit_top5":   [[L, H], ...],   # only if --digit-atp-json is given
      "random_5":           [[L, H], ...]    # seeded random heads over (n_layers, n_heads)
    }
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def top_k_heads(atp_json: Path, k: int) -> list[list[int]]:
    d = json.loads(atp_json.read_text())
    rows = d["by_atp_abs"][:k]
    return [[int(r["layer"]), int(r["head"])] for r in rows]


def seeded_random_heads(n_layers: int, n_heads: int, k: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    pool = [(L, h) for L in range(n_layers) for h in range(n_heads)]
    picked = rng.sample(pool, k)
    return [[L, h] for L, h in picked]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--atp-json",
        type=Path,
        required=True,
        help="attribution JSON with probe-direction loss (defines probe-writing heads)",
    )
    ap.add_argument(
        "--digit-atp-json",
        type=Path,
        default=None,
        help="optional second attribution JSON with digit-logit loss (defines control set)",
    )
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--random-seed", type=int, default=0)
    args = ap.parse_args()

    d_probe = json.loads(args.atp_json.read_text())
    n_layers = int(d_probe["num_layers"])
    n_heads = int(d_probe["num_heads"])

    spec: dict[str, list[list[int]]] = {}
    probe_top = top_k_heads(args.atp_json, args.k)
    for j in (1, 3, args.k):
        spec[f"probe_writing_top{j}"] = probe_top[:j]
    if args.digit_atp_json is not None:
        spec[f"digit_logit_top{args.k}"] = top_k_heads(args.digit_atp_json, args.k)
    spec[f"random_{args.k}"] = seeded_random_heads(n_layers, n_heads, args.k, args.random_seed)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(spec, indent=2))
    print(f"wrote {args.out_json}")
    for k, v in spec.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
