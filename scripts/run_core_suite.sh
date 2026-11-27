#!/usr/bin/env bash
# Core intervention suite for one checkpoint x dataset configuration.
#
# Runs, at the handle layer (VLM_GS_LAYER) and the readout layer (VLM_GS_PROBE_LAYER)
# of the configuration file, the cells below; three AgentNet configurations depart
# from the list as noted:
#   probe-direction steering   baseline gt:10 gt:1 probe:10 random:10 wrong:10
#                              (OS-Atlas on AgentNet: baseline probe:10 wrong:10)
#   routing basis              fit_routing_basis.py --train-p
#   DAS interchange            none das:32 das:2 probe:2 random:32 placebo:32
#   subspace erasure           baseline amnesic rand2 dasamnesic dasrank2 dasrand32
#                              (no dasrand32 for Qwen2.5-VL-3B and OS-Atlas on AgentNet;
#                              baseline cell with eager attention for Qwen2.5-VL-7B and
#                              -3B on AgentNet)
#   routing writes             baseline oracle probecoord directhidden
#   routing controls           oraclepe routedrand
#   output-side tests          margin forcedchoice
# The collection run of scripts/collection/collect_states_and_probe.py must exist for
# the configuration's tag.
#
# Bases. With
#   USE_SAVED_BASES=1
# the routing-basis step is skipped and the interchange `das` cells evaluate the saved P
# files in <results>/artifacts/probe/.
#
# Attention backend and cohort of each call. The five scripts with a backend option
# are called with an explicit VLM_GS_ATTN, sdpa unless the configuration file says
# otherwise through four runner-only variables:
#   SUITE_STEER_CELLS               steering cells run on the full task set
#                                   (default: gt:10 gt:1 probe:10 random:10 wrong:10)
#   SUITE_INTERCHANGE_EAGER_CELLS   interchange cells run with eager attention, in a
#                                   call of their own (default: none)
#   SUITE_ERASURE_BASELINE_ATTN     backend of the erasure script's own baseline cell
#                                   (default: sdpa)
#   SUITE_ERASURE_CELLS             erasure edits
#                                   (default: amnesic rand2 dasamnesic dasrank2 dasrand32)
# A VLM_GS_ATTN set in the calling shell is ignored by the suite.
#
# With VLM_GS_SEED other than 0 only the routing steps run:
# their files carry a _seed suffix, whereas the steering, interchange, erasure and
# output-side files do not and would be overwritten.
#
# Usage:
#   bash scripts/run_core_suite.sh configs/qwen25vl_7b.env [device=cuda:0]
#   USE_SAVED_BASES=1 bash scripts/run_core_suite.sh configs/qwen25vl_7b.env
#   VLM_GS_SEED=1 bash scripts/run_core_suite.sh configs/qwen25vl_7b.env   # routing seed 1
#   PYTHON=/path/to/env/bin/python bash scripts/run_core_suite.sh ...      # interpreter override
# The configuration is read inside this script and does not change the calling
# shell. A failing step is reported and the next step still runs; the exit status is
# 1 if any step failed.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

CONFIG="${1:?usage: run_core_suite.sh <config.env> [device]}"
DEV="${2:-cuda:0}"
set -a
# shellcheck disable=SC1090
source "$CONFIG" || exit 1
set +a
export VLM_GS_SEED="${VLM_GS_SEED:-0}"
read -r -a PY <<<"${PYTHON:-uv run python}"

LAYER="${VLM_GS_LAYER:?VLM_GS_LAYER is not set by $CONFIG}"
# the results directory as the scripts resolve it (src/probe_handle/paths.py)
AP="${VLM_GS_RESULTS:-${VLM_GS_ROOT:-$PWD}/results}/artifacts/probe"
SEED_SFX=""
[[ "$VLM_GS_SEED" != "0" ]] && SEED_SFX="_seed${VLM_GS_SEED}"
mkdir -p "$AP"

BUNDLE="$AP/refined_correction_${VLM_GS_TAG}_subspace_L${LAYER}_k32${SEED_SFX}.npz"
BASIS_K32="$AP/das_interchange_${VLM_GS_TAG}_L${LAYER}_das_k32_P.npz"
BASIS_K2="$AP/das_interchange_${VLM_GS_TAG}_L${LAYER}_das_k2_P.npz"
BASES=("$BUNDLE")
[[ "$VLM_GS_SEED" == "0" ]] && BASES+=("$BASIS_K32" "$BASIS_K2")
if [[ "${USE_SAVED_BASES:-0}" == "1" ]]; then
  for f in "${BASES[@]}"; do
    [[ -f "$f" ]] || { echo "USE_SAVED_BASES=1 but $f is missing" >&2; exit 1; }
  done
else
  for f in "${BASES[@]}"; do
    if [[ -f "$f" ]]; then
      echo "$f exists and would be overwritten by a refit." >&2
      echo "Set USE_SAVED_BASES=1 to evaluate the saved bases, or move the file away to refit." >&2
      exit 1
    fi
  done
fi

FAILED=()
run_step() { # name cmd...
  local name="$1"; shift
  echo "[$(date)] == $name"
  if ! "$@"; then
    echo "[$(date)] FAILED: $name" >&2
    FAILED+=("$name")
  fi
}

echo "[$(date)] === core suite: $VLM_GS_TAG L${LAYER} / readout L${VLM_GS_PROBE_LAYER} seed ${VLM_GS_SEED} on $DEV ==="

# per-call plan (runner-only variables of the configuration file)
read -r -a STEER_CELLS <<<"${SUITE_STEER_CELLS:-gt:10 gt:1 probe:10 random:10 wrong:10}"
read -r -a IC_EAGER <<<"${SUITE_INTERCHANGE_EAGER_CELLS:-}"
IC_SDPA=()
for c in none:0 das:32 das:2 probe:2 random:32 placebo:32; do
  [[ " ${IC_EAGER[*]:-} " == *" $c "* ]] || IC_SDPA+=("$c")
done
ERASE_BASE_ATTN="${SUITE_ERASURE_BASELINE_ATTN:-sdpa}"
read -r -a ERASE_CELLS <<<"${SUITE_ERASURE_CELLS:-amnesic rand2 dasamnesic dasrank2 dasrand32}"
SDPA=(env VLM_GS_ATTN=sdpa)
EAGER=(env VLM_GS_ATTN=eager)

if [[ "$VLM_GS_SEED" == "0" ]]; then
  run_step "steering (sdpa)" "${SDPA[@]}" "${PY[@]}" scripts/steering_erasure/probe_direction_steering.py "$DEV" \
    baseline "${STEER_CELLS[@]/#/${LAYER}:}"
  run_step "steering table" "${PY[@]}" scripts/steering_erasure/probe_direction_steering.py "$DEV" --aggregate
fi

if [[ "${USE_SAVED_BASES:-0}" != "1" ]]; then
  run_step "routing basis (sdpa)" "${SDPA[@]}" "${PY[@]}" scripts/routing/fit_routing_basis.py "$DEV" --train-p
fi

if [[ "$VLM_GS_SEED" == "0" ]]; then
  if [[ "${USE_SAVED_BASES:-0}" == "1" ]]; then
    export VLM_GS_DAS_BASIS_DIR="$AP"
  fi
  if [[ ${#IC_SDPA[@]} -gt 0 ]]; then
    run_step "interchange (sdpa: ${IC_SDPA[*]})" "${SDPA[@]}" "${PY[@]}" scripts/das/das_interchange.py "$DEV" \
      "${IC_SDPA[@]/#/${LAYER}:}"
  fi
  if [[ ${#IC_EAGER[@]} -gt 0 ]]; then
    run_step "interchange (eager: ${IC_EAGER[*]})" "${EAGER[@]}" "${PY[@]}" scripts/das/das_interchange.py "$DEV" \
      "${IC_EAGER[@]/#/${LAYER}:}"
  fi
  run_step "interchange table" "${PY[@]}" scripts/das/das_interchange.py "$DEV" --aggregate

  run_step "erasure baseline ($ERASE_BASE_ATTN)" env VLM_GS_ATTN="$ERASE_BASE_ATTN" "${PY[@]}" \
    scripts/steering_erasure/subspace_erasure.py "$DEV" baseline
  run_step "erasure edits (sdpa)" "${SDPA[@]}" "${PY[@]}" scripts/steering_erasure/subspace_erasure.py "$DEV" \
    "${ERASE_CELLS[@]/#/${LAYER}:}"
  run_step "erasure table" "${PY[@]}" scripts/steering_erasure/subspace_erasure.py "$DEV" --aggregate
fi

run_step "routing writes (sdpa)" "${SDPA[@]}" "${PY[@]}" scripts/routing/routing_writes.py "$DEV" \
  baseline oracle probecoord directhidden
run_step "routing writes table" "${PY[@]}" scripts/routing/routing_writes.py "$DEV" --aggregate

run_step "routing controls" "${PY[@]}" scripts/routing/routing_controls.py "$DEV" \
  oraclepe routedrand
run_step "routing controls table" "${PY[@]}" scripts/routing/routing_controls.py "$DEV" --aggregate

if [[ "$VLM_GS_SEED" == "0" ]]; then
  run_step "output-side tests" "${PY[@]}" scripts/decoding/sampling_margin_forced_choice.py "$DEV" \
    margin forcedchoice
  run_step "output-side table" "${PY[@]}" scripts/decoding/sampling_margin_forced_choice.py "$DEV" --aggregate
fi

if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "[$(date)] === core suite: ${#FAILED[@]} step(s) failed for $VLM_GS_TAG: ${FAILED[*]} ===" >&2
  exit 1
fi
echo "[$(date)] === core suite done: $VLM_GS_TAG ==="
