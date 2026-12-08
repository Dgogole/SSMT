#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
cd "$repo_root"

ckpts=${CKPTS:?Set CKPTS to the SSMT checkpoint to evaluate}
python_bin=${PYTHON_BIN:-python}
run_id=${RUN_ID:-original_seed42_$(date +%Y%m%d_%H%M%S)}
export CUDA_VISIBLE_DEVICES=${GPU_IDS:-0}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/ssmt-matplotlib-cache}

exec "$python_bin" main.py \
    --config "${CFG:-config/SSMT.yaml}" \
    --seed "${SEED:-42}" \
    --num_workers "${NUM_WORKERS:-4}" \
    --save_root "${SAVE_ROOT:-experiments}" \
    --exp_name "${EXP_NAME:-ssmt_test}" \
    --run_id "$run_id" \
    --encoder_ckpts "${ENCODER_CKPTS:-}" \
    --ckpts "$ckpts" \
    --test \
    "$@"
