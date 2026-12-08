#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
cd "$repo_root"

export CUDA_VISIBLE_DEVICES=${GPU_IDS:-0,1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/ssmt-matplotlib-cache}
python_bin=${PYTHON_BIN:-python}

exec "$python_bin" pretrain.py \
    --config "${CFG:-config/pretrain.yaml}" \
    --seed "${SEED:-42}" \
    --num_workers "${NUM_WORKERS:-4}" \
    --save_root "${SAVE_ROOT:-experiments}" \
    --exp_name "${EXP_NAME:-ssmt_pretrain}" \
    "$@"
