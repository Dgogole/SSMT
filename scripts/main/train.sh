#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
cd "$repo_root"

seed=${SEED:-42}
experiment_id=${EXPERIMENT_ID:-SSMT_original}
run_id=${RUN_ID:-${experiment_id}_seed${seed}_$(date +%Y%m%d_%H%M%S)}
gpu_ids=${GPU_IDS:-0,1}
IFS=',' read -r -a gpu_list <<< "$gpu_ids"
num_processes=${NUM_PROCESSES:-${NUM_GPUS:-${#gpu_list[@]}}}
python_bin=${PYTHON_BIN:-python}
accelerate_bin=${ACCELERATE_BIN:-accelerate}
encoder_ckpts=${ENCODER_CKPTS:?Set ENCODER_CKPTS to the pretrained MeshMAE checkpoint}
cpu_set=${CPUSET:-}

export CUDA_VISIBLE_DEVICES="$gpu_ids"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/ssmt-matplotlib-cache}

args=(
    main.py --config "${CFG:-config/SSMT.yaml}"
    --seed "$seed" --num_workers "${NUM_WORKERS:-16}"
    --prefetch_factor 2 --persistent_workers
    --val_freq "${VAL_FREQ:-5}" --save_freq "${SAVE_FREQ:-5}"
    --save_root "${SAVE_ROOT:-experiments}" --exp_name "${EXP_NAME:-ssmt}"
    --run_id "$run_id"
    --encoder_ckpts "$encoder_ckpts"
)

if (( num_processes > 1 )); then
    cmd=("$accelerate_bin" launch --multi_gpu --num_processes="$num_processes"
        --num_machines=1 --mixed_precision="${MIXED_PRECISION:-bf16}"
        --dynamo_backend=no "${args[@]}" "$@")
else
    export ACCELERATE_MIXED_PRECISION=${MIXED_PRECISION:-no}
    cmd=("$python_bin" "${args[@]}" "$@")
fi

if [[ -n "$cpu_set" ]]; then
    exec taskset -c "$cpu_set" "${cmd[@]}"
fi
exec "${cmd[@]}"
