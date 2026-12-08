#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

usage() {
    cat <<'EOF'
Usage: register.sh --root DATASET_ROOT [options]

Estimate per-tooth rigid ICP rotations from slot-indexed single_before and
single_after meshes. The aligned pretreatment meshes and [32, 3, 3] R.T
targets are written separately; a JSON manifest records every tooth status.

Options:
  --root DIR               Dataset root (or set SSMT_DATA_ROOT)
  --before DIR             Override single_before input
  --after DIR              Override single_after input
  --aligned-output DIR     Override aligned mesh output (default: ROOT/aligned_before)
  --matrix-output DIR      Override matrix output (default: ROOT/rotation_matrix)
  --manifest FILE          Override manifest (default: ROOT/registration_manifest.json)
  --index-file FILE        Optional case-ID list; otherwise scan single_before
  --python PATH            Python interpreter (default: python)
  --workers N              Worker processes (default: 16)
  --num-teeth N            Tooth slots per case (default: 32)
  --threshold X            ICP convergence threshold (default: 1e-5)
  --max-iterations N       ICP iteration limit (default: 20)
  --overwrite              Replace existing case outputs
  -h, --help               Show this message
EOF
}

dataset_root="${SSMT_DATA_ROOT:-}"
before_dir=""
after_dir=""
aligned_output=""
matrix_output=""
manifest=""
index_file=""
python_bin="${PYTHON_BIN:-python}"
workers=16
num_teeth=32
threshold=1e-5
max_iterations=20
overwrite=false

while (($#)); do
    case "$1" in
        --root) dataset_root="$2"; shift 2 ;;
        --before) before_dir="$2"; shift 2 ;;
        --after) after_dir="$2"; shift 2 ;;
        --aligned-output) aligned_output="$2"; shift 2 ;;
        --matrix-output) matrix_output="$2"; shift 2 ;;
        --manifest) manifest="$2"; shift 2 ;;
        --index-file) index_file="$2"; shift 2 ;;
        --python) python_bin="$2"; shift 2 ;;
        --workers) workers="$2"; shift 2 ;;
        --num-teeth) num_teeth="$2"; shift 2 ;;
        --threshold) threshold="$2"; shift 2 ;;
        --max-iterations) max_iterations="$2"; shift 2 ;;
        --overwrite) overwrite=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "${dataset_root}" ]]; then
    echo "--root is required (or set SSMT_DATA_ROOT)" >&2
    usage >&2
    exit 2
fi

before_dir="${before_dir:-${dataset_root}/single_before}"
after_dir="${after_dir:-${dataset_root}/single_after}"
aligned_output="${aligned_output:-${dataset_root}/aligned_before}"
matrix_output="${matrix_output:-${dataset_root}/rotation_matrix}"
manifest="${manifest:-${dataset_root}/registration_manifest.json}"

optional_args=()
if [[ -n "${index_file}" ]]; then
    optional_args+=(--index-file "${index_file}")
fi
if [[ "${overwrite}" == true ]]; then
    optional_args+=(--overwrite)
fi

"${python_bin}" "${REPO_ROOT}/data_preprocess/register.py" \
    --before "${before_dir}" \
    --after "${after_dir}" \
    --aligned-output "${aligned_output}" \
    --matrix-output "${matrix_output}" \
    --manifest "${manifest}" \
    --workers "${workers}" \
    --num-teeth "${num_teeth}" \
    --threshold "${threshold}" \
    --max-iterations "${max_iterations}" \
    "${optional_args[@]}"
