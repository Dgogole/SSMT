#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

usage() {
    cat <<'EOF'
Usage: remesh.sh --root DATASET_ROOT [options]

Run the production mesh pipeline on pretreatment meshes only:
  single_before -> manifold_before -> simplify_before -> remesh_before

Options:
  --root DIR               Dataset root (or set SSMT_DATA_ROOT)
  --input DIR              Override single_before input
  --work-dir DIR           Override intermediate directory (default: ROOT/my_process)
  --output DIR             Override remesh_before output
  --python PATH            Python interpreter (default: python)
  --manifold-bin PATH      Manifold executable
  --workers N              Manifold/simplify workers (default: 16)
  --maps-workers N         MAPS workers (default: 32)
  --resolution-scale X     Manifold resolution multiplier (default: 1.2)
  --target-faces N         Simplified face count (default: 256)
  --aggressiveness N       pyfqmr aggressiveness (default: 7)
  --base-size N            MAPS base face count (default: 256)
  --depth N                MAPS upsampling depth (default: 3)
  --timeout SECONDS        MAPS decimation timeout (default: 20)
  --seed N                 Global deterministic seed (default: 42)
  --overwrite              Replace validated existing outputs
  -h, --help               Show this message
EOF
}

dataset_root="${SSMT_DATA_ROOT:-}"
input_dir=""
work_dir=""
output_dir=""
python_bin="${PYTHON_BIN:-python}"
manifold_bin="${REPO_ROOT}/Manifold/build/manifold"
workers=16
maps_workers=32
resolution_scale=1.2
target_faces=256
aggressiveness=7
base_size=256
depth=3
timeout=20
seed=42
overwrite=false

while (($#)); do
    case "$1" in
        --root) dataset_root="$2"; shift 2 ;;
        --input) input_dir="$2"; shift 2 ;;
        --work-dir) work_dir="$2"; shift 2 ;;
        --output) output_dir="$2"; shift 2 ;;
        --python) python_bin="$2"; shift 2 ;;
        --manifold-bin) manifold_bin="$2"; shift 2 ;;
        --workers) workers="$2"; shift 2 ;;
        --maps-workers) maps_workers="$2"; shift 2 ;;
        --resolution-scale) resolution_scale="$2"; shift 2 ;;
        --target-faces) target_faces="$2"; shift 2 ;;
        --aggressiveness) aggressiveness="$2"; shift 2 ;;
        --base-size) base_size="$2"; shift 2 ;;
        --depth) depth="$2"; shift 2 ;;
        --timeout) timeout="$2"; shift 2 ;;
        --seed) seed="$2"; shift 2 ;;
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

input_dir="${input_dir:-${dataset_root}/single_before}"
work_dir="${work_dir:-${dataset_root}/my_process}"
output_dir="${output_dir:-${dataset_root}/remesh_before}"
manifold_dir="${work_dir}/manifold_before"
simplify_dir="${work_dir}/simplify_before"

overwrite_args=()
if [[ "${overwrite}" == true ]]; then
    overwrite_args+=(--overwrite)
fi

echo "[1/3] Repairing pretreatment meshes with Manifold"
"${python_bin}" "${REPO_ROOT}/data_preprocess/manifold.py" \
    --input "${input_dir}" \
    --output "${manifold_dir}" \
    --manifold-bin "${manifold_bin}" \
    --resolution-scale "${resolution_scale}" \
    --workers "${workers}" \
    "${overwrite_args[@]}"

echo "[2/3] Simplifying pretreatment meshes"
"${python_bin}" "${REPO_ROOT}/data_preprocess/simplify.py" \
    --input "${manifold_dir}" \
    --output "${simplify_dir}" \
    --target-faces "${target_faces}" \
    --aggressiveness "${aggressiveness}" \
    --preserve-border \
    --workers "${workers}" \
    "${overwrite_args[@]}"

echo "[3/3] Applying deterministic MAPS remeshing"
"${python_bin}" "${REPO_ROOT}/data_preprocess/datagen_maps.py" \
    --input "${simplify_dir}" \
    --output "${output_dir}" \
    --base-size "${base_size}" \
    --depth "${depth}" \
    --timeout "${timeout}" \
    --seed "${seed}" \
    --workers "${maps_workers}" \
    "${overwrite_args[@]}"
