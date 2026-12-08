#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "${script_dir}/../.." && pwd)
python_bin=${PYTHON_BIN:-python}

if (( $# == 0 )); then
    echo "Usage: $0 --mesh-before DIR --mesh-aligned DIR --pcd-before DIR --pcd-aligned DIR [options]" >&2
    echo "Set PYTHON_BIN to select a Python interpreter." >&2
    exec "${python_bin}" "${repo_root}/data_preprocess/get_pointcloud.py" --help
fi

exec "${python_bin}" "${repo_root}/data_preprocess/get_pointcloud.py" "$@"
