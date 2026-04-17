#!/usr/bin/env bash
set -euo pipefail

# ==========================
# Inference configuration
# ==========================
# Replace /yourpath with your local path before running.

LEFT_FILE="/yourpath/left/*.png"
RIGHT_FILE="/yourpath/right/*.png"
OUT_DIR="/yourpath/result"

MODEL_DIR="/yourpath/model_best_bp2_serialize.pth"
GET_PC=0
INTRINSIC_FILE=""
DENOISE_CLOUD=0
VALID_ITERS=8
MAX_DISP=192
SCALE=1

PYTHON_BIN=${PYTHON_BIN:-python}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
INFER_SCRIPT="${SCRIPT_DIR}/scripts/run_demo.py"

usage() {
  echo "Usage: bash run_infer_stereo.sh [options]"
  echo "Options:"
  echo "  --left_file PATH/PATTERN      Left image path or wildcard pattern"
  echo "  --right_file PATH/PATTERN     Right image path or wildcard pattern"
  echo "  --out_dir DIR                 Output directory"
  echo "  --model_dir FILE              Model checkpoint path"
  echo "  --get_pc 0|1                  Save point cloud output, default: 0"
  echo "  --intrinsic_file FILE         Camera parameter file, required when get_pc=1"
  echo "  --denoise_cloud 0|1           Denoise the point cloud, default: 0"
  echo "  --valid_iters N               Number of refinement iterations, default: 8"
  echo "  --max_disp N                  Maximum disparity, default: 192"
  echo "  --scale FLOAT                 Input resize scale, default: 1.0"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --left_file)
      LEFT_FILE="$2"; shift 2 ;;
    --right_file)
      RIGHT_FILE="$2"; shift 2 ;;
    --out_dir)
      OUT_DIR="$2"; shift 2 ;;
    --model_dir)
      MODEL_DIR="$2"; shift 2 ;;
    --get_pc)
      GET_PC="$2"; shift 2 ;;
    --intrinsic_file)
      INTRINSIC_FILE="$2"; shift 2 ;;
    --denoise_cloud)
      DENOISE_CLOUD="$2"; shift 2 ;;
    --valid_iters)
      VALID_ITERS="$2"; shift 2 ;;
    --max_disp)
      MAX_DISP="$2"; shift 2 ;;
    --scale)
      SCALE="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1"
      usage
      exit 1 ;;
  esac
done

if [[ "${GET_PC}" == "1" && -z "${INTRINSIC_FILE}" ]]; then
  echo "ERROR: --intrinsic_file is required when --get_pc=1"
  exit 1
fi

mkdir -p "${OUT_DIR}"

CMD=(
  "${PYTHON_BIN}" "${INFER_SCRIPT}"
  --model_dir "${MODEL_DIR}"
  --left_file "${LEFT_FILE}"
  --right_file "${RIGHT_FILE}"
  --out_dir "${OUT_DIR}"
  --get_pc "${GET_PC}"
  --denoise_cloud "${DENOISE_CLOUD}"
  --valid_iters "${VALID_ITERS}"
  --max_disp "${MAX_DISP}"
  --scale "${SCALE}"
)

if [[ -n "${INTRINSIC_FILE}" ]]; then
  CMD+=(--intrinsic_file "${INTRINSIC_FILE}")
fi

printf 'Running command:\n%s\n' "${CMD[*]}"
"${CMD[@]}"
