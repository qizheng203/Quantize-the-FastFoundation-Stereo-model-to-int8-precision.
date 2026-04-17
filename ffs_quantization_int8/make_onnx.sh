#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="/yourpath/model_best_bp2_serialize.pth"
HEIGHT=480
WIDTH=640
SAVE_PATH="/yourpath/onnx_export"
VALID_ITERS=8
MAX_DISP=192

PYTHON_BIN=${PYTHON_BIN:-python}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EXPORT_SCRIPT="${SCRIPT_DIR}/scripts/make_onnx.py"

usage() {
  echo "Usage: bash run_export_onnx_checked.sh [options]"
  echo ""
  echo "Options:"
  echo "  --model_dir FILE     Model checkpoint path"
  echo "  --height INT         Export height, must be divisible by 32"
  echo "  --width INT          Export width, must be divisible by 32"
  echo "  --save_path DIR      Output directory for ONNX files"
  echo "  --valid_iters INT    Number of refinement iterations"
  echo "  --max_disp INT       Maximum disparity"
  echo "  -h, --help           Show help"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model_dir)
      MODEL_DIR="$2"
      shift 2
      ;;
    --height)
      HEIGHT="$2"
      shift 2
      ;;
    --width)
      WIDTH="$2"
      shift 2
      ;;
    --save_path)
      SAVE_PATH="$2"
      shift 2
      ;;
    --valid_iters)
      VALID_ITERS="$2"
      shift 2
      ;;
    --max_disp)
      MAX_DISP="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      usage
      exit 1
      ;;
  esac
done

# if (( HEIGHT % 32 != 0 )); then
#   echo "ERROR: --height must be divisible by 32, got ${HEIGHT}"
#   exit 1
# fi

# if (( WIDTH % 32 != 0 )); then
#   echo "ERROR: --width must be divisible by 32, got ${WIDTH}"
#   exit 1
# fi

mkdir -p "${SAVE_PATH}"

CMD=(
  "${PYTHON_BIN}" "${EXPORT_SCRIPT}"
  --model_dir "${MODEL_DIR}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
  --save_path "${SAVE_PATH}"
  --valid_iters "${VALID_ITERS}"
  --max_disp "${MAX_DISP}"
  --check_onnx 1
  --check_with_onnxruntime 1
)

echo "Running command:"
printf '%q ' "${CMD[@]}"
echo

"${CMD[@]}"
