#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}

LEFT_FILE="/yourpath/left/*.png"
RIGHT_FILE="/yourpath/right/*.png"
OUT_DIR="/yourpath/result_trt_int8"
MODEL_DIR="/yourpath/int8_engine_dir"
CFG_FILE=""
GET_PC=0
INTRINSIC_FILE=""
DENOISE_CLOUD=0
IMAGE_HEIGHT=0
IMAGE_WIDTH=0

usage() {
  echo "Usage: bash scripts/run_infer_trt_int8.sh [options]"
  echo "Options:"
  echo "  --left_file PATH/PATTERN      Left image path or wildcard pattern"
  echo "  --right_file PATH/PATTERN     Right image path or wildcard pattern"
  echo "  --out_dir DIR                 Output directory"
  echo "  --model_dir DIR               INT8 engine directory"
  echo "  --cfg_file FILE               Optional explicit onnx.yaml path"
  echo "  --get_pc 0|1                  Save point cloud output"
  echo "  --intrinsic_file FILE         Camera parameter file for point cloud mode"
  echo "  --denoise_cloud 0|1           Denoise the point cloud"
  echo "  --image_height INT            Optional forced input height"
  echo "  --image_width INT             Optional forced input width"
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
    --cfg_file)
      CFG_FILE="$2"; shift 2 ;;
    --get_pc)
      GET_PC="$2"; shift 2 ;;
    --intrinsic_file)
      INTRINSIC_FILE="$2"; shift 2 ;;
    --denoise_cloud)
      DENOISE_CLOUD="$2"; shift 2 ;;
    --image_height)
      IMAGE_HEIGHT="$2"; shift 2 ;;
    --image_width)
      IMAGE_WIDTH="$2"; shift 2 ;;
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

if { [[ "${IMAGE_HEIGHT}" != "0" ]] && [[ "${IMAGE_WIDTH}" == "0" ]]; } || \
   { [[ "${IMAGE_HEIGHT}" == "0" ]] && [[ "${IMAGE_WIDTH}" != "0" ]]; }; then
  echo "ERROR: --image_height and --image_width must be set together"
  exit 1
fi

CMD=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/run_demo_tensorrt.py"
  --model_dir "${MODEL_DIR}"
  --left_file "${LEFT_FILE}"
  --right_file "${RIGHT_FILE}"
  --out_dir "${OUT_DIR}"
  --get_pc "${GET_PC}"
  --denoise_cloud "${DENOISE_CLOUD}"
)

if [[ -n "${CFG_FILE}" ]]; then
  CMD+=(--cfg_file "${CFG_FILE}")
fi

if [[ -n "${INTRINSIC_FILE}" ]]; then
  CMD+=(--intrinsic_file "${INTRINSIC_FILE}")
fi

if [[ "${IMAGE_HEIGHT}" != "0" && "${IMAGE_WIDTH}" != "0" ]]; then
  CMD+=(--image_height "${IMAGE_HEIGHT}" --image_width "${IMAGE_WIDTH}")
fi

echo "Running INT8 TensorRT inference:"
printf '%q ' "${CMD[@]}"
echo
"${CMD[@]}"
