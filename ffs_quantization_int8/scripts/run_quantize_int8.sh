#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}

ONNX_DIR="/yourpath/onnx_dir"
SAVE_DIR="/yourpath/int8_engine_dir"
LEFT_FILE="/yourpath/left/*.png"
RIGHT_FILE="/yourpath/right/*.png"
NUM_CALIB=0
WORKSPACE_GB=6
FORCE_REBUILD=1
WARMUP=3
SAVE_OUTPUTS=1
EVAL_OUT_DIR="/yourpath/eval_out"

usage() {
  echo "Usage: bash scripts/run_quantize_int8.sh [options]"
  echo "Options:"
  echo "  --onnx_dir DIR           Source ONNX directory"
  echo "  --save_dir DIR           Output directory for INT8 engines"
  echo "  --left_file PATTERN      Left calibration or evaluation images"
  echo "  --right_file PATTERN     Right calibration or evaluation images"
  echo "  --num_calib N            Number of calibration samples, 0 means all"
  echo "  --workspace_gb N         TensorRT workspace size in GB"
  echo "  --force_rebuild 0|1      Ignore existing calibration cache"
  echo "  --warmup N               Number of warmup iterations before evaluation"
  echo "  --save_outputs 0|1       Save FP/INT8 disparity maps and diff visualizations"
  echo "  --eval_out_dir DIR       Evaluation output directory"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --onnx_dir)
      ONNX_DIR="$2"; shift 2 ;;
    --save_dir)
      SAVE_DIR="$2"; shift 2 ;;
    --left_file)
      LEFT_FILE="$2"; shift 2 ;;
    --right_file)
      RIGHT_FILE="$2"; shift 2 ;;
    --num_calib)
      NUM_CALIB="$2"; shift 2 ;;
    --workspace_gb)
      WORKSPACE_GB="$2"; shift 2 ;;
    --force_rebuild)
      FORCE_REBUILD="$2"; shift 2 ;;
    --warmup)
      WARMUP="$2"; shift 2 ;;
    --save_outputs)
      SAVE_OUTPUTS="$2"; shift 2 ;;
    --eval_out_dir)
      EVAL_OUT_DIR="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "Unknown argument: $1"
      usage
      exit 1 ;;
  esac
done

BUILD_CMD=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/quantize_trt_int8.py"
  --onnx_dir "${ONNX_DIR}"
  --save_dir "${SAVE_DIR}"
  --left_file "${LEFT_FILE}"
  --right_file "${RIGHT_FILE}"
  --num_calib "${NUM_CALIB}"
  --workspace_gb "${WORKSPACE_GB}"
  --force_rebuild "${FORCE_REBUILD}"
)

EVAL_CMD=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/evaluate_trt_int8.py"
  --fp_engine_dir "${ONNX_DIR}"
  --int8_engine_dir "${SAVE_DIR}"
  --left_file "${LEFT_FILE}"
  --right_file "${RIGHT_FILE}"
  --out_dir "${EVAL_OUT_DIR}"
  --warmup "${WARMUP}"
  --save_outputs "${SAVE_OUTPUTS}"
)

echo "Running INT8 build:"
printf '%q ' "${BUILD_CMD[@]}"
echo
"${BUILD_CMD[@]}"

echo "Running INT8 evaluation:"
printf '%q ' "${EVAL_CMD[@]}"
echo
"${EVAL_CMD[@]}"
