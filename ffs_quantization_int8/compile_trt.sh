#!/usr/bin/env bash
set -euo pipefail

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ONNX_DIR="/yourpath/onnx_dir"

echo -e "${GREEN}Starting ONNX simplification and TensorRT engine build...${NC}"

# ==================== Step 1: onnxsim ====================
echo -e "${YELLOW}Running onnxsim on both models...${NC}"

onnxsim "${ONNX_DIR}/feature_runner.onnx" "${ONNX_DIR}/feature_runner_simp.onnx"

echo -e "${GREEN}feature_runner simplification finished.${NC}"

onnxsim "${ONNX_DIR}/post_runner.onnx" "${ONNX_DIR}/post_runner_simp.onnx"

echo -e "${GREEN}post_runner simplification finished.${NC}"

# ==================== Step 2: trtexec build ====================
TRTEXEC="trtexec"   # Set a full path here if trtexec is not in PATH.

"${TRTEXEC}" \
    --onnx="${ONNX_DIR}/feature_runner_simp.onnx" \
    --saveEngine="${ONNX_DIR}/feature_runner.engine" \
    --fp16 \
    --useCudaGraph

"${TRTEXEC}" \
    --onnx="${ONNX_DIR}/post_runner_simp.onnx" \
    --saveEngine="${ONNX_DIR}/post_runner.engine" \
    --fp16 \
    --useCudaGraph

echo -e "${GREEN}All TensorRT engines were built successfully.${NC}"
echo -e "Generated engine files:"
echo "  ${ONNX_DIR}/feature_runner.engine"
echo "  ${ONNX_DIR}/post_runner.engine"
