# Fast-FoundationStereo INT8 Quantization Guide

This document covers the following four files added in this directory:

- `scripts/quantize_trt_int8.py`: builds TensorRT INT8 engines for `feature_runner.onnx` and `post_runner.onnx` using a calibration set.
- `scripts/evaluate_trt_int8.py`: compares the FP TensorRT baseline against the INT8 TensorRT engines in terms of output error and runtime.
- `scripts/run_quantize_int8.sh`: runs quantization and evaluation in one command.
- `scripts/run_infer_trt_int8.sh`: runs inference with the quantized INT8 engines.

All example paths intentionally use `/yourpath` as a public placeholder.

## 1. Quantization Strategy

The exported model is not a single end-to-end ONNX graph. Instead, it is split into:

1. `feature_runner.onnx`
2. A Python / Torch intermediate step: `build_gwc_volume_triton`
3. `post_runner.onnx`

Because of this structure, the repository uses a deployment-oriented TensorRT PTQ workflow:

1. Use `quantization_calib_data/left` and `quantization_calib_data/right` for calibration.
2. Quantize `feature_runner.onnx` first.
3. Reuse the original `feature_runner.onnx` to generate the intermediate tensors needed by `post_runner.onnx`, then quantize `post_runner.onnx`.
4. The final outputs are `feature_runner.engine` and `post_runner.engine`.

Notes:

- The reported accuracy loss is measured against the FP TensorRT baseline, not against ground-truth disparity.
- Since `quantization_calib_data` does not contain ground-truth disparity, this workflow does not compute supervised metrics such as EPE or D1.

## 2. One-Command Quantization and Evaluation

Run:

```bash
bash scripts/run_quantize_int8.sh
```

Default placeholders:

- Source ONNX directory: `/yourpath/onnx_dir`
- INT8 output directory: `/yourpath/int8_engine_dir`
- Calibration and evaluation images: `/yourpath/left/*.png` and `/yourpath/right/*.png`

Common optional arguments:

```bash
bash scripts/run_quantize_int8.sh \
  --onnx_dir /yourpath/onnx_dir \
  --save_dir /yourpath/int8_engine_dir \
  --left_file "/yourpath/left/*.png" \
  --right_file "/yourpath/right/*.png" \
  --num_calib 14 \
  --workspace_gb 6 \
  --force_rebuild 1 \
  --warmup 3 \
  --save_outputs 1 \
  --eval_out_dir /yourpath/eval_out
```

## 3. Quantization Only

```bash
python scripts/quantize_trt_int8.py \
  --onnx_dir /yourpath/onnx_dir \
  --save_dir /yourpath/int8_engine_dir \
  --left_file "/yourpath/left/*.png" \
  --right_file "/yourpath/right/*.png" \
  --num_calib 0 \
  --workspace_gb 6 \
  --force_rebuild 1
```

The output directory will contain:

- `feature_runner.engine`
- `post_runner.engine`
- `feature_runner.calib`
- `post_runner.calib`
- `feature_runner.engine_inspector.json`
- `post_runner.engine_inspector.json`
- `onnx.yaml`
- `build_int8.log`
- `build_int8_report.json`

## 4. Evaluation Only

```bash
python scripts/evaluate_trt_int8.py \
  --fp_engine_dir /yourpath/fp_engine_dir \
  --int8_engine_dir /yourpath/int8_engine_dir \
  --left_file "/yourpath/left/*.png" \
  --right_file "/yourpath/right/*.png" \
  --out_dir /yourpath/eval_out \
  --warmup 3 \
  --save_outputs 1
```

Evaluation outputs include:

- `log/summary.json`: aggregated results
- `log/summary.csv`: per-image error and latency
- `log/*.json`: detailed sample logs
- `fp/`, `int8/`, `diff/`: optional disparity maps and difference visualizations

Key metrics reported by the current scripts:

- `fp_latency_ms_mean`
- `int8_latency_ms_mean`
- `latency_speedup_x`
- `mae_mean`
- `rmse_mean`
- `max_abs_mean`
- `bad_0_1_mean`
- `bad_0_5_mean`
- `bad_1_0_mean`
- `cosine_similarity_mean`
- `psnr_mean`

## 5. Inference with the Quantized INT8 Models

Simplest usage:

```bash
bash scripts/run_infer_trt_int8.sh
```

Or pass the paths explicitly:

```bash
bash scripts/run_infer_trt_int8.sh \
  --model_dir /yourpath/int8_engine_dir \
  --left_file "/yourpath/left/*.png" \
  --right_file "/yourpath/right/*.png" \
  --out_dir /yourpath/result_trt_int8
```

Internally this still calls `scripts/run_demo_tensorrt.py`, so the output format remains consistent with the existing TensorRT inference pipeline.

## 6. Interpreting the Results

The following behaviors are expected:

- `INT8` does not force every layer to run in INT8. TensorRT may fall back to `FP16` or `FP32` for layers that are not suitable for quantization.
- Without ground-truth disparity, metrics such as `MAE`, `RMSE`, and `bad@xpx` only measure the difference from the FP baseline, not real task accuracy.
- The engine files may not always become much smaller, but latency usually improves.

If you later add real disparity annotations, you can extend `evaluate_trt_int8.py` with supervised metrics such as EPE, D1, Bad-2px, and Bad-3px.
