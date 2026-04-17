import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')

from Utils import vis_disparity
from core.foundation_stereo import TrtRunner

PUBLIC_PATH_ROOT = '/yourpath'


def public_path(path: str) -> str:
    normalized = str(path).replace('\\', '/').rstrip('/')
    if not normalized:
        return PUBLIC_PATH_ROOT
    base = os.path.basename(normalized)
    return PUBLIC_PATH_ROOT if not base else f'{PUBLIC_PATH_ROOT}/{base}'


def sanitize_public_data(data: Any):
    if isinstance(data, dict):
        return {k: sanitize_public_data(v) for k, v in data.items()}
    if isinstance(data, list):
        return [sanitize_public_data(v) for v in data]
    if isinstance(data, tuple):
        return [sanitize_public_data(v) for v in data]
    if isinstance(data, str) and ('/' in data or '\\' in data):
        return public_path(data)
    return data


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate TensorRT INT8 stereo engines against FP baseline.')
    parser.add_argument('--fp_engine_dir', type=str, default='/yourpath/fp_engine_dir', help='Baseline TensorRT engine directory.')
    parser.add_argument('--int8_engine_dir', type=str, default='/yourpath/int8_engine_dir', help='INT8 TensorRT engine directory.')
    parser.add_argument('--left_file', type=str, default='/yourpath/left/*.png', help='Evaluation left image path or wildcard.')
    parser.add_argument('--right_file', type=str, default='/yourpath/right/*.png', help='Evaluation right image path or wildcard.')
    parser.add_argument('--out_dir', type=str, default='/yourpath/eval_out', help='Directory to save evaluation logs and optional outputs.')
    parser.add_argument('--warmup', type=int, default=3, help='Number of warmup runs for each engine before evaluation.')
    parser.add_argument('--image_height', type=int, default=0, help='Optional override input height.')
    parser.add_argument('--image_width', type=int, default=0, help='Optional override input width.')
    parser.add_argument('--save_outputs', type=int, default=1, help='Whether to save disparity maps and diff visualizations.')
    return parser.parse_args()


def setup_logger(out_dir: str) -> str:
    log_dir = os.path.join(out_dir, 'log')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'evaluate.log')

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s')

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    root.addHandler(sh)

    fh = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    fh.setFormatter(formatter)
    root.addHandler(fh)
    return log_path


def has_wildcard(path: str) -> bool:
    return any(ch in path for ch in '*?[]')


def discover_files(path_or_pattern: str) -> List[str]:
    if has_wildcard(path_or_pattern):
        import glob

        files = sorted(glob.glob(path_or_pattern))
    else:
        files = [path_or_pattern] if os.path.isfile(path_or_pattern) else []
    return [f for f in files if os.path.isfile(f)]


def build_pairs(left_input: str, right_input: str) -> List[Tuple[str, str]]:
    left_files = discover_files(left_input)
    right_files = discover_files(right_input)
    if not left_files:
        raise FileNotFoundError(f'No left images found from: {left_input}')
    if not right_files:
        raise FileNotFoundError(f'No right images found from: {right_input}')
    if len(left_files) != len(right_files):
        raise ValueError(f'Left/right image count mismatch: {len(left_files)} vs {len(right_files)}')
    return list(zip(left_files, right_files))


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(sanitize_public_data(data), f, ensure_ascii=False, indent=2)


def save_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    sanitized_rows = sanitize_public_data(rows)
    fieldnames = sorted({key for row in sanitized_rows for key in row.keys()})
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sanitized_rows)


def read_image_rgb(path: str) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.tile(img[..., None], (1, 1, 3))
    return img[..., :3]


def write_pfm(file_path: str, image: np.ndarray, scale: float = 1.0) -> None:
    image = image.astype(np.float32, copy=False)
    color = image.ndim == 3 and image.shape[2] == 3
    with open(file_path, 'wb') as f:
        f.write(b'PF\n' if color else b'Pf\n')
        f.write(f'{image.shape[1]} {image.shape[0]}\n'.encode('ascii'))
        scale_to_write = -scale if sys.byteorder == 'little' else scale
        f.write(f'{scale_to_write}\n'.encode('ascii'))
        np.flipud(image).tofile(f)


def disparity_to_gray_png(disp: np.ndarray) -> np.ndarray:
    valid = np.isfinite(disp)
    if not np.any(valid):
        return np.zeros(disp.shape, dtype=np.uint16)
    vmin = float(np.min(disp[valid]))
    vmax = float(np.max(disp[valid]))
    if vmax - vmin < 1e-8:
        out = np.zeros(disp.shape, dtype=np.uint16)
        out[valid] = 65535
        return out
    norm = np.zeros_like(disp, dtype=np.float32)
    norm[valid] = (disp[valid] - vmin) / (vmax - vmin)
    return (norm * 65535.0).clip(0, 65535).astype(np.uint16)


def resolve_cfg_file(engine_dir: str) -> str:
    candidates = [
        os.path.join(engine_dir, 'onnx.yaml'),
        os.path.join(os.path.dirname(engine_dir), 'onnx.yaml'),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError('Cannot find onnx.yaml. Checked:\n' + '\n'.join(candidates))


def resolve_target_image_size(args, src_h: int, src_w: int) -> Tuple[int, int, str]:
    cli_h = int(getattr(args, 'image_height', 0) or 0)
    cli_w = int(getattr(args, 'image_width', 0) or 0)
    if (cli_h > 0) ^ (cli_w > 0):
        raise ValueError('When overriding image size, both --image_height and --image_width must be set.')
    if cli_h > 0 and cli_w > 0:
        return cli_h, cli_w, 'cli'

    image_size = None
    if 'image_size' in args and args.image_size is not None:
        image_size = list(args.image_size)
    elif 'export_height' in args and 'export_width' in args and args.export_height and args.export_width:
        image_size = [int(args.export_height), int(args.export_width)]
    elif 'height' in args and 'width' in args and args.height and args.width:
        image_size = [int(args.height), int(args.width)]

    if image_size is None:
        return int(src_h), int(src_w), 'source'
    if len(image_size) != 2:
        raise ValueError(f'Invalid image_size: {image_size}')
    return int(image_size[0]), int(image_size[1]), 'config'


def load_runner(engine_dir: str, image_height: int, image_width: int):
    cfg_file = resolve_cfg_file(engine_dir)
    with open(cfg_file, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f) or {}
    if image_height > 0 and image_width > 0:
        cfg['image_height'] = image_height
        cfg['image_width'] = image_width
    args = OmegaConf.create(cfg)

    feature_engine = os.path.join(engine_dir, 'feature_runner.engine')
    post_engine = os.path.join(engine_dir, 'post_runner.engine')
    if not os.path.isfile(feature_engine):
        raise FileNotFoundError(f'Feature engine not found: {feature_engine}')
    if not os.path.isfile(post_engine):
        raise FileNotFoundError(f'Post engine not found: {post_engine}')

    runner = TrtRunner(args, feature_engine, post_engine)
    return runner, args, cfg_file


def prepare_input_tensors(args, left_path: str, right_path: str):
    img_left = read_image_rgb(left_path)
    img_right = read_image_rgb(right_path)
    src_h, src_w = img_left.shape[:2]
    if img_right.shape[:2] != (src_h, src_w):
        raise ValueError(f'Image shape mismatch: left={img_left.shape[:2]}, right={img_right.shape[:2]}')

    target_h, target_w, target_size_source = resolve_target_image_size(args, src_h, src_w)
    fx = float(target_w) / float(src_w)
    fy = float(target_h) / float(src_h)

    img_left = cv2.resize(img_left, dsize=(target_w, target_h), interpolation=cv2.INTER_LINEAR)
    img_right = cv2.resize(img_right, dsize=(target_w, target_h), interpolation=cv2.INTER_LINEAR)

    left_tensor = torch.as_tensor(img_left).cuda().float()[None].permute(0, 3, 1, 2).contiguous()
    right_tensor = torch.as_tensor(img_right).cuda().float()[None].permute(0, 3, 1, 2).contiguous()

    meta = {
        'source_height': int(src_h),
        'source_width': int(src_w),
        'input_height': int(target_h),
        'input_width': int(target_w),
        'resize_fx': float(fx),
        'resize_fy': float(fy),
        'target_size_source': target_size_source,
    }
    return left_tensor, right_tensor, meta


def run_inference(runner: TrtRunner, left_tensor: torch.Tensor, right_tensor: torch.Tensor, resize_fx: float):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    disp = runner.forward(left_tensor, right_tensor)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    disp = disp.detach().cpu().numpy().reshape(left_tensor.shape[2], left_tensor.shape[3]).astype(np.float32)
    disp = np.clip(disp, 0, None) * (1.0 / resize_fx)
    return disp, round((t1 - t0) * 1000.0, 6)


def compute_metrics(ref: np.ndarray, pred: np.ndarray) -> Dict[str, Any]:
    valid = np.isfinite(ref) & np.isfinite(pred)
    if not np.any(valid):
        return {
            'valid_pixels': 0,
            'mae': None,
            'rmse': None,
            'max_abs': None,
            'p95_abs': None,
            'mean_rel': None,
            'bad_0_1': None,
            'bad_0_5': None,
            'bad_1_0': None,
            'cosine_similarity': None,
            'psnr': None,
        }

    ref_valid = ref[valid].astype(np.float64)
    pred_valid = pred[valid].astype(np.float64)
    diff = pred_valid - ref_valid
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(abs_diff))
    max_abs = float(np.max(abs_diff))
    p95_abs = float(np.percentile(abs_diff, 95))
    mean_rel = float(np.mean(abs_diff / np.maximum(np.abs(ref_valid), 1e-6)))
    bad_0_1 = float(np.mean(abs_diff > 0.1))
    bad_0_5 = float(np.mean(abs_diff > 0.5))
    bad_1_0 = float(np.mean(abs_diff > 1.0))
    denom = np.linalg.norm(ref_valid) * np.linalg.norm(pred_valid)
    cosine_similarity = float(np.dot(ref_valid, pred_valid) / denom) if denom > 0 else None
    data_range = float(np.max(ref_valid) - np.min(ref_valid))
    psnr = float(20.0 * np.log10(data_range / np.sqrt(mse))) if mse > 0 and data_range > 1e-8 else float('inf')

    return {
        'valid_pixels': int(valid.sum()),
        'mae': mae,
        'rmse': rmse,
        'max_abs': max_abs,
        'p95_abs': p95_abs,
        'mean_rel': mean_rel,
        'bad_0_1': bad_0_1,
        'bad_0_5': bad_0_5,
        'bad_1_0': bad_1_0,
        'cosine_similarity': cosine_similarity,
        'psnr': psnr,
    }


def diff_to_vis(abs_diff: np.ndarray) -> np.ndarray:
    valid = np.isfinite(abs_diff)
    if not np.any(valid):
        return np.zeros((*abs_diff.shape, 3), dtype=np.uint8)
    scale = float(np.percentile(abs_diff[valid], 99))
    scale = max(scale, 1e-6)
    norm = (abs_diff / scale * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)[..., ::-1]


def unique_stem(left_path: str, idx: int) -> str:
    return f'{idx:06d}_{Path(left_path).stem}'


def save_outputs(out_dir: str, stem: str, fp_disp: np.ndarray, int8_disp: np.ndarray) -> Dict[str, str]:
    fp_vis_dir = os.path.join(out_dir, 'fp', 'vis')
    fp_pfm_dir = os.path.join(out_dir, 'fp', 'pfm')
    fp_png_dir = os.path.join(out_dir, 'fp', 'png')
    int8_vis_dir = os.path.join(out_dir, 'int8', 'vis')
    int8_pfm_dir = os.path.join(out_dir, 'int8', 'pfm')
    int8_png_dir = os.path.join(out_dir, 'int8', 'png')
    diff_vis_dir = os.path.join(out_dir, 'diff', 'vis')

    for path in [fp_vis_dir, fp_pfm_dir, fp_png_dir, int8_vis_dir, int8_pfm_dir, int8_png_dir, diff_vis_dir]:
        os.makedirs(path, exist_ok=True)

    fp_vis_path = os.path.join(fp_vis_dir, f'{stem}.png')
    fp_pfm_path = os.path.join(fp_pfm_dir, f'{stem}.pfm')
    fp_png_path = os.path.join(fp_png_dir, f'{stem}.png')
    int8_vis_path = os.path.join(int8_vis_dir, f'{stem}.png')
    int8_pfm_path = os.path.join(int8_pfm_dir, f'{stem}.pfm')
    int8_png_path = os.path.join(int8_png_dir, f'{stem}.png')
    diff_vis_path = os.path.join(diff_vis_dir, f'{stem}.png')

    imageio.imwrite(fp_vis_path, vis_disparity(fp_disp, min_val=None, max_val=None, cmap=None, color_map=cv2.COLORMAP_TURBO))
    write_pfm(fp_pfm_path, fp_disp)
    imageio.imwrite(fp_png_path, disparity_to_gray_png(fp_disp))

    imageio.imwrite(int8_vis_path, vis_disparity(int8_disp, min_val=None, max_val=None, cmap=None, color_map=cv2.COLORMAP_TURBO))
    write_pfm(int8_pfm_path, int8_disp)
    imageio.imwrite(int8_png_path, disparity_to_gray_png(int8_disp))

    abs_diff = np.abs(int8_disp - fp_disp)
    imageio.imwrite(diff_vis_path, diff_to_vis(abs_diff))

    return {
        'fp_vis_path': os.path.abspath(fp_vis_path),
        'fp_pfm_path': os.path.abspath(fp_pfm_path),
        'fp_png_path': os.path.abspath(fp_png_path),
        'int8_vis_path': os.path.abspath(int8_vis_path),
        'int8_pfm_path': os.path.abspath(int8_pfm_path),
        'int8_png_path': os.path.abspath(int8_png_path),
        'diff_vis_path': os.path.abspath(diff_vis_path),
    }


def aggregate_numeric(rows: List[Dict[str, Any]], key: str) -> Dict[str, float]:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    if not values:
        return {}
    return {
        f'{key}_mean': round(float(np.mean(values)), 6),
        f'{key}_min': round(float(np.min(values)), 6),
        f'{key}_max': round(float(np.max(values)), 6),
    }


def total_engine_size(engine_dir: str) -> int:
    return os.path.getsize(os.path.join(engine_dir, 'feature_runner.engine')) + os.path.getsize(os.path.join(engine_dir, 'post_runner.engine'))


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for TensorRT evaluation.')

    log_path = setup_logger(args.out_dir)
    pairs = build_pairs(args.left_file, args.right_file)
    if not pairs:
        raise RuntimeError('Evaluation pair list is empty.')
    logging.info(f'Found {len(pairs)} stereo pairs for evaluation.')

    fp_runner, fp_args, fp_cfg = load_runner(os.path.abspath(args.fp_engine_dir), args.image_height, args.image_width)
    int8_runner, int8_args, int8_cfg = load_runner(os.path.abspath(args.int8_engine_dir), args.image_height, args.image_width)

    warm_left, warm_right = pairs[0]
    fp_left, fp_right, warm_meta = prepare_input_tensors(fp_args, warm_left, warm_right)
    int8_left, int8_right, _ = prepare_input_tensors(int8_args, warm_left, warm_right)

    for _ in range(max(args.warmup, 0)):
        run_inference(fp_runner, fp_left, fp_right, warm_meta['resize_fx'])
        run_inference(int8_runner, int8_left, int8_right, warm_meta['resize_fx'])
    logging.info(f'Warmup finished with {args.warmup} iterations per engine.')

    rows: List[Dict[str, Any]] = []
    eval_start = time.perf_counter()
    for idx, (left_path, right_path) in enumerate(pairs):
        stem = unique_stem(left_path, idx)
        fp_left, fp_right, meta = prepare_input_tensors(fp_args, left_path, right_path)
        int8_left, int8_right, _ = prepare_input_tensors(int8_args, left_path, right_path)

        fp_disp, fp_latency_ms = run_inference(fp_runner, fp_left, fp_right, meta['resize_fx'])
        int8_disp, int8_latency_ms = run_inference(int8_runner, int8_left, int8_right, meta['resize_fx'])

        metrics = compute_metrics(fp_disp, int8_disp)
        row = {
            'index_name': stem,
            'left_path': os.path.abspath(left_path),
            'right_path': os.path.abspath(right_path),
            'fp_latency_ms': fp_latency_ms,
            'int8_latency_ms': int8_latency_ms,
            'fp_fps': round(1000.0 / fp_latency_ms, 6) if fp_latency_ms > 0 else None,
            'int8_fps': round(1000.0 / int8_latency_ms, 6) if int8_latency_ms > 0 else None,
        }
        row.update(meta)
        row.update(metrics)

        if args.save_outputs:
            row.update(save_outputs(args.out_dir, stem, fp_disp, int8_disp))

        sample_log_path = os.path.join(args.out_dir, 'log', f'{stem}.json')
        os.makedirs(os.path.dirname(sample_log_path), exist_ok=True)
        save_json(sample_log_path, row)
        rows.append(row)

        logging.info(
            f'[{stem}] fp={fp_latency_ms:.3f}ms | int8={int8_latency_ms:.3f}ms | '
            f'mae={row["mae"]:.6f} | rmse={row["rmse"]:.6f} | bad@1px={row["bad_1_0"]:.6f}'
        )

    eval_end = time.perf_counter()

    summary: Dict[str, Any] = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'num_pairs': len(rows),
        'total_eval_time_sec': round(eval_end - eval_start, 6),
        'fp_engine_dir': os.path.abspath(args.fp_engine_dir),
        'int8_engine_dir': os.path.abspath(args.int8_engine_dir),
        'fp_cfg_file': os.path.abspath(fp_cfg),
        'int8_cfg_file': os.path.abspath(int8_cfg),
        'gpu_name': torch.cuda.get_device_name(0),
        'notes': 'This evaluation uses FP TensorRT disparity as reference because no ground-truth disparity is provided in quantization_calib_data.',
        'log_path': os.path.abspath(log_path),
        'fp_engine_size_bytes': total_engine_size(args.fp_engine_dir),
        'int8_engine_size_bytes': total_engine_size(args.int8_engine_dir),
    }

    numeric_keys = [
        'fp_latency_ms', 'int8_latency_ms', 'fp_fps', 'int8_fps',
        'mae', 'rmse', 'max_abs', 'p95_abs', 'mean_rel',
        'bad_0_1', 'bad_0_5', 'bad_1_0', 'cosine_similarity', 'psnr',
    ]
    for key in numeric_keys:
        summary.update(aggregate_numeric(rows, key))

    fp_latency = summary.get('fp_latency_ms_mean')
    int8_latency = summary.get('int8_latency_ms_mean')
    fp_fps = summary.get('fp_fps_mean')
    int8_fps = summary.get('int8_fps_mean')
    if fp_latency and int8_latency:
        summary['latency_speedup_x'] = round(float(fp_latency) / float(int8_latency), 6)
        summary['latency_reduction_percent'] = round((float(fp_latency) - float(int8_latency)) / float(fp_latency) * 100.0, 6)
    if fp_fps and int8_fps:
        summary['fps_speedup_x'] = round(float(int8_fps) / float(fp_fps), 6)
    if summary['fp_engine_size_bytes'] > 0:
        summary['engine_size_ratio_int8_vs_fp'] = round(summary['int8_engine_size_bytes'] / summary['fp_engine_size_bytes'], 6)

    save_json(os.path.join(args.out_dir, 'log', 'summary.json'), summary)
    save_csv(os.path.join(args.out_dir, 'log', 'summary.csv'), rows)
    logging.info(f'Evaluation finished. Summary saved to: {public_path(os.path.join(args.out_dir, "log", "summary.json"))}')


if __name__ == '__main__':
    main()
