import os
import sys
import re
import glob
import csv
import json
import time
import argparse
import logging
from pathlib import Path
from typing import List, Tuple, Dict, Any

os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')

from omegaconf import OmegaConf
import torch
import imageio.v2 as imageio
import yaml
import numpy as np
import cv2
import psutil

from Utils import (
    set_logging_format,
    set_seed,
    vis_disparity,
    depth2xyzmap,
    toOpen3dCloud,
    o3d,
)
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


def has_wildcard(path: str) -> bool:
    return bool(re.search(r'[*?\[\]]', path))


def discover_files(path_or_pattern: str) -> List[str]:
    if has_wildcard(path_or_pattern):
        files = sorted(glob.glob(path_or_pattern))
    else:
        files = [path_or_pattern] if os.path.isfile(path_or_pattern) else []
    return [f for f in files if os.path.isfile(f)]


def build_pairs(left_input: str, right_input: str) -> List[Tuple[str, str]]:
    left_files = discover_files(left_input)
    right_files = discover_files(right_input)

    if len(left_files) == 0:
        raise FileNotFoundError(f'No left images found from: {left_input}')
    if len(right_files) == 0:
        raise FileNotFoundError(f'No right images found from: {right_input}')
    if len(left_files) != len(right_files):
        raise ValueError(
            f'Left/right image count mismatch: {len(left_files)} vs {len(right_files)}\n'
            f'left: {left_input}\nright: {right_input}'
        )

    return list(zip(left_files, right_files))


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def make_output_dirs(out_dir: str, enable_pointcloud: bool) -> Dict[str, str]:
    dirs = {
        'root': ensure_dir(out_dir),
        'vis': ensure_dir(os.path.join(out_dir, 'vis')),
        'pfm': ensure_dir(os.path.join(out_dir, 'pfm')),
        'png': ensure_dir(os.path.join(out_dir, 'png')),
        'log': ensure_dir(os.path.join(out_dir, 'log')),
    }
    if enable_pointcloud:
        dirs['pointcloud'] = ensure_dir(os.path.join(out_dir, 'pointcloud'))
    return dirs


def unique_stem(left_path: str, idx: int) -> str:
    return f'{idx:06d}_{Path(left_path).stem}'


def write_pfm(file_path: str, image: np.ndarray, scale: float = 1.0) -> None:
    if image.dtype != np.float32:
        image = image.astype(np.float32)

    color = image.ndim == 3 and image.shape[2] == 3
    with open(file_path, 'wb') as f:
        f.write(b'PF\n' if color else b'Pf\n')
        f.write(f'{image.shape[1]} {image.shape[0]}\n'.encode('ascii'))
        endian = image.dtype.byteorder
        scale_to_write = -scale if (endian == '<' or (endian == '=' and sys.byteorder == 'little')) else scale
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


def read_image_rgb(path: str) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.tile(img[..., None], (1, 1, 3))
    img = img[..., :3]
    return img


def resolve_cfg_file(engine_dir: str, cfg_file: str = '') -> str:
    candidates: List[str] = []
    if cfg_file:
        candidates.append(cfg_file)
    candidates.extend([
        os.path.join(engine_dir, 'onnx.yaml'),
        os.path.join(os.path.dirname(engine_dir), 'onnx.yaml'),
    ])

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    raise FileNotFoundError('Cannot find onnx.yaml. Checked:\n' + '\n'.join(candidates))


def load_intrinsics(intrinsic_file: str, fx: float, fy: float) -> Tuple[np.ndarray, float]:
    with open(intrinsic_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f'Invalid intrinsic_file format: {intrinsic_file}')

    K = np.array(list(map(float, lines[0].split())), dtype=np.float32).reshape(3, 3)
    baseline = float(lines[1])
    K[0] *= fx
    K[1] *= fy
    return K, baseline


def maybe_get_gpu_info(device_index: int = 0) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    if not torch.cuda.is_available():
        return info

    info['gpu_name'] = torch.cuda.get_device_name(device_index)
    info['gpu_total_memory_mb'] = round(torch.cuda.get_device_properties(device_index).total_memory / 1024**2, 2)

    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        info['gpu_util_percent'] = float(util.gpu)
        info['gpu_mem_used_mb_nvml'] = round(mem.used / 1024**2, 2)
        info['gpu_mem_free_mb_nvml'] = round(mem.free / 1024**2, 2)
        pynvml.nvmlShutdown()
    except Exception:
        pass
    return info


def collect_runtime_stats(start_ts: float, end_ts: float, image_shape: Tuple[int, int], batch_size: int = 1) -> Dict[str, Any]:
    h, w = image_shape
    elapsed = end_ts - start_ts
    proc = psutil.Process(os.getpid())

    stats: Dict[str, Any] = {
        'wall_time_sec': round(elapsed, 6),
        'latency_ms': round(elapsed * 1000.0, 3),
        'fps': round(batch_size / elapsed, 6) if elapsed > 0 else None,
        'image_height': int(h),
        'image_width': int(w),
        'num_pixels': int(h * w),
        'cpu_percent_process': proc.cpu_percent(interval=None),
        'ram_rss_mb': round(proc.memory_info().rss / 1024**2, 2),
        'ram_vms_mb': round(proc.memory_info().vms / 1024**2, 2),
        'system_ram_percent': psutil.virtual_memory().percent,
    }

    if torch.cuda.is_available():
        stats.update({
            'gpu_mem_allocated_mb': round(torch.cuda.memory_allocated() / 1024**2, 2),
            'gpu_mem_reserved_mb': round(torch.cuda.memory_reserved() / 1024**2, 2),
            'gpu_mem_max_allocated_mb': round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            'gpu_mem_max_reserved_mb': round(torch.cuda.max_memory_reserved() / 1024**2, 2),
        })
        stats.update(maybe_get_gpu_info(torch.cuda.current_device()))
    return stats


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(sanitize_public_data(data), f, ensure_ascii=False, indent=2)


def save_summary_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    sanitized_rows = sanitize_public_data(rows)
    fieldnames = sorted({k for row in sanitized_rows for k in row.keys()})
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sanitized_rows)


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {'num_samples': len(rows)}
    if not rows:
        return summary

    numeric_keys = [
        'wall_time_sec', 'latency_ms', 'fps',
        'ram_rss_mb', 'ram_vms_mb', 'system_ram_percent',
        'gpu_mem_allocated_mb', 'gpu_mem_reserved_mb',
        'gpu_mem_max_allocated_mb', 'gpu_mem_max_reserved_mb',
        'gpu_util_percent', 'gpu_mem_used_mb_nvml', 'gpu_mem_free_mb_nvml',
    ]
    for key in numeric_keys:
        values = [row[key] for row in rows if key in row and row[key] is not None]
        if values:
            summary[f'{key}_mean'] = round(float(np.mean(values)), 6)
            summary[f'{key}_min'] = round(float(np.min(values)), 6)
            summary[f'{key}_max'] = round(float(np.max(values)), 6)

    summary['samples'] = [row['index_name'] for row in rows]
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description='TensorRT stereo inference for single image or wildcard batch inputs.')
    parser.add_argument('--onnx_dir', type=str, default='', help='Directory containing feature_runner.engine and post_runner.engine.')
    parser.add_argument('--model_dir', type=str, default='/yourpath/onnx_dir', help='Alias of --onnx_dir, convenient for shell script usage.')
    parser.add_argument('--cfg_file', type=str, default='', help='Optional explicit config yaml path. If empty, search in engine dir first.')

    parser.add_argument('--left_file', type=str, required=True, help='Single left image path or wildcard path, e.g. /yourpath/left/*.png')
    parser.add_argument('--right_file', type=str, required=True, help='Single right image path or wildcard path, e.g. /yourpath/right/*.png')
    parser.add_argument('--out_dir', type=str, required=True, help='Output root directory.')

    parser.add_argument('--image_height', type=int, default=0, help='Optional override of inference input height.')
    parser.add_argument('--image_width', type=int, default=0, help='Optional override of inference input width.')

    parser.add_argument('--intrinsic_file', type=str, default='', help='Camera intrinsic matrix and baseline file. Required only when --get_pc=1.')
    parser.add_argument('--remove_invisible', type=int, default=1)
    parser.add_argument('--denoise_cloud', type=int, default=0)
    parser.add_argument('--denoise_nb_points', type=int, default=30, help='number of points for radius outlier removal')
    parser.add_argument('--denoise_radius', type=float, default=0.03, help='radius to use for outlier removal')
    parser.add_argument('--denoise_voxel_size', type=float, default=0.001, help='voxel size before radius outlier removal')
    parser.add_argument('--get_pc', type=int, default=0, help='save point cloud output')
    parser.add_argument('--zfar', type=float, default=100.0, help='max depth to include in point cloud')
    return parser.parse_args()


def select_engine_dir(args) -> str:
    engine_dir = args.onnx_dir if args.onnx_dir else args.model_dir
    if not engine_dir:
        raise ValueError('Either --onnx_dir or --model_dir must be provided.')
    if not os.path.isdir(engine_dir):
        raise FileNotFoundError(f'Engine directory not found: {engine_dir}')
    return engine_dir


def load_runner_and_args(args):
    engine_dir = select_engine_dir(args)
    cfg_file = resolve_cfg_file(engine_dir, args.cfg_file)

    with open(cfg_file, 'r', encoding='utf-8') as ff:
        cfg: Dict[str, Any] = yaml.safe_load(ff) or {}

    for k, v in vars(args).items():
        if v is not None and v != '':
            cfg[k] = v

    merged_args = OmegaConf.create(cfg)
    public_args = sanitize_public_data(OmegaConf.to_container(merged_args, resolve=True))
    logging.info('args:\n%s', yaml.safe_dump(public_args, sort_keys=False))

    feature_engine = os.path.join(engine_dir, 'feature_runner.engine')
    post_engine = os.path.join(engine_dir, 'post_runner.engine')
    if not os.path.isfile(feature_engine):
        raise FileNotFoundError(f'Feature engine not found: {feature_engine}')
    if not os.path.isfile(post_engine):
        raise FileNotFoundError(f'Post engine not found: {post_engine}')

    model = TrtRunner(merged_args, feature_engine, post_engine)
    return model, merged_args, engine_dir, cfg_file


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
        logging.warning(
            'image_size/export_height/export_width not found in config. '
            'Use original input size without resizing. '
            'If your TensorRT engine is static-shape and was built with another size, inference will fail.'
        )
        return int(src_h), int(src_w), 'source'

    if len(image_size) != 2:
        raise ValueError(f'Invalid image_size: {image_size}. Expected [height, width].')

    return int(image_size[0]), int(image_size[1]), 'config'


def infer_one_pair(model, args, left_path: str, right_path: str, stem: str, out_dirs: Dict[str, str], engine_dir: str) -> Dict[str, Any]:
    img0 = read_image_rgb(left_path)
    img1 = read_image_rgb(right_path)

    h_src, w_src = img0.shape[:2]
    target_h, target_w, target_source = resolve_target_image_size(args, h_src, w_src)

    fx = float(target_w) / float(w_src)
    fy = float(target_h) / float(h_src)

    if abs(fx - 1.0) > 1e-8 or abs(fy - 1.0) > 1e-8:
        logging.warning(
            f'Resizing image from [{h_src}, {w_src}] to [{target_h}, {target_w}], '
            f'fx={fx:.6f}, fy={fy:.6f}. '
            f'Please ensure the TensorRT engine uses the same input size.'
        )

    if (img1.shape[0], img1.shape[1]) != (h_src, w_src):
        raise ValueError(
            f'Left/right image shapes differ before resizing: '
            f'left={img0.shape[:2]}, right={img1.shape[:2]}.'
        )

    img0 = cv2.resize(img0, dsize=(target_w, target_h), interpolation=cv2.INTER_LINEAR)
    img1 = cv2.resize(img1, dsize=(target_w, target_h), interpolation=cv2.INTER_LINEAR)

    H, W = img0.shape[:2]
    img0_ori = img0.copy()

    img0_tensor = torch.as_tensor(img0).cuda().float()[None].permute(0, 3, 1, 2)
    img1_tensor = torch.as_tensor(img1).cuda().float()[None].permute(0, 3, 1, 2)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    disp = model.forward(img0_tensor, img1_tensor)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    disp = disp.detach().cpu().numpy().reshape(H, W).astype(np.float32)
    disp = np.clip(disp, 0, None) * (1.0 / fx)

    raw_disp_for_save = disp.copy()

    vis = vis_disparity(raw_disp_for_save, min_val=None, max_val=None, cmap=None, color_map=cv2.COLORMAP_TURBO)
    vis_path = os.path.join(out_dirs['vis'], f'{stem}.png')
    pfm_path = os.path.join(out_dirs['pfm'], f'{stem}.pfm')
    png_path = os.path.join(out_dirs['png'], f'{stem}.png')
    imageio.imwrite(vis_path, vis)
    write_pfm(pfm_path, raw_disp_for_save)
    imageio.imwrite(png_path, disparity_to_gray_png(raw_disp_for_save))

    pointcloud_paths: Dict[str, Any] = {}
    invalid_count = 0

    if args.remove_invisible:
        yy, xx = np.meshgrid(np.arange(disp.shape[0]), np.arange(disp.shape[1]), indexing='ij')
        us_right = xx - disp
        invalid = us_right < 0
        invalid_count = int(invalid.sum())
        disp = disp.copy()
        disp[invalid] = np.inf

    if args.get_pc:
        K, baseline = load_intrinsics(args.intrinsic_file, fx=fx, fy=fy)
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = K[0, 0] * baseline / disp

        depth_path = os.path.join(out_dirs['pointcloud'], f'{stem}_depth_meter.npy')
        np.save(depth_path, depth)

        xyz_map = depth2xyzmap(depth, K)
        pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), img0_ori.reshape(-1, 3))
        points = np.asarray(pcd.points)
        keep_mask = np.isfinite(points).all(axis=1) & (points[:, 2] > 0) & (points[:, 2] <= args.zfar)
        keep_ids = np.flatnonzero(keep_mask)
        pcd = pcd.select_by_index(keep_ids)

        cloud_path = os.path.join(out_dirs['pointcloud'], f'{stem}.ply')
        o3d.io.write_point_cloud(cloud_path, pcd)

        pointcloud_paths['depth_npy_path'] = os.path.abspath(depth_path)
        pointcloud_paths['cloud_path'] = os.path.abspath(cloud_path)

        if args.denoise_cloud:
            pcd = pcd.voxel_down_sample(voxel_size=args.denoise_voxel_size)
            _, ind = pcd.remove_radius_outlier(nb_points=args.denoise_nb_points, radius=args.denoise_radius)
            pcd = pcd.select_by_index(ind)
            cloud_denoise_path = os.path.join(out_dirs['pointcloud'], f'{stem}_denoise.ply')
            o3d.io.write_point_cloud(cloud_denoise_path, pcd)
            pointcloud_paths['cloud_denoise_path'] = os.path.abspath(cloud_denoise_path)

    stats = collect_runtime_stats(t0, t1, (H, W), batch_size=1)
    stats.update({
        'index_name': stem,
        'left_path': os.path.abspath(left_path),
        'right_path': os.path.abspath(right_path),
        'vis_path': os.path.abspath(vis_path),
        'pfm_path': os.path.abspath(pfm_path),
        'png_path': os.path.abspath(png_path),
        'engine_dir': os.path.abspath(engine_dir),
        'remove_invisible': bool(args.remove_invisible),
        'invalid_pixels_after_remove_invisible': invalid_count,
        'get_pc': bool(args.get_pc),
        'denoise_cloud': bool(args.denoise_cloud),
        'resize_fx': float(fx),
        'resize_fy': float(fy),
        'source_height': int(h_src),
        'source_width': int(w_src),
        'input_height': int(H),
        'input_width': int(W),
        'target_height': int(target_h),
        'target_width': int(target_w),
        'target_size_source': target_source,
    })
    stats.update(pointcloud_paths)

    log_path = os.path.join(out_dirs['log'], f'{stem}.json')
    save_json(log_path, stats)

    logging.info(
        f'[{stem}] done | time={stats["wall_time_sec"]:.4f}s | '
        f'fps={stats["fps"]:.4f} | ram={stats["ram_rss_mb"]:.2f}MB | '
        f'gpu_max_alloc={stats.get("gpu_mem_max_allocated_mb", "N/A")}MB'
    )
    return stats


def main():
    args = parse_args()

    set_logging_format()
    set_seed(0)
    torch.autograd.set_grad_enabled(False)

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA device is required for TensorRT inference script.')

    if int(args.get_pc) and not args.intrinsic_file:
        raise ValueError('When --get_pc=1, --intrinsic_file must be provided.')

    out_dirs = make_output_dirs(args.out_dir, enable_pointcloud=bool(args.get_pc))
    file_handler = logging.FileHandler(os.path.join(out_dirs['log'], 'run.log'), mode='w', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)

    pairs = build_pairs(args.left_file, args.right_file)
    logging.info(f'Found {len(pairs)} stereo pairs for inference.')

    model, args, engine_dir, cfg_file = load_runner_and_args(args)
    logging.info(f'Loaded engine directory: {public_path(engine_dir)}')
    logging.info(f'Loaded cfg file: {public_path(cfg_file)}')

    rows: List[Dict[str, Any]] = []
    global_start = time.perf_counter()
    for idx, (left_path, right_path) in enumerate(pairs):
        stem = unique_stem(left_path, idx)
        row = infer_one_pair(model, args, left_path, right_path, stem, out_dirs, engine_dir)
        rows.append(row)
    global_end = time.perf_counter()

    summary = summarize_rows(rows)
    summary['total_wall_time_sec'] = round(global_end - global_start, 6)
    summary['output_root'] = os.path.abspath(out_dirs['root'])
    summary['num_pairs'] = len(pairs)
    summary['engine_dir'] = os.path.abspath(engine_dir)
    summary['cfg_file'] = os.path.abspath(cfg_file)

    save_json(os.path.join(out_dirs['log'], 'summary.json'), summary)
    save_summary_csv(os.path.join(out_dirs['log'], 'summary.csv'), rows)

    logging.info(f'All done. Results saved to: {public_path(out_dirs["root"])}')


if __name__ == '__main__':
    main()
