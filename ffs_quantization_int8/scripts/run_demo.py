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
from typing import List, Tuple, Optional, Dict, Any

import cv2
import yaml
import psutil
import torch
import numpy as np
import imageio.v2 as imageio
from omegaconf import OmegaConf

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')

PUBLIC_PATH_ROOT = '/yourpath'

from core.utils.utils import InputPadder
from Utils import (
    AMP_DTYPE, set_logging_format, set_seed, vis_disparity,
    depth2xyzmap, toOpen3dCloud, o3d,
)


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


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    v = str(v).strip().lower()
    if v in {'1', 'true', 't', 'yes', 'y', 'on'}:
        return True
    if v in {'0', 'false', 'f', 'no', 'n', 'off'}:
        return False
    raise argparse.ArgumentTypeError(f'Cannot parse boolean value from: {v}')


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
    stem = Path(left_path).stem
    return f'{idx:06d}_{stem}'


def write_pfm(file: str, image: np.ndarray, scale: float = 1.0) -> None:
    if image.dtype != np.float32:
        image = image.astype(np.float32)

    color = image.ndim == 3 and image.shape[2] == 3
    with open(file, 'wb') as f:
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


def load_intrinsics(intrinsic_file: str, scale: float) -> Tuple[np.ndarray, float]:
    with open(intrinsic_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f'Invalid intrinsic_file format: {intrinsic_file}')
    K = np.array(list(map(float, lines[0].split())), dtype=np.float32).reshape(3, 3)
    baseline = float(lines[1])
    K[:2] *= scale
    return K, baseline


def maybe_get_gpu_info(device_index: int = 0) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    if not torch.cuda.is_available():
        return info

    info['gpu_name'] = torch.cuda.get_device_name(device_index)
    info['gpu_total_memory_mb'] = round(torch.cuda.get_device_properties(device_index).total_memory / 1024**2, 2)

    try:
        import pynvml  # type: ignore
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
        'fps': round(batch_size / elapsed, 6) if elapsed > 0 else None,
        'latency_ms': round(elapsed * 1000.0, 3),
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


def infer_one_pair(
    model,
    args,
    left_path: str,
    right_path: str,
    stem: str,
    out_dirs: Dict[str, str],
) -> Dict[str, Any]:
    scale = float(args.scale)

    img0 = read_image_rgb(left_path)
    img1 = read_image_rgb(right_path)

    img0 = cv2.resize(img0, fx=scale, fy=scale, dsize=None, interpolation=cv2.INTER_LINEAR)
    img1 = cv2.resize(img1, dsize=(img0.shape[1], img0.shape[0]), interpolation=cv2.INTER_LINEAR)

    img0_ori = img0.copy()
    H, W = img0.shape[:2]

    img0_tensor = torch.as_tensor(img0).float().permute(2, 0, 1)[None].cuda(non_blocking=True)
    img1_tensor = torch.as_tensor(img1).float().permute(2, 0, 1)[None].cuda(non_blocking=True)

    padder = InputPadder(img0_tensor.shape, divis_by=32, force_square=False)
    img0_tensor, img1_tensor = padder.pad(img0_tensor, img1_tensor)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.amp.autocast('cuda', enabled=True, dtype=AMP_DTYPE):
        if not args.hiera:
            disp = model.forward(
                img0_tensor,
                img1_tensor,
                iters=args.valid_iters,
                test_mode=True,
                optimize_build_volume='pytorch1'
            )
        else:
            disp = model.run_hierachical(
                img0_tensor,
                img1_tensor,
                iters=args.valid_iters,
                test_mode=True,
                small_ratio=0.5
            )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    disp = padder.unpad(disp.float())
    disp = disp.detach().cpu().numpy().reshape(H, W).astype(np.float32)
    disp = np.clip(disp, 0, None)

    raw_disp_for_save = disp.copy()

    vis = vis_disparity(raw_disp_for_save, min_val=None, max_val=None, cmap=None, color_map=cv2.COLORMAP_TURBO)
    imageio.imwrite(os.path.join(out_dirs['vis'], f'{stem}.png'), vis)
    write_pfm(os.path.join(out_dirs['pfm'], f'{stem}.pfm'), raw_disp_for_save)
    imageio.imwrite(os.path.join(out_dirs['png'], f'{stem}.png'), disparity_to_gray_png(raw_disp_for_save))

    pointcloud_paths = {}
    invalid_count = 0
    if args.remove_invisible:
        yy, xx = np.meshgrid(np.arange(disp.shape[0]), np.arange(disp.shape[1]), indexing='ij')
        us_right = xx - disp
        invalid = us_right < 0
        invalid_count = int(invalid.sum())
        disp = disp.copy()
        disp[invalid] = np.inf

    if args.get_pc:
        K, baseline = load_intrinsics(args.intrinsic_file, scale)
        with np.errstate(divide='ignore', invalid='ignore'):
            depth = K[0, 0] * baseline / disp
        xyz_map = depth2xyzmap(depth, K)
        pcd = toOpen3dCloud(xyz_map.reshape(-1, 3), img0_ori.reshape(-1, 3))

        points = np.asarray(pcd.points)
        keep_mask = np.isfinite(points).all(axis=1) & (points[:, 2] > 0) & (points[:, 2] <= args.zfar)
        keep_ids = np.flatnonzero(keep_mask)
        pcd = pcd.select_by_index(keep_ids)

        cloud_path = os.path.join(out_dirs['pointcloud'], f'{stem}.ply')
        o3d.io.write_point_cloud(cloud_path, pcd)
        pointcloud_paths['cloud'] = cloud_path

        depth_npy_path = os.path.join(out_dirs['pointcloud'], f'{stem}_depth_meter.npy')
        np.save(depth_npy_path, depth)
        pointcloud_paths['depth_npy'] = depth_npy_path

        if args.denoise_cloud:
            pcd = pcd.voxel_down_sample(voxel_size=args.denoise_voxel_size)
            _, ind = pcd.remove_radius_outlier(
                nb_points=args.denoise_nb_points,
                radius=args.denoise_radius,
            )
            pcd = pcd.select_by_index(ind)
            cloud_denoise_path = os.path.join(out_dirs['pointcloud'], f'{stem}_denoise.ply')
            o3d.io.write_point_cloud(cloud_denoise_path, pcd)
            pointcloud_paths['cloud_denoise'] = cloud_denoise_path

    stats = collect_runtime_stats(t0, t1, (H, W), batch_size=1)
    stats.update({
        'index_name': stem,
        'left_path': os.path.abspath(left_path),
        'right_path': os.path.abspath(right_path),
        'disp_vis_path': os.path.abspath(os.path.join(out_dirs['vis'], f'{stem}.png')),
        'disp_pfm_path': os.path.abspath(os.path.join(out_dirs['pfm'], f'{stem}.pfm')),
        'disp_png_path': os.path.abspath(os.path.join(out_dirs['png'], f'{stem}.png')),
        'remove_invisible': bool(args.remove_invisible),
        'invalid_pixels_after_remove_invisible': invalid_count,
        'get_pc': bool(args.get_pc),
        'denoise_cloud': bool(args.denoise_cloud),
    })
    stats.update(pointcloud_paths)

    save_json(os.path.join(out_dirs['log'], f'{stem}.json'), stats)
    logging.info(
        f'[{stem}] done | time={stats["wall_time_sec"]:.4f}s | '
        f'fps={stats["fps"]:.4f} | ram={stats["ram_rss_mb"]:.2f}MB | '
        f'gpu_max_alloc={stats.get("gpu_mem_max_allocated_mb", "N/A")}MB'
    )
    return stats


def build_model_and_args(args):
    with open(f'{os.path.dirname(args.model_dir)}/cfg.yaml', 'r', encoding='utf-8') as ff:
        cfg: Dict[str, Any] = yaml.safe_load(ff)

    for k, v in vars(args).items():
        if v is not None:
            cfg[k] = v

    merged_args = OmegaConf.create(cfg)
    public_args = sanitize_public_data(OmegaConf.to_container(merged_args, resolve=True))
    logging.info('args:\n%s', yaml.safe_dump(public_args, sort_keys=False))

    model = torch.load(merged_args.model_dir, map_location='cpu', weights_only=False)
    model.args.valid_iters = merged_args.valid_iters
    model.args.max_disp = merged_args.max_disp
    model.cuda().eval()
    return model, merged_args


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        'num_samples': len(rows),
    }
    if not rows:
        return summary

    numeric_keys = [
        'wall_time_sec', 'fps', 'latency_ms', 'ram_rss_mb', 'ram_vms_mb',
        'system_ram_percent', 'gpu_mem_allocated_mb', 'gpu_mem_reserved_mb',
        'gpu_mem_max_allocated_mb', 'gpu_mem_max_reserved_mb', 'gpu_util_percent',
        'gpu_mem_used_mb_nvml', 'gpu_mem_free_mb_nvml',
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
    parser = argparse.ArgumentParser(description='Stereo inference for single image or wildcard batch image inputs.')
    parser.add_argument('--model_dir', type=str, required=True, help='Path to model weights.')
    parser.add_argument('--left_file', type=str, required=True, help='Single left image path or wildcard path, e.g. /yourpath/left/*.png')
    parser.add_argument('--right_file', type=str, required=True, help='Single right image path or wildcard path, e.g. /yourpath/right/*.png')
    parser.add_argument('--out_dir', type=str, required=True, help='Output root directory.')

    parser.add_argument('--intrinsic_file', type=str, default='', help='Camera intrinsic + baseline file. Required only when --get_pc is enabled.')
    parser.add_argument('--remove_invisible', type=int, default=1, help='Set invisible disparity to inf before point cloud generation.')
    parser.add_argument('--denoise_cloud', type=int, default=0, help='Whether to denoise the generated point cloud.')
    parser.add_argument('--denoise_nb_points', type=int, default=30, help='Number of points for radius outlier removal.')
    parser.add_argument('--denoise_radius', type=float, default=0.03, help='Radius for point cloud denoising.')
    parser.add_argument('--denoise_voxel_size', type=float, default=0.001, help='Voxel size before outlier removal.')
    parser.add_argument('--scale', type=float, default=1.0, help='Resize scale for inference.')
    parser.add_argument('--hiera', type=int, default=0)
    parser.add_argument('--get_pc', type=int, default=0, help='Whether to save point cloud output. Default: 0')
    parser.add_argument('--valid_iters', type=int, default=8, help='Number of flow-field updates during forward pass.')
    parser.add_argument('--max_disp', type=int, default=192, help='Maximum disparity.')
    parser.add_argument('--zfar', type=float, default=100.0, help='Max depth to include in point cloud.')
    return parser.parse_args()


def main():
    args = parse_args()

    set_logging_format()
    set_seed(0)
    torch.autograd.set_grad_enabled(False)

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA device is required for this inference script.')

    if int(args.get_pc) and not args.intrinsic_file:
        raise ValueError('When --get_pc=1, --intrinsic_file must be provided.')

    out_dirs = make_output_dirs(args.out_dir, enable_pointcloud=bool(args.get_pc))
    file_handler = logging.FileHandler(os.path.join(out_dirs['log'], 'run.log'), mode='w', encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)

    pairs = build_pairs(args.left_file, args.right_file)
    logging.info(f'Found {len(pairs)} stereo pairs for inference.')

    model, args = build_model_and_args(args)

    rows: List[Dict[str, Any]] = []
    global_start = time.perf_counter()
    for idx, (left_path, right_path) in enumerate(pairs):
        stem = unique_stem(left_path, idx)
        row = infer_one_pair(model, args, left_path, right_path, stem, out_dirs)
        rows.append(row)
    global_end = time.perf_counter()

    summary = summarize_rows(rows)
    summary['total_wall_time_sec'] = round(global_end - global_start, 6)
    summary['output_root'] = os.path.abspath(out_dirs['root'])
    summary['num_pairs'] = len(pairs)

    save_json(os.path.join(out_dirs['log'], 'summary.json'), summary)
    save_summary_csv(os.path.join(out_dirs['log'], 'summary.csv'), rows)
    logging.info(f'All done. Results saved to: {public_path(out_dirs["root"])}')


if __name__ == '__main__':
    main()
