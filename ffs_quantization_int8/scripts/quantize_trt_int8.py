import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import onnx
import onnxruntime as ort
import tensorrt as trt
import torch
import yaml

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(f'{code_dir}/../')

from core.submodule import build_gwc_volume_triton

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
    parser = argparse.ArgumentParser(description='Build TensorRT INT8 engines for exported stereo ONNX models.')
    parser.add_argument('--onnx_dir', type=str, default='/yourpath/onnx_dir', help='Directory containing feature_runner.onnx, post_runner.onnx and onnx.yaml.')
    parser.add_argument('--save_dir', type=str, default='/yourpath/int8_engine_dir', help='Directory to save INT8 TensorRT engines and reports.')
    parser.add_argument('--left_file', type=str, default='/yourpath/left/*.png', help='Calibration left image path or wildcard.')
    parser.add_argument('--right_file', type=str, default='/yourpath/right/*.png', help='Calibration right image path or wildcard.')
    parser.add_argument('--num_calib', type=int, default=0, help='Number of calibration pairs to use. 0 means use all pairs.')
    parser.add_argument('--workspace_gb', type=float, default=6.0, help='TensorRT workspace size in GB.')
    parser.add_argument('--force_rebuild', type=int, default=1, help='Whether to ignore existing calibration cache and rebuild engines.')
    parser.add_argument('--use_fp16_fallback', type=int, default=1, help='Enable FP16 fallback for layers that cannot run in INT8.')
    parser.add_argument('--trt_log_level', type=str, default='WARNING', choices=['VERBOSE', 'INFO', 'WARNING', 'ERROR', 'INTERNAL_ERROR'])
    return parser.parse_args()


def setup_logger(save_dir: str) -> str:
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, 'build_int8.log')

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


def read_image_rgb(path: str) -> np.ndarray:
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.tile(img[..., None], (1, 1, 3))
    return img[..., :3]


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def save_json(path: str, data: Dict[str, Any]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(sanitize_public_data(data), f, ensure_ascii=False, indent=2)


def resolve_trt_log_level(name: str) -> trt.Logger.Severity:
    return getattr(trt.Logger, name)


def get_onnx_io_shapes(onnx_path: str) -> Dict[str, Tuple[int, ...]]:
    model = onnx.load(onnx_path)
    initializer_names = {tensor.name for tensor in model.graph.initializer}
    shapes: Dict[str, Tuple[int, ...]] = {}
    for value in model.graph.input:
        if value.name in initializer_names:
            continue
        dims: List[int] = []
        for dim in value.type.tensor_type.shape.dim:
            if dim.dim_value > 0:
                dims.append(int(dim.dim_value))
            else:
                raise ValueError(f'Input {value.name} in {onnx_path} has dynamic or unknown shape, which is unsupported here.')
        shapes[value.name] = tuple(dims)
    return shapes


def describe_engine(engine: trt.ICudaEngine) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        'name': engine.name,
        'num_io_tensors': int(engine.num_io_tensors),
    }
    tensors: List[Dict[str, Any]] = []
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        tensors.append({
            'name': tensor_name,
            'shape': list(engine.get_tensor_shape(tensor_name)),
            'dtype': str(engine.get_tensor_dtype(tensor_name)),
            'mode': str(engine.get_tensor_mode(tensor_name)),
        })
    info['tensors'] = tensors
    return info


def preprocess_pair(left_path: str, right_path: str, height: int, width: int) -> Dict[str, np.ndarray]:
    left = read_image_rgb(left_path)
    right = read_image_rgb(right_path)
    if left.shape[:2] != right.shape[:2]:
        raise ValueError(f'Image shape mismatch: left={left.shape[:2]}, right={right.shape[:2]}')
    left = cv2.resize(left, dsize=(width, height), interpolation=cv2.INTER_LINEAR)
    right = cv2.resize(right, dsize=(width, height), interpolation=cv2.INTER_LINEAR)
    left = np.ascontiguousarray(left.transpose(2, 0, 1)[None].astype(np.float32))
    right = np.ascontiguousarray(right.transpose(2, 0, 1)[None].astype(np.float32))
    return {'left': left, 'right': right}


class FeatureCalibrationSource:
    def __init__(self, pairs: List[Tuple[str, str]], height: int, width: int):
        self.pairs = pairs
        self.height = height
        self.width = width

    def __len__(self) -> int:
        return len(self.pairs)

    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        for left_path, right_path in self.pairs:
            yield preprocess_pair(left_path, right_path, self.height, self.width)


class PostCalibrationSource:
    def __init__(
        self,
        feature_onnx_path: str,
        pairs: List[Tuple[str, str]],
        image_height: int,
        image_width: int,
        max_disp: int,
        cv_group: int,
        normalize: bool,
    ):
        self.feature_onnx_path = feature_onnx_path
        self.pairs = pairs
        self.image_height = image_height
        self.image_width = image_width
        self.max_disp = max_disp
        self.cv_group = cv_group
        self.normalize = normalize

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(feature_onnx_path, sess_options=sess_options, providers=['CPUExecutionProvider'])
        self.output_names = [output.name for output in self.session.get_outputs()]

    def __len__(self) -> int:
        return len(self.pairs)

    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        for idx, (left_path, right_path) in enumerate(self.pairs):
            inputs = preprocess_pair(left_path, right_path, self.image_height, self.image_width)
            outputs = self.session.run(self.output_names, inputs)
            output_map = {name: value.astype(np.float32, copy=False) for name, value in zip(self.output_names, outputs)}

            feat_left = torch.from_numpy(output_map['features_left_04']).to(device='cuda', dtype=torch.float16, non_blocking=False)
            feat_right = torch.from_numpy(output_map['features_right_04']).to(device='cuda', dtype=torch.float16, non_blocking=False)
            with torch.no_grad():
                gwc_volume = build_gwc_volume_triton(
                    feat_left,
                    feat_right,
                    self.max_disp // 4,
                    self.cv_group,
                    normalize=self.normalize,
                ).float().cpu().numpy()
            output_map['gwc_volume'] = np.ascontiguousarray(gwc_volume.astype(np.float32, copy=False))
            logging.info(f'Prepared post calibration tensor set {idx + 1}/{len(self.pairs)}.')
            yield output_map


class TensorDictMinMaxCalibrator(trt.IInt8MinMaxCalibrator):
    def __init__(
        self,
        data_source: Iterable[Dict[str, np.ndarray]],
        cache_file: str,
        force_rebuild: bool,
        source_name: str,
    ):
        super().__init__()
        self.data_iter = iter(data_source)
        self.cache_file = cache_file
        self.force_rebuild = bool(force_rebuild)
        self.source_name = source_name
        self.batch_count = 0
        self.device_tensors: Dict[str, torch.Tensor] = {}

    def get_batch_size(self) -> int:
        return 1

    def get_batch(self, names: List[str]):
        try:
            batch = next(self.data_iter)
        except StopIteration:
            logging.info(f'Calibration finished for {self.source_name}. Total batches: {self.batch_count}.')
            return None

        ptrs: List[int] = []
        for name in names:
            if name not in batch:
                raise KeyError(f'Missing calibration input "{name}" for {self.source_name}. Available keys: {sorted(batch.keys())}')
            tensor = torch.from_numpy(np.ascontiguousarray(batch[name])).to(device='cuda', dtype=torch.float32, non_blocking=False)
            self.device_tensors[name] = tensor
            ptrs.append(int(tensor.data_ptr()))

        self.batch_count += 1
        if self.batch_count == 1 or self.batch_count % 5 == 0:
            logging.info(f'Feeding calibration batch {self.batch_count} for {self.source_name}.')
        return ptrs

    def read_calibration_cache(self):
        if self.force_rebuild:
            return None
        if os.path.isfile(self.cache_file):
            logging.info(f'Loading existing calibration cache: {public_path(self.cache_file)}')
            with open(self.cache_file, 'rb') as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        os.makedirs(os.path.dirname(self.cache_file), exist_ok=True)
        with open(self.cache_file, 'wb') as f:
            f.write(cache)
        logging.info(f'Wrote calibration cache: {public_path(self.cache_file)}')


def build_serialized_engine(
    onnx_path: str,
    engine_path: str,
    calibration_source: Iterable[Dict[str, np.ndarray]],
    cache_path: str,
    workspace_gb: float,
    use_fp16_fallback: bool,
    force_rebuild: bool,
    trt_log_level: str,
) -> Dict[str, Any]:
    severity = resolve_trt_log_level(trt_log_level)
    logger = trt.Logger(severity)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, 'rb') as f:
        ok = parser.parse(f.read())
    if not ok:
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f'Failed to parse ONNX: {onnx_path}\n' + '\n'.join(errors))

    input_shapes = get_onnx_io_shapes(onnx_path)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_flag(trt.BuilderFlag.INT8)
    if use_fp16_fallback and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    profile = builder.create_optimization_profile()
    for name, shape in input_shapes.items():
        profile.set_shape(name, shape, shape, shape)
    config.add_optimization_profile(profile)
    config.set_calibration_profile(profile)
    config.int8_calibrator = TensorDictMinMaxCalibrator(
        data_source=calibration_source,
        cache_file=cache_path,
        force_rebuild=force_rebuild,
        source_name=os.path.basename(onnx_path),
    )

    build_start = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    build_end = time.perf_counter()
    if serialized is None:
        raise RuntimeError(f'Failed to build TensorRT engine for {onnx_path}')

    engine_bytes = bytes(serialized)
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    with open(engine_path, 'wb') as f:
        f.write(engine_bytes)

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    if engine is None:
        raise RuntimeError(f'Failed to deserialize TensorRT engine for {engine_path}')

    inspector_path = os.path.splitext(engine_path)[0] + '.engine_inspector.json'
    inspector = engine.create_engine_inspector()
    with open(inspector_path, 'w', encoding='utf-8') as f:
        f.write(inspector.get_engine_information(trt.LayerInformationFormat.JSON))

    engine_info = describe_engine(engine)
    engine_info.update({
        'onnx_path': os.path.abspath(onnx_path),
        'engine_path': os.path.abspath(engine_path),
        'engine_size_bytes': os.path.getsize(engine_path),
        'calibration_cache': os.path.abspath(cache_path),
        'engine_inspector_path': os.path.abspath(inspector_path),
        'build_time_sec': round(build_end - build_start, 6),
        'platform_has_fast_fp16': bool(builder.platform_has_fast_fp16),
        'platform_has_fast_int8': bool(builder.platform_has_fast_int8),
        'workspace_gb': float(workspace_gb),
        'use_fp16_fallback': bool(use_fp16_fallback),
        'input_shapes': {k: list(v) for k, v in input_shapes.items()},
    })
    return engine_info


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required to build and calibrate TensorRT INT8 engines.')

    log_path = setup_logger(args.save_dir)
    onnx_dir = os.path.abspath(args.onnx_dir)
    save_dir = os.path.abspath(args.save_dir)
    pairs = build_pairs(args.left_file, args.right_file)
    if args.num_calib > 0:
        pairs = pairs[:args.num_calib]
    if not pairs:
        raise RuntimeError('Calibration pair list is empty.')

    feature_onnx = os.path.join(onnx_dir, 'feature_runner.onnx')
    post_onnx = os.path.join(onnx_dir, 'post_runner.onnx')
    cfg_path = os.path.join(onnx_dir, 'onnx.yaml')
    if not os.path.isfile(feature_onnx):
        raise FileNotFoundError(f'Cannot find {feature_onnx}')
    if not os.path.isfile(post_onnx):
        raise FileNotFoundError(f'Cannot find {post_onnx}')
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f'Cannot find {cfg_path}')

    cfg = load_yaml(cfg_path)
    feature_shapes = get_onnx_io_shapes(feature_onnx)
    image_height = int(feature_shapes['left'][2])
    image_width = int(feature_shapes['left'][3])
    max_disp = int(cfg.get('max_disp', 192))
    cv_group = int(cfg.get('cv_group', 8))
    normalize = bool(cfg.get('normalize', True))

    logging.info(f'Calibration pairs: {len(pairs)}')
    logging.info(f'Feature input size: height={image_height}, width={image_width}')
    logging.info(f'max_disp={max_disp}, cv_group={cv_group}, normalize={normalize}')

    cfg_to_save = dict(cfg)
    cfg_to_save.setdefault('image_size', [image_height, image_width])
    cfg_to_save.setdefault('export_height', image_height)
    cfg_to_save.setdefault('export_width', image_width)

    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, 'onnx.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg_to_save, f, allow_unicode=True, sort_keys=True)

    feature_engine_path = os.path.join(save_dir, 'feature_runner.engine')
    post_engine_path = os.path.join(save_dir, 'post_runner.engine')
    feature_cache = os.path.join(save_dir, 'feature_runner.calib')
    post_cache = os.path.join(save_dir, 'post_runner.calib')

    feature_source = FeatureCalibrationSource(pairs, image_height, image_width)
    feature_info = build_serialized_engine(
        onnx_path=feature_onnx,
        engine_path=feature_engine_path,
        calibration_source=feature_source,
        cache_path=feature_cache,
        workspace_gb=args.workspace_gb,
        use_fp16_fallback=bool(args.use_fp16_fallback),
        force_rebuild=bool(args.force_rebuild),
        trt_log_level=args.trt_log_level,
    )

    post_source = PostCalibrationSource(
        feature_onnx_path=feature_onnx,
        pairs=pairs,
        image_height=image_height,
        image_width=image_width,
        max_disp=max_disp,
        cv_group=cv_group,
        normalize=normalize,
    )
    post_info = build_serialized_engine(
        onnx_path=post_onnx,
        engine_path=post_engine_path,
        calibration_source=post_source,
        cache_path=post_cache,
        workspace_gb=args.workspace_gb,
        use_fp16_fallback=bool(args.use_fp16_fallback),
        force_rebuild=bool(args.force_rebuild),
        trt_log_level=args.trt_log_level,
    )

    report = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'onnx_dir': onnx_dir,
        'save_dir': save_dir,
        'cfg_path': os.path.abspath(cfg_path),
        'log_path': os.path.abspath(log_path),
        'calibration': {
            'num_pairs': len(pairs),
            'left_pattern': args.left_file,
            'right_pattern': args.right_file,
            'pairs': [{'left': os.path.abspath(left), 'right': os.path.abspath(right)} for left, right in pairs],
            'image_height': image_height,
            'image_width': image_width,
        },
        'build_args': vars(args),
        'feature_engine': feature_info,
        'post_engine': post_info,
    }
    save_json(os.path.join(save_dir, 'build_int8_report.json'), report)
    logging.info(f'INT8 build finished. Report saved to: {public_path(os.path.join(save_dir, "build_int8_report.json"))}')


if __name__ == '__main__':
    main()
