import argparse
import json
import logging
import os
import sys
import traceback
from typing import Any, Dict, List

os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

code_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{code_dir}/../')

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from core.foundation_stereo import (
    FastFoundationStereo,
    TrtFeatureRunner,
    TrtPostRunner,
    build_gwc_volume_triton,
)
import Utils as U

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


class FoundationStereoOnnx(FastFoundationStereo):
    def __init__(self, args):
        super().__init__(args)

    @torch.no_grad()
    def forward(self, left, right):
        with torch.amp.autocast('cuda', enabled=True, dtype=U.AMP_DTYPE):
            disp = FastFoundationStereo.forward(
                self,
                left,
                right,
                iters=self.args.valid_iters,
                test_mode=True,
                optimize_build_volume=False
            )
        return disp


def parse_args():
    parser = argparse.ArgumentParser(description='Export ONNX and validate exported models.')
    code_dir = os.path.dirname(os.path.abspath(__file__))

    parser.add_argument(
        '--model_dir',
        type=str,
        default='/yourpath/model_best_bp2_serialize.pth',
        help='Path to model weights.'
    )
    parser.add_argument(
        '--save_path',
        type=str,
        default='/yourpath/onnx_export',
        help='Directory to save exported ONNX files and validation reports.'
    )
    parser.add_argument(
        '--height',
        type=int,
        default=640,
        help='Export input height. Must be divisible by 32.'
    )
    parser.add_argument(
        '--width',
        type=int,
        default=480,
        help='Export input width. Must be divisible by 32.'
    )
    parser.add_argument(
        '--valid_iters',
        type=int,
        default=8,
        help='Number of update iterations during inference.'
    )
    parser.add_argument(
        '--max_disp',
        type=int,
        default=192,
        help='Maximum disparity.'
    )
    parser.add_argument(
        '--opset_version',
        type=int,
        default=17,
        help='ONNX opset version.'
    )
    parser.add_argument(
        '--check_onnx',
        type=int,
        default=1,
        help='Whether to validate exported ONNX. 1: yes, 0: no.'
    )
    parser.add_argument(
        '--check_with_onnxruntime',
        type=int,
        default=1,
        help='Whether to run ONNX Runtime smoke test. 1: yes, 0: no.'
    )

    parser.add_argument('--corr_levels', type=int, default=2, help='number of levels in the correlation pyramid')
    parser.add_argument('--mixed_precision', default=True, action='store_true', help='use mixed precision')
    parser.add_argument('--corr_radius', type=int, default=4, help='width of the correlation pyramid')
    parser.add_argument('--n_downsample', type=int, default=2, help='resolution of the disparity field (1/2^K)')
    parser.add_argument('--n_gru_layers', type=int, default=1, help='number of hidden GRU levels')
    parser.add_argument('--low_memory', type=int, default=1, help='reduce memory usage')

    return parser.parse_args()


def setup_logger(save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter('[%(asctime)s] %(levelname)s - %(message)s')
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    fh = logging.FileHandler(os.path.join(save_dir, 'export_onnx.log'), mode='w', encoding='utf-8')
    fh.setFormatter(formatter)
    logger.addHandler(fh)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def summarize_array(name: str, arr: np.ndarray) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        'name': name,
        'shape': list(arr.shape),
        'dtype': str(arr.dtype),
        'is_finite': bool(np.isfinite(arr).all()),
    }
    if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
        info.update({
            'min': float(np.nanmin(arr)),
            'max': float(np.nanmax(arr)),
            'mean': float(np.nanmean(arr)),
            'std': float(np.nanstd(arr)),
        })
    return info


def compare_arrays(name: str, ref: np.ndarray, pred: np.ndarray, atol: float = 1e-3, rtol: float = 1e-3) -> Dict[str, Any]:
    if ref.shape != pred.shape:
        return {
            'name': name,
            'same_shape': False,
            'ref_shape': list(ref.shape),
            'pred_shape': list(pred.shape),
            'allclose': False,
        }

    abs_diff = np.abs(ref.astype(np.float32) - pred.astype(np.float32))
    return {
        'name': name,
        'same_shape': True,
        'ref_shape': list(ref.shape),
        'pred_shape': list(pred.shape),
        'max_abs_diff': float(abs_diff.max()) if abs_diff.size else 0.0,
        'mean_abs_diff': float(abs_diff.mean()) if abs_diff.size else 0.0,
        'allclose': bool(np.allclose(ref, pred, atol=atol, rtol=rtol)),
        'atol': atol,
        'rtol': rtol,
    }


def write_json(path: str, data: Dict[str, Any]):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(sanitize_public_data(data), f, ensure_ascii=False, indent=2)


def get_ort_session(onnx_path: str):
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise ImportError('onnxruntime is not installed. Please install onnxruntime or onnxruntime-gpu.') from e

    available = ort.get_available_providers()
    providers: List[str] = []
    if 'CUDAExecutionProvider' in available:
        providers.append('CUDAExecutionProvider')
    if 'CPUExecutionProvider' in available:
        providers.append('CPUExecutionProvider')
    if not providers:
        raise RuntimeError(f'No valid ONNX Runtime providers found. Available providers: {available}')

    sess = ort.InferenceSession(onnx_path, providers=providers)
    return sess, providers


def validate_onnx_structure(onnx_path: str) -> Dict[str, Any]:
    try:
        import onnx
    except ImportError as e:
        raise ImportError('onnx is not installed. Please install onnx.') from e

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)

    graph_info = {
        'num_nodes': len(model.graph.node),
        'num_inputs': len(model.graph.input),
        'num_outputs': len(model.graph.output),
        'num_initializers': len(model.graph.initializer),
        'ir_version': int(model.ir_version),
        'producer_name': str(model.producer_name),
    }

    try:
        inferred = onnx.shape_inference.infer_shapes(model)
        graph_info['shape_inference_ok'] = True
        graph_info['inferred_num_value_info'] = len(inferred.graph.value_info)
    except Exception as e:
        graph_info['shape_inference_ok'] = False
        graph_info['shape_inference_error'] = str(e)

    return graph_info


@torch.no_grad()
def validate_feature_onnx(
    feature_onnx_path: str,
    left_img: torch.Tensor,
    right_img: torch.Tensor,
    feature_runner: torch.nn.Module,
    save_dir: str,
    run_ort: bool = True,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        'onnx_path': os.path.abspath(feature_onnx_path),
    }

    report['structure_check'] = validate_onnx_structure(feature_onnx_path)

    if not run_ort:
        report['ort_check_skipped'] = True
        return report

    sess, providers = get_ort_session(feature_onnx_path)
    report['ort_providers'] = providers

    ort_inputs = {
        'left': to_numpy(left_img),
        'right': to_numpy(right_img),
    }

    ort_outputs = sess.run(None, ort_inputs)
    pt_outputs = feature_runner(left_img, right_img)

    output_names = [
        'features_left_04',
        'features_left_08',
        'features_left_16',
        'features_left_32',
        'features_right_04',
        'stem_2x',
    ]

    output_summaries = []
    comparisons = []
    for name, pt_out, ort_out in zip(output_names, pt_outputs, ort_outputs):
        pt_np = to_numpy(pt_out)
        ort_np = np.asarray(ort_out)
        output_summaries.append({
            'pytorch': summarize_array(f'{name}_pytorch', pt_np),
            'onnxruntime': summarize_array(f'{name}_onnxruntime', ort_np),
        })
        comparisons.append(compare_arrays(name, pt_np, ort_np, atol=5e-2, rtol=5e-2))

    report['output_summaries'] = output_summaries
    report['comparisons'] = comparisons
    report['all_outputs_same_shape'] = all(x.get('same_shape', False) for x in comparisons)
    report['all_outputs_allclose'] = all(x.get('allclose', False) for x in comparisons)

    write_json(os.path.join(save_dir, 'feature_runner_check.json'), report)
    return report


@torch.no_grad()
def validate_post_onnx(
    post_onnx_path: str,
    pt_inputs: Dict[str, torch.Tensor],
    post_runner: torch.nn.Module,
    save_dir: str,
    run_ort: bool = True,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        'onnx_path': os.path.abspath(post_onnx_path),
    }

    report['structure_check'] = validate_onnx_structure(post_onnx_path)

    if not run_ort:
        report['ort_check_skipped'] = True
        return report

    sess, providers = get_ort_session(post_onnx_path)
    report['ort_providers'] = providers

    ort_inputs = {k: to_numpy(v) for k, v in pt_inputs.items()}
    ort_outputs = sess.run(None, ort_inputs)

    pt_disp = post_runner(
        pt_inputs['features_left_04'],
        pt_inputs['features_left_08'],
        pt_inputs['features_left_16'],
        pt_inputs['features_left_32'],
        pt_inputs['features_right_04'],
        pt_inputs['stem_2x'],
        pt_inputs['gwc_volume'],
    )

    pt_np = to_numpy(pt_disp)
    ort_np = np.asarray(ort_outputs[0])

    report['output_summaries'] = {
        'pytorch': summarize_array('disp_pytorch', pt_np),
        'onnxruntime': summarize_array('disp_onnxruntime', ort_np),
    }
    report['comparison'] = compare_arrays('disp', pt_np, ort_np, atol=5e-2, rtol=5e-2)
    report['same_shape'] = report['comparison'].get('same_shape', False)
    report['allclose'] = report['comparison'].get('allclose', False)

    write_json(os.path.join(save_dir, 'post_runner_check.json'), report)
    return report


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for ONNX export.')

    if args.height % 32 != 0 or args.width % 32 != 0:
        raise ValueError(f'height and width must be divisible by 32, got {args.height} x {args.width}')

    os.makedirs(args.save_path, exist_ok=True)
    setup_logger(args.save_path)

    logging.info('Loading model...')
    model = torch.load(args.model_dir, map_location='cpu', weights_only=False)
    model.args.max_disp = args.max_disp
    model.args.valid_iters = args.valid_iters
    model.cuda().eval()

    feature_runner = TrtFeatureRunner(model).cuda().eval()
    post_runner = TrtPostRunner(model).cuda().eval()

    left_img = torch.randn(1, 3, args.height, args.width, device='cuda', dtype=torch.float32) * 255.0
    right_img = torch.randn(1, 3, args.height, args.width, device='cuda', dtype=torch.float32) * 255.0

    feature_onnx_path = os.path.join(args.save_path, 'feature_runner.onnx')
    post_onnx_path = os.path.join(args.save_path, 'post_runner.onnx')
    yaml_path = os.path.join(args.save_path, 'onnx.yaml')
    summary_path = os.path.join(args.save_path, 'export_validation_summary.json')

    logging.info('Exporting feature_runner.onnx ...')
    torch.onnx.export(
        feature_runner,
        (left_img, right_img),
        feature_onnx_path,
        opset_version=args.opset_version,
        input_names=['left', 'right'],
        output_names=[
            'features_left_04',
            'features_left_08',
            'features_left_16',
            'features_left_32',
            'features_right_04',
            'stem_2x',
        ],
        do_constant_folding=True,
    )

    logging.info('Preparing intermediate tensors for post_runner export...')
    features_left_04, features_left_08, features_left_16, features_left_32, features_right_04, stem_2x = feature_runner(left_img, right_img)
    gwc_volume = build_gwc_volume_triton(
        features_left_04.half(),
        features_right_04.half(),
        args.max_disp // 4,
        model.cv_group
    )

    logging.info('Exporting post_runner.onnx ...')
    torch.onnx.export(
        post_runner,
        (
            features_left_04,
            features_left_08,
            features_left_16,
            features_left_32,
            features_right_04,
            stem_2x,
            gwc_volume,
        ),
        post_onnx_path,
        opset_version=args.opset_version,
        input_names=[
            'features_left_04',
            'features_left_08',
            'features_left_16',
            'features_left_32',
            'features_right_04',
            'stem_2x',
            'gwc_volume',
        ],
        output_names=['disp'],
        do_constant_folding=True,
    )

    logging.info('Saving ONNX config yaml ...')
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(OmegaConf.to_container(model.args), f, allow_unicode=True)

    summary: Dict[str, Any] = {
        'export': {
            'model_dir': os.path.abspath(args.model_dir),
            'save_path': os.path.abspath(args.save_path),
            'height': args.height,
            'width': args.width,
            'valid_iters': args.valid_iters,
            'max_disp': args.max_disp,
            'opset_version': args.opset_version,
            'feature_onnx_path': os.path.abspath(feature_onnx_path),
            'post_onnx_path': os.path.abspath(post_onnx_path),
            'yaml_path': os.path.abspath(yaml_path),
        }
    }

    if args.check_onnx:
        logging.info('Validating exported ONNX files ...')
        pt_inputs = {
            'features_left_04': features_left_04,
            'features_left_08': features_left_08,
            'features_left_16': features_left_16,
            'features_left_32': features_left_32,
            'features_right_04': features_right_04,
            'stem_2x': stem_2x,
            'gwc_volume': gwc_volume,
        }

        feature_report = validate_feature_onnx(
            feature_onnx_path,
            left_img,
            right_img,
            feature_runner,
            args.save_path,
            run_ort=bool(args.check_with_onnxruntime),
        )
        post_report = validate_post_onnx(
            post_onnx_path,
            pt_inputs,
            post_runner,
            args.save_path,
            run_ort=bool(args.check_with_onnxruntime),
        )

        summary['feature_runner_check'] = feature_report
        summary['post_runner_check'] = post_report
        summary['all_checks_passed'] = bool(
            feature_report['structure_check']
            and post_report['structure_check']
            and feature_report.get('all_outputs_same_shape', True)
            and post_report.get('same_shape', True)
        )

        if args.check_with_onnxruntime:
            summary['all_checks_passed'] = bool(
                summary['all_checks_passed']
                and feature_report.get('all_outputs_allclose', False)
                and post_report.get('allclose', False)
            )
    else:
        summary['check_skipped'] = True
        summary['all_checks_passed'] = True

    write_json(summary_path, summary)

    logging.info('Export completed.')
    logging.info(f'feature_runner.onnx: {public_path(feature_onnx_path)}')
    logging.info(f'post_runner.onnx:    {public_path(post_onnx_path)}')
    logging.info(f'onnx.yaml:           {public_path(yaml_path)}')
    logging.info(f'summary.json:        {public_path(summary_path)}')
    logging.info(f'all_checks_passed:   {summary["all_checks_passed"]}')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        err = {
            'error': str(e),
            'traceback': traceback.format_exc(),
        }
        print(json.dumps(err, ensure_ascii=False, indent=2))
        raise
