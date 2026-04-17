# Fast-FoundationStereo: Real-Time Zero-Shot Stereo Matching

This repository is the official implementation of our accepted CVPR 2026 paper.

[[Website]](https://nvlabs.github.io/Fast-FoundationStereo/) [[Paper]](https://arxiv.org/abs/2512.11130) [[Video]](https://www.youtube.com/watch?v=2BUYZojCzXE)

Authors: [Bowen Wen](https://wenbowen123.github.io/), [Shaurya Dewan](https://www.linkedin.com/in/shaurya-dewan-1b07231a2), [Stan Birchfield](https://research.nvidia.com/person/stan-birchfield)

# Abstract
Foundation stereo models achieve strong zero-shot generalization, but their computational cost is still too high for real-time applications. In contrast, efficient stereo architectures usually trade away robustness for speed and often require expensive domain-specific fine-tuning. To bridge this gap, we present Fast-FoundationStereo, a family of models that achieves strong zero-shot generalization at real-time frame rates for the first time. Our acceleration strategy combines three components: (1) knowledge distillation that compresses a hybrid backbone into a single efficient student network; (2) block-wise neural architecture search that discovers the best cost-filtering design under a latency budget while reducing the search complexity exponentially; and (3) structured pruning that removes redundancy from the iterative refinement modules. We also introduce an automatic pseudo-label generation pipeline to curate 1.4 million real-world stereo pairs and complement the synthetic training data used for distillation. The final models are more than 10x faster than FoundationStereo while retaining comparable zero-shot accuracy, establishing a new state of the art among real-time methods.

[Note] This model is designed for real-time applications. If you need the best possible offline accuracy, please refer to our earlier work, [FoundationStereo](https://github.com/NVlabs/FoundationStereo).

<p align="center">
  <img src="assets/intro.jpg" width="100%"/>
</p>

<td align="center">
  <img src="assets/intro_c.webp" width="60%"/>
</td>

<td align="center">
  <img src="assets/bp2_vs_runtime.jpg" width="60%"/>
</td>

# Environment Setup
- Option 1: Docker
```bash
docker build --network host -t ffs -f docker/dockerfile .
bash docker/run_container.sh
```

- Option 2: pip
```bash
conda create -n ffs python=3.12 && conda activate ffs
pip install torch==2.6.0 torchvision==0.21.0 xformers --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

# Checkpoints and Trade-Offs
Download the checkpoints from [here](https://drive.google.com/drive/folders/1HuTt7UIp7gQsMiDvJwVuWmKpvFzIIMap?usp=drive_link). All example paths below intentionally use `/yourpath` as a placeholder so that no local machine information is exposed in the public repository.

There are two main ways to trade speed for accuracy:
1. Try different checkpoints.
2. Adjust the runtime flags described in the next section.

| Checkpoint | valid_iters | PyTorch Runtime (ms) | TRT Runtime (ms) | Peak Memory (MB) |
|------------|-------------|----------------------|------------------|------------------|
| `23-36-37` | 8 | 49.4 | 23.4 | 653 |
| `23-36-37` | 4 | 41.1 | 18.4 | 653 |
| `20-26-39` | 8 | 43.6 | 19.4 | 651 |
| `20-26-39` | 4 | 37.5 | 16.4 | 651 |
| `20-30-48` | 8 | 38.4 | 16.6 | 646 |
| `20-30-48` | 4 | 29.3 | 14.0 | 646 |

# Run the Demo
```bash
python scripts/run_demo.py \
  --model_dir /yourpath/model_best_bp2_serialize.pth \
  --left_file /yourpath/left.png \
  --right_file /yourpath/right.png \
  --intrinsic_file /yourpath/K.txt \
  --out_dir /yourpath/output \
  --remove_invisible 0 \
  --denoise_cloud 1 \
  --scale 1 \
  --get_pc 1 \
  --valid_iters 8 \
  --max_disp 192 \
  --zfar 100
```

| Flag | Meaning |
|------|---------|
| `--model_dir` | Path to the trained checkpoint |
| `--left_file` | Left image path |
| `--right_file` | Right image path |
| `--intrinsic_file` | Camera intrinsic matrix and baseline file |
| `--out_dir` | Output directory |
| `--remove_invisible` | Ignore invisible regions before point-cloud generation (`0`: no, `1`: yes) |
| `--denoise_cloud` | Apply point-cloud denoising (`0`: no, `1`: yes) |
| `--scale` | Input image scale factor |
| `--get_pc` | Save point-cloud output (`0`: no, `1`: yes) |
| `--valid_iters` | Number of refinement updates during the forward pass |
| `--max_disp` | Maximum disparity for the cost volume. `192` is usually enough unless you need to observe very close objects such as `<0.1m`. Increasing this value reduces speed and increases memory usage. |
| `--zfar` | Maximum depth included in the point cloud |

See `scripts/run_demo.py` for the full list of flags.

**Tips**
- The left and right images should already be rectified and undistorted. In practice this means there should be no fisheye-like lens distortion and the epipolar lines should be horizontal. If you use a stereo camera such as ZED, this is often handled for you.
- Do not swap the left and right images. The left image must come from the left camera.
- We recommend lossless PNG files.
- The method works best on stereo RGB images, but we also tested monochrome and infrared stereo data such as Intel RealSense D4XX and observed good results.
- To export a point cloud for your own data, provide intrinsics explicitly. The first line of the intrinsics file is the flattened `1x9` intrinsic matrix and the second line is the stereo baseline in meters.
- The model performs better when the image width is below `1000`. You can use a smaller scale such as `--scale 0.5`, then upsample the depth map with nearest-neighbor interpolation if needed.
- For faster inference, reduce the input resolution with `--scale 0.5` and reduce the number of iterations with `--valid_iters 4`.
- The first run is slower because of compilation and warmup. Use a loop after warmup for real-time deployment.

Expected outputs:
- Disparity / depth
  <p align="center">
    <img src="assets/disp_vis.png" alt="Disparity visualization" width="100%">
  </p>

- Point cloud
  <p align="center">
    <img src="assets/pcl_vis.png" alt="Point cloud visualization" width="100%">
  </p>

# ONNX / TensorRT
For TensorRT, we recommend setting up the environment with Docker first.

```bash
python scripts/make_onnx.py \
  --model_dir /yourpath/model_best_bp2_serialize.pth \
  --save_path /yourpath/onnx_export \
  --height 448 \
  --width 640 \
  --valid_iters 8 \
  --max_disp 192
```

| Flag | Meaning |
|------|---------|
| `--model_dir` | Path to the trained checkpoint |
| `--save_path` | Output directory for exported ONNX files |
| `--height` | Input image height, preferably divisible by `32`. Smaller resolutions are faster. |
| `--width` | Input image width, preferably divisible by `32`. Smaller resolutions are faster. |
| `--valid_iters` | Number of update iterations during the forward pass. Smaller values are faster but may reduce quality. |
| `--max_disp` | Maximum disparity for the cost volume. `192` is usually enough unless very close objects must be captured. Increasing this value reduces speed and increases memory usage. |

See `scripts/make_onnx.py` for the complete list of export flags. Since some intermediate operations are not directly supported by TensorRT conversion, the model is split into two ONNX files.

Then convert the ONNX files to TensorRT:

```bash
trtexec --onnx=/yourpath/feature_runner.onnx --saveEngine=/yourpath/feature_runner.engine --fp16 --useCudaGraph
trtexec --onnx=/yourpath/post_runner.onnx --saveEngine=/yourpath/post_runner.engine --fp16 --useCudaGraph
```

TensorRT inference:

```bash
python scripts/run_demo_tensorrt.py \
  --onnx_dir /yourpath/engine_dir \
  --left_file /yourpath/left.png \
  --right_file /yourpath/right.png \
  --intrinsic_file /yourpath/K.txt \
  --out_dir /yourpath/output \
  --remove_invisible 0 \
  --denoise_cloud 1 \
  --get_pc 1 \
  --zfar 100
```

# Internet-Scale Pseudo-Label Generation
Real-world data is more diverse and realistic than synthetic data, but collecting real stereo pairs with metric depth ground truth is extremely difficult. To address this problem, we introduce an automatic data curation pipeline that generates pseudo labels for internet-scale stereo imagery from [Stereo4D](https://stereo4d.github.io/). **Top figure:** pseudo-label generation pipeline for real-world internet stereo data. **Bottom figure:** visualization of the pseudo labels we produce.

<p align="center">
  <img src="assets/stereo4d.jpg" width="50%">
</p>

Below is a visualization of intermediate results from the pseudo-labeling pipeline. In the rightmost column, a green check or red cross indicates whether a sample is kept for training based on the percentage of positive pixels in the consistency mask. The curation pipeline automatically discovers failure cases in noisy internet data, including subtitles, mosaics, and overly difficult examples that are not suitable for training. The final pseudo labels can also correct FoundationStereo errors in sky regions.

<p align="center">
  <img src="assets/stereo4d_labeling.jpg" width="100%">
</p>

The dataset is available on HuggingFace: https://huggingface.co/datasets/nvidia/ffs_stereo4d

# Citation
```bibtex
@article{wen2026fastfoundationstereo,
  title={{Fast-FoundationStereo}: Real-Time Zero-Shot Stereo Matching},
  author={Bowen Wen and Shaurya Dewan and Stan Birchfield},
  journal={CVPR},
  year={2026}
}
```

# Contact
For questions or business inquiries, please contact [Bowen Wen](https://wenbowen123.github.io/) (bowenw@nvidia.com).

# Acknowledgements
We thank Xutong Ren, Karsten Patzwaldt, Yonggan Fu, Saurav Muralidharan, Han Cai, Pavlo Molchanov, Yu Wang, Varun Praveen, Joseph Aribido, and Jun Gao for early in-depth discussions on this project. We also thank the NVIDIA Isaac and TAO teams for engineering support and valuable discussions. We are grateful to the authors of [FoundationStereo](https://github.com/NVlabs/FoundationStereo), [Selective-IGEV](https://github.com/Windsrain/Selective-Stereo), [Stereo4D](https://github.com/Stereo4d/stereo4d-code), and [RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo) for releasing their code. Finally, we thank the CVPR reviewers and area chairs for their constructive feedback.
