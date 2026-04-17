<p align="center"><b>Model Card - Fast-FoundationStereo</b></p>

# Overview

## Description
Fast-FoundationStereo estimates per-pixel disparity from a rectified stereo image pair. It is a transformer-based foundation stereo model that is optimized for real-time inference while maintaining strong generalization. This model is intended for research and evaluation use.

### License / Terms of Use
The code is released under the NVIDIA source code license:
https://github.com/NVlabs/FoundationStereo/blob/master/LICENSE

### Deployment Regions
Global

### Use Cases
This model is intended for computer vision researchers and developers, especially users working on depth estimation, 3D reconstruction, object detection, pose estimation, and scene understanding.

### Release Date
Released on GitHub on February 1, 2026:
https://github.com/NVlabs/Fast-FoundationStereo

## Reference
[Fast-FoundationStereo: Real-Time Zero-Shot Stereo Matching](https://arxiv.org/abs/2512.11130)

## Model Architecture
**Architecture type:** Transformer + convolutional neural network (CNN)

**Network structure:** The network contains three main parts:
1. An EdgeNeXt student module distilled from the original FoundationStereo feature extractor
2. A set of matching modules with long-range dependency modeling using CNN and Transformer blocks
3. A compact set of convGRU refinement modules

**Number of parameters:** 14.6 million

## Inputs
**Input type:** A rectified stereo image pair

**Input format:** RGB

**Input description:** The model takes rectified stereo images, such as 2D images captured by cameras like ZED. A stereo baseline is additionally required if disparity must be converted to metric depth.

**Other input properties**
- No alpha channel
- 24-bit color depth

## Outputs
**Output type:** Disparity image

**Output format:** 16-bit unsigned integer

**Output description:** The model outputs a dense 2D disparity map.

**Other output properties**
- No alpha channel
- No post-processing required
- 16-bit depth

The model is designed and optimized for NVIDIA GPU-accelerated systems. By leveraging NVIDIA hardware and software such as CUDA libraries, it delivers faster training and inference than CPU-only alternatives.

## Software Integration
**Runtime engine:** Not applicable

**Supported hardware microarchitecture:** NVIDIA Ampere

**Preferred / supported operating system:** Linux

## Model Version
v1.0: Initial model version with full functionality, no pruning, and completed training

# Training and Evaluation Data

## Training Dataset
**Data modality:** Images

**Training scale:** 1 million to 1 billion images

**Links:** Internal proprietary datasets and the Stereo4D dataset

**Collection method:** Mixed (synthetic / automatic / sensor)

**Labeling method:** Mixed (synthetic / automatic / sensor)

**Properties:** The training data includes:
1. A large-scale synthetic dataset with 1.4 million stereo pairs covering diverse objects and scenes with high realism
2. Stereo4D real-world data collected from external sources

## Test Dataset
**Link:** Middlebury dataset

**Collection method:** Automatic / sensor

**Labeling method:** Automatic / sensor

**Properties:** This dataset covers a broad set of scenes with diverse 3D assets, randomized camera parameters, and high fidelity in both rendering and spatial layout.

## Evaluation Datasets
- We evaluate the model on well-known public stereo leaderboards:
  Middlebury: https://vision.middlebury.edu/stereo/
- Classic dense stereo benchmark developed by Middlebury College:
  ETH3D: https://www.eth3d.net/
- Popular stereo benchmark developed by ETH:
  KITTI: https://www.cvlibs.net/datasets/kitti/eval_stereo.php

**Collection method:** Automatic / sensor

**Labeling method:** Automatic / sensor

**Properties**
- The Middlebury stereo dataset contains high-resolution stereo image sequences with complex geometry and pixel-accurate disparity ground truth. The ground truth is obtained with a combination of structured light and infrared coating.
- ETH3D is a multi-view stereo / 3D reconstruction benchmark with both indoor and outdoor scenes. Ground-truth geometry is acquired with high-precision laser scanners, and images are captured using DSLR cameras and synchronized multi-camera rigs with different fields of view.
- KITTI stereo is a foundational benchmark for autonomous driving. It provides real-world high-resolution stereo images collected from moving vehicles in diverse urban environments, together with accurate depth ground truth.

## Inference
**Engine:** TensorRT

**Test hardware**
- ZED stereo camera
- NVIDIA RTX 3090

## Ethical Considerations
NVIDIA considers trustworthy AI to be a shared responsibility. Developers should work with their internal model, safety, and product teams to ensure that the model is appropriate for the target domain and application, and to mitigate misuse or failure cases that may not have been anticipated during development.

Please report security issues or NVIDIA AI concerns here:
https://www.nvidia.com/en-us/support/submit-security-vulnerability/
