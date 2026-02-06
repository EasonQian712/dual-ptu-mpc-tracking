# Dual PTU Camera Tracking System with MPC

First system by PhD student Ziyuan Qian

## Overview

A dual pan-tilt unit (PTU) camera system for real-time human tracking with 3D reconstruction, featuring multiple Model Predictive Control (MPC) implementations.

## Features

- **Dual PTU Control**: Synchronized control of two camera PTUs
- **MPC Variants**: 
  - 1-step greedy search
  - 5-step grid search MPC
  - Continuous optimization (do-mpc)
- **3D Reconstruction**: YOLO segmentation + Depth estimation + pointcloud fusion
- **ArUco-based Calibration**: Camera extrinsics and servo model identification
- **Hierarchical Control**: Inner loop (PTU MPC 4Hz) + Outer loop (Slider P-control 1.67Hz)

## Hardware

- 2x Pan-Tilt Units (PTUs)
- 2x Cameras
- 2x Linear sliders with stepper motors
- Arduino ESP32 controller

## Project Structure

```
camera_recalibrate/     # Camera calibration tools
kinematics/             # Forward kinematics and zero-point calibration
mpc_control/Demo/       # Main control scripts
System_Final/           # Single-camera system
```

## Key Scripts

- `dual_ptu_mpc_recon_integrated.py` - 1-step pseudo-MPC baseline
- `dual_ptu_mpc_recon_integrated_5step.py` - 5-step grid search MPC
- `dual_ptu_mpc_recon_integrated_dompc.py` - Continuous optimization MPC
- `identify_servo_model_left.py` - Servo kinematic model identification
- `pivot_calib.py` - PTU pivot point calibration

## Requirements

```
Python 3.x
do-mpc>=4.0
CasADi
OpenCV>=4.5
Open3D>=0.16
ultralytics (YOLO11)
numpy
openvino
```

## Model Files

The following depth estimation model files are excluded from the repository due to size limitations:

- `depth_anything_v2_vitb_openvino_metric_fp16.bin` (185 MB)
- `depth_anything_v2_vits_openvino_metric_fp16.bin`
- `depth_anything_v2_vits_openvino_metric_fp16_224.bin`

**Download**: Contact the author or check [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) for model files.

Place them in: `System_Final/model/`

## Usage

See individual script headers for specific configuration and usage instructions.

### Quick Start

1. Calibrate cameras and PTU pivot points
2. Run `identify_servo_model_left.py` to identify servo kinematics
3. Choose an MPC variant and run the tracking system

## License

[Add your license here]
