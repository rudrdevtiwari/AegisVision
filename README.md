# SpatialVision 🤖📐

> **Real-Time 3D Spatial Perception & Tracking System for Robotic Manipulation**

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-red.svg)](https://pytorch.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Real--Time%20Perception-yellow.svg)](https://github.com/ultralytics/ultralytics)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Iron%20%7C%20Jazzy-orange.svg)](https://www.ros.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.18%2B-blueviolet.svg)](https://onnxruntime.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-ff4b4b.svg)](https://streamlit.io/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rudrdevtiwari/AegisVision/blob/main/training/train_colab.ipynb)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-16%2F16%20Passed-brightgreen.svg)](run_tests.py)

---

## 📖 Table of Contents
- [Executive Overview](#-executive-overview)
- [Key Engineering Highlights](#-key-engineering-highlights)
- [Mathematical Formulation](#-mathematical-formulation)
- [System Architecture](#-system-architecture)
- [Robotics ROS 2 Bridge](#-robotics-ros-2-bridge)
- [Directory Layout](#-directory-layout)
- [Dataset & Model Training](#-dataset--model-training)
- [Quick Start & Usage](#-quick-start--usage)
- [Unit Testing](#-unit-testing)

---

## 🚀 Executive Overview

**SpatialVision** is an industry-grade 3D robot perception engine engineered for autonomous robotic arms and pick-and-place manipulators. 

Standard computer vision models output 2D bounding boxes in screen pixel coordinates $(u, v)$, which are insufficient for physical robot end-effectors to grasp objects in real space. **SpatialVision** bridges this gap: it translates 2D tabletop detections into **metric 3D Cartesian coordinates $(X, Y, Z)$ in meters** relative to the camera optical frame. It smooths measurement noise via a **Constant-Velocity 3D Kalman Filter**, publishes target poses over **ROS 2 topics** (`geometry_msgs/PoseArray`), and offers an interactive **Streamlit 3D Studio** with live Plotly point-cloud rendering.

---

## ✨ Key Engineering Highlights

1. **YOLOv8 Tabletop Object Localization**: Detects common manipulation items (`bottle`, `cup`, `bowl`, `box`, `tool`, `gear`, `clamp`, `mouse`, `apple`) at **≥30 FPS** on standard CPU hardware.
2. **Inverse Pinhole De-Projection**: Translates $(u, v)$ pixel centroids and depth $Z$ directly to Cartesian space $(X, Y, Z)$ using camera intrinsics $\mathbf{K}$.
3. **Tri-Modal Depth Support**:
   - **RGB-D Sensor**: Median-kernel sampling across the central 40% bounding box region to eliminate edge noise and foreground bleeding.
   - **Depth Anything V2 Metric (Neural AI Depth)**: Dense per-pixel metric depth estimation from a standard webcam via Hugging Face Transformers, with live `INFERNO` heatmap rendering.
   - **Monocular Geometric Prior**: Resolution-scaled optical perspective geometry using metric physical priors ($H_{\text{real}}$) for fast CPU operation.
4. **3D Kalman Filter Trajectory Smoothing**: 6-DoF state-space filter ($x, y, z, \dot{x}, \dot{y}, \dot{z}$) with 1-to-1 gated track association that dampens sensor noise and prevents jitter in MoveIt 2 trajectory planning.
5. **Native ROS 2 Integration & Human Safety Zone**: Broadcasts pickable targets to `/detected_objects/poses` (`geometry_msgs/PoseArray`) and `/detected_objects/primary_pose` (`geometry_msgs/PoseStamped`), automatically excludes humans from pick targets, and triggers a safety pause when an operator enters `< 0.80m`. Automatically falls back to Standalone Mode if `rclpy` is absent.
6. **Plotly 3D Cartesian Visualizer**: Real-time interactive point-cloud rendering in Streamlit displaying the camera origin $(0, 0, 0)$, sightlines, and object spatial coordinates.

---

## 📐 Mathematical Formulation

### 1. Pinhole Camera Inverse De-Projection

Given a calibrated camera intrinsic matrix:
$$\mathbf{K} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$

For an object centroid $(u, v)$ in pixels and metric depth $Z$:
$$X = \frac{(u - c_x) \cdot Z}{f_x}, \quad Y = \frac{(v - c_y) \cdot Z}{f_y}, \quad Z = Z$$

- $+X$: Metric distance to the right of the optical axis (meters)
- $+Y$: Metric distance downwards along the optical vertical (meters)
- $+Z$: Forward optical depth from the camera center (meters)

### 2. 3D Kalman Filter State-Space Formulation

To decouple optical sensor noise from robotic motion planning, each track maintains a 6D continuous state:
$$\mathbf{x}_k = \begin{bmatrix} x & y & z & \dot{x} & \dot{y} & \dot{z} \end{bmatrix}^T$$

**State Transition:**
$$\mathbf{x}_{k|k-1} = \mathbf{F}_k \mathbf{x}_{k-1|k-1}, \quad \mathbf{F}_k = \begin{bmatrix} \mathbf{I}_{3\times3} & \Delta t \cdot \mathbf{I}_{3\times3} \\ \mathbf{0}_{3\times3} & \mathbf{I}_{3\times3} \end{bmatrix}$$

**Measurement Correction:**
$$\mathbf{y}_k = \mathbf{z}_k - \mathbf{H} \mathbf{x}_{k|k-1}, \quad \mathbf{K}_k = \mathbf{P}_{k|k-1} \mathbf{H}^T \left( \mathbf{H} \mathbf{P}_{k|k-1} \mathbf{H}^T + \mathbf{R} \right)^{-1}$$
$$\mathbf{x}_{k|k} = \mathbf{x}_{k|k-1} + \mathbf{K}_k \mathbf{y}_k$$

---

## 🏗️ System Architecture

```text
RGB-D / Monocular Video Frame
              │
              ▼
   [ YOLOv8 Object Detector ] ────► 2D Centroid (u, v) & Bounding Box
              │
              ▼
    [ Metric Depth Engine ]   ────► Aligned Depth Sampling or Pinhole Prior (Z)
              │
              ▼
 [ Inverse Pinhole Projection ] ──► Raw 3D Metric Coordinates (X, Y, Z)
              │
              ▼
 [ 3D Kalman Filter Tracker ] ───► Noise-Filtered Spatial Trajectory
              │
      ┌───────┴────────────────────────┐
      ▼                                ▼
[ ROS 2 Publisher Node ]     [ Streamlit 3D Studio ]
 /detected_objects/poses     Plotly Point-Cloud & HUD
```

---

## 🤖 Robotics ROS 2 Bridge

| Topic | Message Type | Frame ID | Description |
| :--- | :--- | :--- | :--- |
| `/detected_objects/poses` | `geometry_msgs/PoseArray` | `camera_color_optical_frame` | Metric Cartesian poses for all detected tabletop manipulation objects |
| `/detected_objects/primary_pose` | `geometry_msgs/PoseStamped` | `camera_color_optical_frame` | Highest-confidence target pose for immediate pick-and-place inverse kinematics |

---

## 📂 Directory Layout

```text
SpatialVision/
├── data/
│   ├── calibration.json         # Camera intrinsic matrix (fx, fy, cx, cy)
│   └── sample_streams/          # Offline video streams for camera-free testing
├── src/
│   ├── __init__.py
│   ├── config.py                # Hyperparameters, directories, camera models
│   ├── detector.py              # YOLOv8 PyTorch/ONNX inference engine
│   ├── depth_engine.py          # Metric depth processing & 3D coordinate de-projection
│   ├── neural_depth.py          # Depth Anything V2 Metric neural estimator & heatmap
│   ├── spatial_tracker.py       # 3D Kalman Filter for trajectory smoothing
│   ├── ros2_node.py             # ROS 2 PoseArray publisher & Human Safety node
│   └── utils.py                 # 3D wireframe bounding boxes, HUD, FPS meter
├── training/
│   ├── download_dataset.py      # Automated dataset retrieval & tabletop synthesis
│   ├── train.py                 # PyTorch mixed-precision training & ONNX export
│   └── train_colab.ipynb        # One-click Google Colab T4 GPU training & benchmark notebook
├── tests/
│   ├── test_projection.py       # Math unit tests (pixel-to-3D projection verification)
│   └── test_detector.py         # Inference, Kalman filtering, and ROS 2 cache tests
├── weights/                     # Serialized PyTorch (.pt) and ONNX (.onnx) models
├── app.py                       # Streamlit 3D Studio (Live HUD + 3D Plotly visualizer)
├── cli.py                       # Headless CLI demo with terminal telemetry
├── run_tests.py                 # Unified test runner (100% pass verification)
├── requirements.txt             # Pinned modern dependencies
└── README.md
```

---

## 🏋️ Dataset & Model Training

### 1. Generate / Retrieve Dataset
```bash
python training/download_dataset.py --train-samples 150 --val-samples 35
```

### 2. Fine-tune YOLOv8 & Export ONNX (Local CPU/GPU)
```bash
python training/train.py --epochs 10 --batch 8 --imgsz 640
```
This fine-tunes the model with spatial augmentations (HSV-H/S/V, mosaic, perspective jitter) and exports:
- `weights/best.pt` (PyTorch Checkpoint)
- `weights/best.onnx` (Optimized ONNX Runtime Engine, Opset 17)

### 3. Train on Free Google Colab T4 GPU (Recommended)
Click the badge below to train **YOLOv8s** for 50 epochs with `fp16` mixed precision, benchmark **PyTorch vs. ONNX Runtime** FPS, view PR/Confusion Matrix plots, and download `weights/best.pt` + `weights/best.onnx`:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rudrdevtiwari/AegisVision/blob/main/training/train_colab.ipynb)

### 4. Verified Training Metrics & CPU Runtime Benchmarks

| Metric | Value (`weights/metrics.json`) |
| :--- | ---: |
| **mAP@50** | **57.82%** |
| **mAP@50-95** | **50.53%** |
| **Precision** | **47.60%** |
| **Recall** | **51.68%** |

| Runtime Engine (YOLOv8s, 640×480, Intel Core i7 CPU) | Avg Latency | Throughput | Speedup |
| :--- | ---: | ---: | ---: |
| PyTorch (`weights/best.pt`) | 134.4 ms | 7.4 FPS | 1.00× |
| **ONNX Runtime (`weights/best.onnx`, Opset 17)** | **111.0 ms** | **9.0 FPS** | **1.21×** |

---

## 💻 Quick Start & Usage

### 1. Prerequisites & Installation
```bash
git clone https://github.com/rudrdevtiwari/AegisVision.git
cd AegisVision
pip install -r requirements.txt
```

### 2. Verify Perception Pipeline & Subsystems
```bash
python cli.py --verify
```

### 3. Run Camera-Free Synthetic Simulation Demo
```bash
python cli.py --demo --frames 10
```

### 4. Run Real-Time Camera Stream
```bash
python cli.py --camera
# Or with Depth Anything V2 Metric Neural Depth + PiP Heatmap:
python cli.py --camera --neural-depth
```

### 5. Launch Interactive Streamlit 3D Studio
```bash
streamlit run app.py
```
Open [`http://localhost:8501`](http://localhost:8501) to interact with live 3D wireframe video, Plotly point-cloud plots, and ROS 2 telemetry.

---

## 🧪 Unit Testing

Execute all mathematical and perception test benchmarks:
```bash
python run_tests.py
```
**Expected Outcome**: `16 / 16 tests passed (100% pass rate)`.
