"""
SpatialVision: Centralized Configuration & Robotics Perception Specifications.
Encapsulates camera intrinsic models, physical object priors, tracking matrices,
and filesystem directories.
"""

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

# Filesystem Topology
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
WEIGHTS_DIR = BASE_DIR / "weights"
SAMPLE_STREAMS_DIR = DATA_DIR / "sample_streams"
CALIBRATION_FILE = DATA_DIR / "calibration.json"

for d in [DATA_DIR, WEIGHTS_DIR, SAMPLE_STREAMS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class CameraIntrinsics:
    """
    Pinhole Camera Intrinsics Model.
    Calibrated for standard robotic RGB-D sensors (e.g. Intel RealSense D435 / D455).
    """
    fx: float = 615.24  # Focal length in x-pixels
    fy: float = 615.31  # Focal length in y-pixels
    cx: float = 320.12  # Principal point x-offset
    cy: float = 240.45  # Principal point y-offset
    width: int = 640
    height: int = 480
    depth_scale: float = 0.001  # Converts raw uint16 mm to meters
    optical_frame_id: str = "camera_color_optical_frame"

    @classmethod
    def load_from_json(cls, file_path: Path = CALIBRATION_FILE) -> "CameraIntrinsics":
        """Deserialize intrinsic calibration matrix from JSON file."""
        if file_path.exists():
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                intrin = cfg.get("intrinsics", {})
                res = cfg.get("resolution", {})
                return cls(
                    fx=float(intrin.get("fx", 615.24)),
                    fy=float(intrin.get("fy", 615.31)),
                    cx=float(intrin.get("cx", 320.12)),
                    cy=float(intrin.get("cy", 240.45)),
                    width=int(res.get("width", 640)),
                    height=int(res.get("height", 480)),
                    depth_scale=float(cfg.get("depth_scale_meters", 0.001)),
                    optical_frame_id=str(cfg.get("optical_frame", "camera_color_optical_frame")),
                )
            except Exception as e:
                print(f"[CONFIG] Warning loading calibration.json: {e}. Using defaults.")
        return cls()


# Default Camera Intrinsics Singleton
DEFAULT_INTRINSICS = CameraIntrinsics.load_from_json()

# Known real-world physical metric heights (in meters) for tabletop manipulation objects
OBJECT_METRIC_HEIGHTS: Dict[str, float] = {
    "person": 1.70,
    "bottle": 0.22,
    "cup": 0.10,
    "bowl": 0.08,
    "box": 0.15,
    "tool": 0.18,
    "apple": 0.08,
    "mouse": 0.04,
    "can": 0.12,
    "clamp": 0.14,
    "gear": 0.06,
    "cell phone": 0.15,
    "keyboard": 0.14,
    "book": 0.24,
    "scissors": 0.15,
    "chair": 0.90,
    "backpack": 0.50,
}
DEFAULT_METRIC_HEIGHT = 0.12  # Fallback metric height

# Target manipulation classes for robotic pick-and-place
DEFAULT_TARGET_CLASSES = list(OBJECT_METRIC_HEIGHTS.keys())

# Inference Model Paths
PRIMARY_PYTORCH_WEIGHTS = BASE_DIR / "yolov8n.pt"
DEFAULT_PYTORCH_WEIGHTS = BASE_DIR / "yolov8n.pt"
FINETUNED_PYTORCH_WEIGHTS = WEIGHTS_DIR / "best.pt"
FALLBACK_PYTORCH_WEIGHTS = BASE_DIR / "yolov8n.pt"
DEFAULT_ONNX_WEIGHTS = WEIGHTS_DIR / "best.onnx"

# 3D Kalman Filter Tuning Hyperparameters
KALMAN_PROCESS_NOISE = 1e-3     # Q: Accelerations & internal state uncertainty
KALMAN_MEASUREMENT_NOISE = 1e-2 # R: Sensor observation noise covariance
KALMAN_MAX_AGE_SECONDS = 1.0    # Drop tracks if unobserved for > 1.0 second
