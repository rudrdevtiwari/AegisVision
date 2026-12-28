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

    def scaled_to(self, frame_width: int, frame_height: int) -> "CameraIntrinsics":
        """Return intrinsics scaled proportionally to the actual input frame resolution."""
        if frame_width <= 0 or frame_height <= 0 or (frame_width == self.width and frame_height == self.height):
            return self
        sx = frame_width / float(self.width)
        sy = frame_height / float(self.height)
        return CameraIntrinsics(
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=self.cx * sx,
            cy=self.cy * sy,
            width=frame_width,
            height=frame_height,
            depth_scale=self.depth_scale,
            optical_frame_id=self.optical_frame_id,
        )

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

# Known real-world physical metric heights (in meters) for tabletop manipulation & safety tracking
OBJECT_METRIC_HEIGHTS: Dict[str, float] = {
    # 1. Human-Robot Interaction & Safety Zone Tracking
    "person": 1.70,

    # 2. Robotic Tabletop Pick-and-Place Manipulation
    "bottle": 0.22,
    "water bottle": 0.22,
    "steel bottle": 0.22,
    "shaker": 0.22,
    "protein shaker": 0.22,
    "cup": 0.10,
    "wine glass": 0.18,
    "bowl": 0.08,
    "box": 0.15,
    "can": 0.12,
    "clamp": 0.14,
    "gear": 0.06,
    "tool": 0.18,

    # 3. Cutlery, Kitchen & Food Handling (Service Robotics)
    "fork": 0.18,
    "knife": 0.20,
    "spoon": 0.16,
    "apple": 0.08,
    "banana": 0.18,
    "orange": 0.08,
    "sandwich": 0.06,

    # 4. Office, Workspace Electronics & Tool Manipulation
    "cell phone": 0.15,
    "charger": 0.08,
    "screwdriver": 0.18,
    "laptop": 0.22,
    "mouse": 0.04,
    "keyboard": 0.14,
    "remote": 0.16,
    "book": 0.24,
    "scissors": 0.15,
    "clock": 0.14,
    "vase": 0.24,
    "toothbrush": 0.16,

    # 5. Environment & Obstacle Avoidance
    "chair": 0.85,
    "dining table": 0.75,
    "backpack": 0.45,
    "suitcase": 0.55,
}
DEFAULT_METRIC_HEIGHT = 0.12  # Fallback metric height for any unlisted object

# Target manipulation classes for robotic pick-and-place
DEFAULT_TARGET_CLASSES = list(OBJECT_METRIC_HEIGHTS.keys())

# Safety & Manipulation Policy
NON_PICKABLE_CLASSES = {"person", "chair", "dining table", "couch", "bed"}
HUMAN_SAFETY_DISTANCE_M = 0.80  # Trigger safety slowdown/stop if a human is closer than 0.80m

# Inference Model Paths
PRIMARY_PYTORCH_WEIGHTS = BASE_DIR / "yolov8n.pt"
DEFAULT_PYTORCH_WEIGHTS = BASE_DIR / "yolov8n.pt"
YOLOV8S_WEIGHTS = BASE_DIR / "yolov8s.pt"
YOLOWORLD_WEIGHTS = BASE_DIR / "yolov8s-worldv2.pt"
FINETUNED_PYTORCH_WEIGHTS = WEIGHTS_DIR / "best.pt"
FALLBACK_PYTORCH_WEIGHTS = BASE_DIR / "yolov8n.pt"
DEFAULT_ONNX_WEIGHTS = WEIGHTS_DIR / "best.onnx"

# Default Open-Vocabulary Prompts for YOLO-World v2
DEFAULT_WORLD_PROMPTS = [
    "person",
    "protein shaker",
    "bottle",
    "cup",
    "cell phone",
    "mouse",
    "keyboard",
    "book",
    "charger",
    "scissors",
    "box",
]

# 3D Kalman Filter Tuning Hyperparameters
KALMAN_PROCESS_NOISE = 1e-3     # Q: Accelerations & internal state uncertainty
KALMAN_MEASUREMENT_NOISE = 1e-2 # R: Sensor observation noise covariance
KALMAN_MAX_AGE_SECONDS = 1.0    # Drop tracks if unobserved for > 1.0 second
