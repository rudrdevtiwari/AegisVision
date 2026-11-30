"""
AegisVision Spatial Engine: 3D Object Perception & Metric Localization.
Replaces 2D biometric routines with YOLOv8 object detection and pinhole
camera de-projection to compute 6D/3D pick-and-place poses for robotic manipulation.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import numpy as np
import cv2

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    YOLO = None
    ULTRALYTICS_AVAILABLE = False


@dataclass
class CameraIntrinsics:
    """
    Pinhole Camera Intrinsics Model.
    Default parameters calibrated for standard 640x480 RGB-D sensors (e.g. Intel RealSense D435).
    """
    fx: float = 615.0  # Focal length in x-pixels
    fy: float = 615.0  # Focal length in y-pixels
    cx: float = 320.0  # Principal point x-offset
    cy: float = 240.0  # Principal point y-offset

    def to_matrix(self) -> np.ndarray:
        return np.array([
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float32)


@dataclass
class SpatialDetection:
    """Encapsulates 2D detection along with metric 3D camera-frame coordinates."""
    label: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]         # (x1, y1, x2, y2) in pixels
    center_2d: Tuple[float, float]          # (u, v) centroid in pixels
    x: float                                # Metric X in meters (+X is rightward)
    y: float                                # Metric Y in meters (+Y is downward)
    z: float                                # Metric Z in meters (+Z is optical depth)
    depth_source: str                       # "RGB-D Sensor" or "Pinhole Geometric Prior"

    @property
    def xyz(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def __repr__(self) -> str:
        return (
            f"SpatialDetection(label='{self.label}', conf={self.confidence:.2f}, "
            f"XYZ=[{self.x:+.3f}m, {self.y:+.3f}m, {self.z:+.3f}m], source={self.depth_source})"
        )


# Known real-world physical heights (in meters) for typical robotic manipulation items (COCO classes)
OBJECT_METRIC_HEIGHTS: Dict[str, float] = {
    "bottle": 0.22,
    "cup": 0.10,
    "wine glass": 0.15,
    "bowl": 0.08,
    "banana": 0.18,
    "apple": 0.08,
    "orange": 0.08,
    "sandwich": 0.05,
    "laptop": 0.22,
    "mouse": 0.04,
    "keyboard": 0.14,
    "cell phone": 0.15,
    "book": 0.24,
    "scissors": 0.15,
    "vase": 0.25,
    "teddy bear": 0.25,
    "remote": 0.16,
    "fork": 0.18,
    "knife": 0.20,
    "spoon": 0.16,
}
DEFAULT_METRIC_HEIGHT = 0.15  # Fallback metric height for unspecified objects


class SpatialEngine:
    """
    Core 3D Robot Perception Engine.
    Executes YOLOv8 multi-class object localization, metric depth estimation,
    and inverse pinhole camera de-projection.
    """

    # Common objects targeted for robotic arm manipulation & grasp synthesis
    DEFAULT_ROBOTIC_TARGETS = [
        "cup", "bottle", "bowl", "apple", "orange", "banana",
        "mouse", "keyboard", "cell phone", "book", "scissors", "remote"
    ]

    def __init__(
        self,
        model_weight: str = "yolov8n.pt",
        intrinsics: Optional[CameraIntrinsics] = None,
        target_classes: Optional[List[str]] = None,
    ):
        self.intrinsics = intrinsics or CameraIntrinsics()
        self.target_classes = target_classes or self.DEFAULT_ROBOTIC_TARGETS
        self.model_weight = model_weight
        self.model = None

        if ULTRALYTICS_AVAILABLE:
            try:
                self.model = YOLO(model_weight)
            except Exception as err:
                print(f"[AEGIS SPATIAL] Warning: Unable to load YOLO model: {err}")
                self.model = None
        else:
            print("[AEGIS SPATIAL] Warning: 'ultralytics' library not installed. Run 'pip install ultralytics'.")

    def deproject_pixel_to_point(
        self,
        u: float,
        v: float,
        depth_z: float,
    ) -> Tuple[float, float, float]:
        """
        De-project 2D image coordinates (u, v) and depth Z (meters) into
        3D camera coordinate frame (X, Y, Z in meters).

        X = ((u - cx) * Z) / fx
        Y = ((v - cy) * Z) / fy
        Z = Z
        """
        if depth_z <= 0.0:
            return (0.0, 0.0, 0.0)

        x = ((u - self.intrinsics.cx) * depth_z) / self.intrinsics.fx
        y = ((v - self.intrinsics.cy) * depth_z) / self.intrinsics.fy
        return (float(x), float(y), float(depth_z))

    def estimate_monocular_depth(
        self,
        label: str,
        bbox_height_px: float,
    ) -> float:
        """
        Estimate metric depth Z using pinhole geometric perspective and metric size priors:
        Z = (fy * Real_Height_Meters) / Bounding_Box_Height_Pixels
        """
        if bbox_height_px <= 0:
            return 1.0

        real_height_m = OBJECT_METRIC_HEIGHTS.get(label.lower(), DEFAULT_METRIC_HEIGHT)
        estimated_z = (self.intrinsics.fy * real_height_m) / bbox_height_px
        # Bound depth estimate between 0.15m (15 cm minimum distance) and 5.0m
        return float(np.clip(estimated_z, 0.15, 5.0))

    def extract_depth_from_map(
        self,
        bbox: Tuple[int, int, int, int],
        depth_map: np.ndarray,
    ) -> Optional[float]:
        """
        Extract robust metric depth from an aligned RGB-D depth frame.
        Computes the median of the central 40% kernel of the bounding box
        to reject foreground edges and background clutter.
        """
        x1, y1, x2, y2 = bbox
        h, w = depth_map.shape[:2]

        # Clamp bounding box inside depth frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        # Sample inner 40% core region
        box_w = x2 - x1
        box_h = y2 - y1
        crop_x1 = int(x1 + 0.3 * box_w)
        crop_x2 = int(x2 - 0.3 * box_w)
        crop_y1 = int(y1 + 0.3 * box_h)
        crop_y2 = int(y2 - 0.3 * box_h)

        depth_patch = depth_map[crop_y1:crop_y2, crop_x1:crop_x2]
        valid_depths = depth_patch[depth_patch > 0]

        if valid_depths.size == 0:
            return None

        median_depth = float(np.median(valid_depths))
        # If depth map is in millimeters (common for RealSense uint16), convert to meters
        if median_depth > 50.0:
            median_depth /= 1000.0

        return median_depth

    def detect_and_localize(
        self,
        frame: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        conf_threshold: float = 0.40,
        filter_manipulable_only: bool = True,
    ) -> List[SpatialDetection]:
        """
        Main perception pipeline:
        1. Executes YOLOv8 object inference.
        2. Filters target robotic manipulation classes.
        3. Computes metric depth (from depth map or pinhole metric prior).
        4. De-projects bounding box centroids to 3D Cartesian coordinates (X, Y, Z).
        """
        if frame is None or frame.size == 0:
            return []

        if self.model is None:
            # Fallback when ultralytics is not yet installed: return empty list
            return []

        # Execute YOLOv8 forward pass
        results = self.model.predict(
            source=frame,
            conf=conf_threshold,
            verbose=False,
            save=False,
        )

        detections: List[SpatialDetection] = []
        if not results:
            return detections

        r = results[0]
        boxes = r.boxes

        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            class_name = self.model.names.get(cls_id, str(cls_id))
            confidence = float(box.conf[0].item())

            # Filter targets if requested
            if filter_manipulable_only and class_name.lower() not in self.target_classes:
                continue

            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            bbox_h = float(y2 - y1)

            # Compute 2D centroid (u, v)
            u_center = float((x1 + x2) / 2.0)
            v_center = float((y1 + y2) / 2.0)

            # Determine depth Z
            depth_z = None
            depth_source = "Pinhole Geometric Prior"

            if depth_map is not None:
                depth_z = self.extract_depth_from_map((x1, y1, x2, y2), depth_map)
                if depth_z is not None and depth_z > 0.05:
                    depth_source = "RGB-D Sensor"

            if depth_z is None:
                depth_z = self.estimate_monocular_depth(class_name, bbox_h)

            # De-project to 3D coordinates (X, Y, Z) in meters
            x_m, y_m, z_m = self.deproject_pixel_to_point(u_center, v_center, depth_z)

            detections.append(
                SpatialDetection(
                    label=class_name,
                    class_id=cls_id,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    center_2d=(u_center, v_center),
                    x=round(x_m, 3),
                    y=round(y_m, 3),
                    z=round(z_m, 3),
                    depth_source=depth_source,
                )
            )

        return detections
