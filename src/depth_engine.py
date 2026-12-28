"""
SpatialVision Depth Engine: Metric 3D Coordinate De-Projection.
Translates 2D bounding boxes and depth modalities (RGB-D depth frames or
geometric pinhole priors) into metric 3D Cartesian coordinates (X, Y, Z in meters).
"""

from dataclasses import dataclass
from typing import Tuple, Optional, List
import numpy as np

from src.config import CameraIntrinsics, DEFAULT_INTRINSICS, OBJECT_METRIC_HEIGHTS, DEFAULT_METRIC_HEIGHT
from src.detector import Detection2D
from src.neural_depth import NeuralDepthEstimator


@dataclass
class SpatialObject3D:
    """Represents a localized tabletop object with metric 3D pose in the camera optical frame."""
    label: str
    class_id: int
    confidence: float
    bbox_2d: Tuple[int, int, int, int]     # (x1, y1, x2, y2) in pixels
    center_2d: Tuple[float, float]         # (u, v) centroid in pixels
    x: float                               # Metric X (meters, rightward)
    y: float                               # Metric Y (meters, downward)
    z: float                               # Metric Z (meters, forward depth)
    depth_source: str                      # "RGB-D Sensor" or "Pinhole Geometric Prior"

    @property
    def xyz(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @property
    def distance(self) -> float:
        """Euclidean distance from camera optical origin (meters)."""
        return float(np.linalg.norm(self.xyz))

    def __repr__(self) -> str:
        return (
            f"SpatialObject3D(label='{self.label}', conf={self.confidence:.2f}, "
            f"XYZ=[{self.x:+.3f}m, {self.y:+.3f}m, {self.z:+.3f}m], "
            f"dist={self.distance:.3f}m, source='{self.depth_source}')"
        )


class DepthEngine:
    """
    Orchestrates metric depth extraction and 3D pinhole back-projection.
    """

    def __init__(
        self,
        intrinsics: Optional[CameraIntrinsics] = None,
        neural_estimator: Optional[NeuralDepthEstimator] = None,
    ):
        self.intrinsics = intrinsics or DEFAULT_INTRINSICS
        self.neural_estimator = neural_estimator
        self.last_depth_map: Optional[np.ndarray] = None

    def deproject_pixel_to_3d(
        self,
        u: float,
        v: float,
        depth_z: float,
        frame_shape: Optional[Tuple[int, int]] = None,
    ) -> Tuple[float, float, float]:
        """
        Inverse pinhole projection from image coordinates (u, v) and depth Z to (X, Y, Z) in meters.
        Automatically scales camera intrinsics when frame_shape=(height, width) differs from calibration.
        X = ((u - cx) * Z) / fx
        Y = ((v - cy) * Z) / fy
        Z = Z
        """
        if depth_z <= 0.0:
            return (0.0, 0.0, 0.0)

        intrin = (
            self.intrinsics.scaled_to(frame_shape[1], frame_shape[0])
            if frame_shape is not None
            else self.intrinsics
        )

        x_m = ((u - intrin.cx) * depth_z) / intrin.fx
        y_m = ((v - intrin.cy) * depth_z) / intrin.fy
        return (float(x_m), float(y_m), float(depth_z))

    def estimate_monocular_depth(
        self,
        label: str,
        bbox_height_px: float,
        frame_shape: Optional[Tuple[int, int]] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> float:
        """
        Pinhole metric size prior depth estimation for standard webcams:
        Z = (fy * H_real) / h_pixels
        Accounts for frame resolution scaling and partial upper-body framing for seated humans.
        """
        if bbox_height_px <= 0:
            return 1.0

        intrin = (
            self.intrinsics.scaled_to(frame_shape[1], frame_shape[0])
            if frame_shape is not None
            else self.intrinsics
        )

        label_lower = label.lower()
        real_height_m = OBJECT_METRIC_HEIGHTS.get(label_lower, DEFAULT_METRIC_HEIGHT)

        # Seated / upper-body human heuristic: if person box touches bottom edge or is wide,
        # use torso+head prior (~0.55m) instead of full standing height (1.70m).
        if label_lower == "person" and bbox is not None:
            x1, y1, x2, y2 = bbox
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            aspect_ratio = bh / float(bw)
            touches_bottom = frame_shape is not None and y2 >= int(frame_shape[0] * 0.92)
            if touches_bottom or aspect_ratio < 1.8:
                real_height_m = 0.55

        estimated_z = (intrin.fy * real_height_m) / bbox_height_px
        return float(np.clip(estimated_z, 0.15, 6.0))

    def extract_depth_from_map(
        self,
        bbox: Tuple[int, int, int, int],
        depth_map: np.ndarray,
    ) -> Optional[float]:
        """
        Extract robust metric depth from an aligned RGB-D depth frame.
        Computes the median of the central 40% kernel to reject edge bleeding.
        """
        if depth_map is None or depth_map.size == 0:
            return None

        x1, y1, x2, y2 = bbox
        h, w = depth_map.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return None

        # Sample inner 40% core region
        box_w, box_h = x2 - x1, y2 - y1
        cx1 = int(x1 + 0.3 * box_w)
        cx2 = int(x2 - 0.3 * box_w)
        cy1 = int(y1 + 0.3 * box_h)
        cy2 = int(y2 - 0.3 * box_h)

        patch = depth_map[cy1:cy2, cx1:cx2]
        valid_depths = patch[patch > 0]
        if valid_depths.size == 0:
            return None

        median_val = float(np.median(valid_depths))
        # Convert mm to meters if depth is stored as integer millimeters
        if median_val > 50.0:
            median_val *= self.intrinsics.depth_scale

        return median_val

    def localize_detections(
        self,
        detections_2d: List[Detection2D],
        depth_map: Optional[np.ndarray] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        frame_bgr: Optional[np.ndarray] = None,
        use_neural_depth: bool = False,
        force_neural_infer: bool = False,
    ) -> List[SpatialObject3D]:
        """
        Convert a list of 2D optical detections into metric 3D spatial objects.
        Depth priority:
          1. Hardware RGB-D depth_map ("RGB-D Sensor")
          2. Depth Anything V2 Metric neural estimator ("Depth Anything V2")
          3. Pinhole geometric object-height prior ("Pinhole Geometric Prior")
        """
        spatial_objects: List[SpatialObject3D] = []

        if frame_shape is None:
            if depth_map is not None and depth_map.size > 0:
                frame_shape = (depth_map.shape[0], depth_map.shape[1])
            elif frame_bgr is not None and frame_bgr.size > 0:
                frame_shape = (frame_bgr.shape[0], frame_bgr.shape[1])

        active_depth_map = depth_map
        active_depth_label = "RGB-D Sensor"

        # Optional neural monocular metric depth when no hardware RGB-D map is supplied
        if (
            active_depth_map is None
            and use_neural_depth
            and self.neural_estimator is not None
            and frame_bgr is not None
        ):
            neural_map = self.neural_estimator.estimate_depth(frame_bgr, force=force_neural_infer)
            if neural_map is not None:
                active_depth_map = neural_map
                active_depth_label = "Depth Anything V2"

        self.last_depth_map = active_depth_map

        for d2 in detections_2d:
            depth_z = None
            depth_source = "Pinhole Geometric Prior"

            # 1. Extract from RGB-D or Neural Metric Depth map if available
            if active_depth_map is not None:
                depth_z = self.extract_depth_from_map(d2.bbox, active_depth_map)
                if depth_z is not None and depth_z > 0.05:
                    depth_source = active_depth_label

            # 2. Fallback to geometric perspective prior
            if depth_z is None:
                depth_z = self.estimate_monocular_depth(
                    d2.label,
                    float(d2.height),
                    frame_shape=frame_shape,
                    bbox=d2.bbox,
                )

            # 3. 3D Pinhole De-projection
            x_m, y_m, z_m = self.deproject_pixel_to_3d(
                d2.centroid[0],
                d2.centroid[1],
                depth_z,
                frame_shape=frame_shape,
            )

            spatial_objects.append(
                SpatialObject3D(
                    label=d2.label,
                    class_id=d2.class_id,
                    confidence=d2.confidence,
                    bbox_2d=d2.bbox,
                    center_2d=d2.centroid,
                    x=round(x_m, 3),
                    y=round(y_m, 3),
                    z=round(z_m, 3),
                    depth_source=depth_source,
                )
            )

        return spatial_objects
