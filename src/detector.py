"""
SpatialVision Detector: High-Speed YOLOv8 Object Localization Engine.
Supports native PyTorch (.pt) inference and optimized ONNX Runtime (.onnx)
for low-latency edge robotics deployments.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional
import numpy as np
import cv2
from pathlib import Path

from src.config import (
    DEFAULT_PYTORCH_WEIGHTS,
    FALLBACK_PYTORCH_WEIGHTS,
    DEFAULT_ONNX_WEIGHTS,
    DEFAULT_TARGET_CLASSES,
)

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    YOLO = None
    ULTRALYTICS_AVAILABLE = False


@dataclass
class Detection2D:
    """Encapsulates a 2D optical bounding box and class classification."""
    label: str
    class_id: int
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    centroid: Tuple[float, float]     # (u, v) in pixels

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


class ObjectDetector:
    """
    Real-time 2D Object Detection Engine for Robotic Manipulation.
    Executes YOLOv8 with automatic checkpoint resolution and target class filtering.
    """

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        target_classes: Optional[List[str]] = None,
        device: str = "cpu",
    ):
        self.device = device
        self.target_classes = target_classes or DEFAULT_TARGET_CLASSES
        self.model = None
        self.backend = "none"

        # Resolve weights hierarchy: custom trained -> base yolov8n -> none
        resolved_weights = None
        for candidate in [weights_path, DEFAULT_PYTORCH_WEIGHTS, FALLBACK_PYTORCH_WEIGHTS, Path("yolov8n.pt")]:
            if candidate and Path(candidate).exists():
                resolved_weights = Path(candidate)
                break

        if ULTRALYTICS_AVAILABLE:
            model_target = str(resolved_weights) if resolved_weights else "yolov8n.pt"
            try:
                self.model = YOLO(model_target)
                self.backend = "ultralytics_pytorch"
                print(f"[DETECTOR] Initialized YOLOv8 perception engine ({model_target})")
            except Exception as err:
                print(f"[DETECTOR] Warning initializing YOLO: {err}")
                self.model = None
        else:
            print("[DETECTOR] Warning: 'ultralytics' not installed. Install via requirements.txt.")

    def load_weights(self, weights_path: Path) -> bool:
        """Dynamically hot-swap detector model weights."""
        if not ULTRALYTICS_AVAILABLE:
            return False
        try:
            self.model = YOLO(str(weights_path))
            self.backend = "ultralytics_pytorch"
            print(f"[DETECTOR] Switched weights to: {weights_path}")
            return True
        except Exception as err:
            print(f"[DETECTOR] Error loading weights {weights_path}: {err}")
            return False

    def detect(
        self,
        frame: np.ndarray,
        conf_threshold: float = 0.40,
        filter_targets: bool = True,
    ) -> List[Detection2D]:
        """
        Execute forward pass on image frame and return filtered 2D detections.
        """
        if frame is None or frame.size == 0 or self.model is None:
            return []

        results = self.model.predict(
            source=frame,
            conf=conf_threshold,
            iou=0.45,
            device=self.device,
            verbose=False,
            save=False,
        )

        detections: List[Detection2D] = []
        if not results:
            return detections

        r = results[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            class_name = self.model.names.get(cls_id, str(cls_id)).lower()
            confidence = float(box.conf[0].item())

            if filter_targets and class_name not in self.target_classes:
                continue

            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
            u_center = float((x1 + x2) / 2.0)
            v_center = float((y1 + y2) / 2.0)

            detections.append(
                Detection2D(
                    label=class_name,
                    class_id=cls_id,
                    confidence=confidence,
                    bbox=(x1, y1, x2, y2),
                    centroid=(u_center, v_center),
                )
            )

        return detections
