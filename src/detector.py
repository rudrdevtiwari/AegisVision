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
    DEFAULT_WORLD_PROMPTS,
)

try:
    from ultralytics import YOLO, YOLOWorld
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    YOLO = None
    YOLOWorld = None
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
        use_onnx: bool = False,
    ):
        self.device = device
        self.target_classes = target_classes or DEFAULT_TARGET_CLASSES
        self.model = None
        self.backend = "none"
        self.is_world_model = False
        self.custom_prompts: List[str] = list(DEFAULT_WORLD_PROMPTS)
        self.active_weights_path: Optional[Path] = None

        # Resolve weights hierarchy: explicit path -> optional ONNX -> default PyTorch -> fallback
        candidates = [weights_path]
        if use_onnx:
            candidates.append(DEFAULT_ONNX_WEIGHTS)
        candidates.extend([DEFAULT_PYTORCH_WEIGHTS, FALLBACK_PYTORCH_WEIGHTS, Path("yolov8n.pt")])

        resolved_weights = None
        for candidate in candidates:
            if candidate and Path(candidate).exists():
                resolved_weights = Path(candidate)
                break

        if ULTRALYTICS_AVAILABLE:
            model_target = resolved_weights if resolved_weights else Path("yolov8n.pt")
            self.load_weights(model_target)
        else:
            print("[DETECTOR] Warning: 'ultralytics' not installed. Install via requirements.txt.")

    def load_weights(self, weights_path: Path) -> bool:
        """Dynamically hot-swap detector model weights (.pt, .onnx, or YOLO-World)."""
        if not ULTRALYTICS_AVAILABLE:
            return False
        try:
            weights_path = Path(weights_path)
            name_lower = weights_path.name.lower()
            is_onnx = weights_path.suffix.lower() == ".onnx"
            is_world = "world" in name_lower and YOLOWorld is not None

            # Use bare filename if not yet downloaded locally so Ultralytics auto-fetches it
            model_arg = str(weights_path) if weights_path.exists() else weights_path.name

            if is_world:
                self.model = YOLOWorld(model_arg)
                self.backend = "yolo_world"
                self.is_world_model = True
                self.set_custom_classes(self.custom_prompts)
            elif is_onnx:
                self.model = YOLO(model_arg, task="detect")
                self.backend = "onnx_runtime"
                self.is_world_model = False
            else:
                self.model = YOLO(model_arg)
                self.backend = "ultralytics_pytorch"
                self.is_world_model = False

            self.active_weights_path = weights_path
            print(f"[DETECTOR] Initialized YOLOv8 perception engine ({model_arg}) [{self.backend}]")
            return True
        except Exception as err:
            print(f"[DETECTOR] Error loading weights {weights_path}: {err}")
            return False

    def set_custom_classes(self, classes: List[str]) -> bool:
        """Update open-vocabulary text prompts when using YOLO-World."""
        cleaned = [c.strip().lower() for c in classes if c and c.strip()]
        if not cleaned:
            return False
        self.custom_prompts = cleaned
        if self.is_world_model and self.model is not None and hasattr(self.model, "set_classes"):
            try:
                self.model.set_classes(cleaned)
                self.target_classes = cleaned
                print(f"[DETECTOR] YOLO-World custom classes updated ({len(cleaned)}): {cleaned}")
                return True
            except Exception as err:
                print(f"[DETECTOR] Error setting YOLO-World classes: {err}")
                return False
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
