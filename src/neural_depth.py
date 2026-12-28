"""
SpatialVision Neural Depth Estimator: Monocular Metric Depth via Depth Anything V2.
Provides dense per-pixel metric depth estimation (in meters) from a standard RGB webcam
using Hugging Face Transformers (depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf),
with lazy loading, inference throttling for CPU real-time performance, and INFERNO colormap rendering.
"""

import importlib.util
import time
from typing import Optional
import cv2
import numpy as np
from PIL import Image

NEURAL_DEPTH_AVAILABLE = bool(
    importlib.util.find_spec("torch") and importlib.util.find_spec("transformers")
)


DEFAULT_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"


def colorize_depth_map(
    depth_map_m: np.ndarray,
    min_depth_m: float = 0.2,
    max_depth_m: float = 3.5,
) -> np.ndarray:
    """
    Convert a metric depth map (in meters) into an inverted INFERNO BGR heatmap.
    Closer objects render bright yellow/orange; distant background renders dark purple/black.
    """
    if depth_map_m is None or depth_map_m.size == 0:
        return np.zeros((480, 640, 3), dtype=np.uint8)

    clipped = np.clip(depth_map_m.astype(np.float32), min_depth_m, max_depth_m)
    # Invert so closer = higher intensity (warmer color)
    norm = 1.0 - ((clipped - min_depth_m) / max(1e-5, (max_depth_m - min_depth_m)))
    depth_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)


class NeuralDepthEstimator:
    """
    Lazy-loaded Depth Anything V2 Metric Indoor estimator for standard monocular cameras.
    Supports throttled inference (min_interval_s) so CPU webcam streams remain responsive.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_DEPTH_MODEL_ID,
        device: Optional[str] = None,
        min_interval_s: float = 0.0,
    ):
        self.model_id = model_id
        self.min_interval_s = min_interval_s
        self.device = device  # Resolved lazily in load()

        self.processor = None
        self.model = None
        self._torch = None
        self.is_loaded = False
        self.load_error: Optional[str] = None

        self._last_infer_ts: float = 0.0
        self._cached_depth_map: Optional[np.ndarray] = None

    def load(self) -> bool:
        """Load the Hugging Face Depth Anything V2 Metric model on demand."""
        if self.is_loaded:
            return True
        if not NEURAL_DEPTH_AVAILABLE:
            self.load_error = "transformers/torch not installed"
            return False

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            self._torch = torch
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"

            print(f"[NEURAL_DEPTH] Loading {self.model_id} on {self.device}...")
            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
            self.model.to(self.device)
            self.model.eval()
            self.is_loaded = True
            self.load_error = None
            print(f"[NEURAL_DEPTH] Ready ({self.model_id} on {self.device}).")
            return True
        except Exception as err:
            self.load_error = str(err)
            print(f"[NEURAL_DEPTH] Warning: failed to load {self.model_id}: {err}")
            return False

    def estimate_depth(
        self,
        frame_bgr: np.ndarray,
        force: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Predict a per-pixel metric depth map (float32, meters) matching frame_bgr (H, W).
        Returns cached map if called within min_interval_s (unless force=True).
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        now = time.time()
        if (
            not force
            and self.min_interval_s > 0.0
            and self._cached_depth_map is not None
            and (now - self._last_infer_ts) < self.min_interval_s
            and self._cached_depth_map.shape[:2] == frame_bgr.shape[:2]
        ):
            return self._cached_depth_map

        if not self.is_loaded and not self.load():
            return None

        try:
            orig_h, orig_w = frame_bgr.shape[:2]
            rgb_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            inputs = self.processor(images=rgb_pil, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with self._torch.no_grad():
                outputs = self.model(**inputs)
                predicted_depth = outputs.predicted_depth  # shape: (1, H', W')

            depth_resized = self._torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=(orig_h, orig_w),
                mode="bicubic",
                align_corners=False,
            ).squeeze().cpu().numpy().astype(np.float32)

            # Clamp to physically plausible indoor robotics range (0.15m - 10.0m)
            depth_map_m = np.clip(depth_resized, 0.15, 10.0)
            self._cached_depth_map = depth_map_m
            self._last_infer_ts = now
            return depth_map_m

        except Exception as err:
            print(f"[NEURAL_DEPTH] Inference error: {err}")
            return self._cached_depth_map

    def reset_cache(self):
        """Clear cached depth map."""
        self._cached_depth_map = None
        self._last_infer_ts = 0.0
