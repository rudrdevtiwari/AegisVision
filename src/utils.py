"""
Visual Telemetry and Presentation Utilities for AegisVision.
Supplies high-visibility video overlays, corner-accented bounding boxes,
exponentially smoothed FPS metering, and synthetic test frame generation.
"""

import time
import cv2
import numpy as np
from typing import Tuple, Optional


class FPSCounter:
    """Computes real-time, exponentially smoothed Frames Per Second (FPS)."""

    def __init__(self, smoothing_factor: float = 0.9):
        self.last_timestamp = time.time()
        self.smoothed_fps = 30.0
        self.alpha = smoothing_factor

    def update(self) -> float:
        """Measure elapsed cycle time and update running average FPS."""
        now = time.time()
        elapsed = now - self.last_timestamp
        self.last_timestamp = now

        if elapsed > 0:
            instantaneous_rate = 1.0 / elapsed
            self.smoothed_fps = (self.alpha * self.smoothed_fps) + ((1.0 - self.alpha) * instantaneous_rate)
        return round(self.smoothed_fps, 1)


def draw_header_hud(
    frame: np.ndarray,
    title: str,
    fps: Optional[float] = None,
    mode_name: str = "LIVE",
) -> np.ndarray:
    """Render a modern dark telemetry header bar with system status and FPS overlay."""
    canvas_h, canvas_w, _ = frame.shape
    tint_layer = frame.copy()

    # Obsidian glassmorphic banner header
    cv2.rectangle(tint_layer, (0, 0), (canvas_w, 42), (10, 20, 18), -1)
    cv2.addWeighted(tint_layer, 0.88, frame, 0.12, 0, frame)

    # AegisVision Branding
    cv2.putText(
        frame,
        f"AegisVision | {title}",
        (15, 26),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (230, 255, 245),
        1,
        cv2.LINE_AA,
    )

    # Operational Mode Badge (Emerald Tint)
    mode_tag = f"[{mode_name}]"
    cv2.putText(
        frame,
        mode_tag,
        (canvas_w - 210, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (212, 182, 6),  # Teal/Cyan in BGR
        2,
        cv2.LINE_AA,
    )

    # Real-Time Frame Rate Meter
    if fps is not None:
        cv2.putText(
            frame,
            f"{fps:.1f} FPS",
            (canvas_w - 90, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (129, 185, 16),  # Emerald Green in BGR
            2,
            cv2.LINE_AA,
        )

    return frame


def draw_styled_bbox(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    color: Tuple[int, int, int] = (129, 185, 16),
    confidence: Optional[float] = None,
) -> np.ndarray:
    """Render corner-accented bounding box and informative text badge on face ROI."""
    x, y, w, h = bbox
    corner_arm = min(22, w // 4, h // 4)
    stroke_thickness = 2

    # Draw primary enclosing rectangle
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1)

    # Highlight tactical corners
    # Top-Left corner
    cv2.line(frame, (x, y), (x + corner_arm, y), color, stroke_thickness)
    cv2.line(frame, (x, y), (x, y + corner_arm), color, stroke_thickness)
    # Top-Right corner
    cv2.line(frame, (x + w, y), (x + w - corner_arm, y), color, stroke_thickness)
    cv2.line(frame, (x + w, y), (x + w, y + corner_arm), color, stroke_thickness)
    # Bottom-Left corner
    cv2.line(frame, (x, y + h), (x + corner_arm, y + h), color, stroke_thickness)
    cv2.line(frame, (x, y + h), (x, y + h - corner_arm), color, stroke_thickness)
    # Bottom-Right corner
    cv2.line(frame, (x + w, y + h), (x + w - corner_arm, y + h), color, stroke_thickness)
    cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_arm), color, stroke_thickness)

    # Render formatted identification badge
    display_tag = f"{label} [{confidence:.0f}%]" if confidence is not None else label
    (tag_w, tag_h), _ = cv2.getTextSize(display_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    badge_anchor_y = max(0, y - tag_h - 10)
    cv2.rectangle(frame, (x, badge_anchor_y), (x + tag_w + 10, y), color, -1)
    cv2.putText(
        frame,
        display_tag,
        (x + 5, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (10, 15, 12),
        1,
        cv2.LINE_AA,
    )
    return frame


def generate_synthetic_demo_frame(step: int = 0) -> np.ndarray:
    """
    Synthesize an animated face canvas with geometric features for camera-free evaluation.
    Enables autonomous pipeline validation without physical webcams.
    """
    canvas = np.full((480, 640, 3), 28, dtype=np.uint8)

    # Subtle background matrix grid
    for gx in range(0, 640, 40):
        cv2.line(canvas, (gx, 0), (gx, 480), (38, 42, 40), 1)
    for gy in range(0, 480, 40):
        cv2.line(canvas, (0, gy), (640, gy), (38, 42, 40), 1)

    # Centralized synthetic candidate geometry
    origin_x, origin_y = 320, 240
    # Cranial ellipse
    cv2.ellipse(canvas, (origin_x, origin_y), (92, 118), 0, 0, 360, (210, 215, 210), -1)
    # Hairline outline
    cv2.ellipse(canvas, (origin_x, origin_y - 62), (96, 62), 0, 180, 360, (32, 36, 34), -1)
    # Ocular geometry
    cv2.circle(canvas, (origin_x - 36, origin_y - 20), 13, (250, 250, 250), -1)
    cv2.circle(canvas, (origin_x + 36, origin_y - 20), 13, (250, 250, 250), -1)
    cv2.circle(canvas, (origin_x - 36, origin_y - 20), 5, (35, 40, 38), -1)
    cv2.circle(canvas, (origin_x + 36, origin_y - 20), 5, (35, 40, 38), -1)
    # Nasal ridge
    cv2.line(canvas, (origin_x, origin_y - 10), (origin_x, origin_y + 20), (130, 135, 130), 3)
    # Oral cavity
    cv2.ellipse(canvas, (origin_x, origin_y + 46), (36, 16), 0, 0, 180, (60, 65, 205), -1)

    return canvas
