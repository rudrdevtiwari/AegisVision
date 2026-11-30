"""
Visual Telemetry and Spatial Presentation Utilities for AegisVision 3D Robot Perception.
Supplies 3D spatial wireframe rendering, metric XYZ telemetry tags,
exponentially smoothed FPS metering, and temporal coordinate filtering.
"""

import time
import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List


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


class SpatialCoordinateFilter:
    """
    Temporal smoothing filter for 3D coordinates (X, Y, Z) to eliminate
    depth flickering and detection jitter in robotic perception pipelines.
    Implements an Exponential Moving Average (EMA) with Euclidean spatial association.
    """

    def __init__(self, alpha: float = 0.65, max_distance_m: float = 0.35, max_age_s: float = 1.2):
        self.alpha = alpha
        self.max_distance = max_distance_m
        self.max_age = max_age_s
        self.tracks: Dict[str, Dict] = {}

    def smooth(
        self,
        label: str,
        raw_xyz: Tuple[float, float, float]
    ) -> Tuple[float, float, float]:
        """
        Apply temporal smoothing to raw spatial coordinates (X, Y, Z).
        Returns filtered (X, Y, Z) in meters.
        """
        now = time.time()
        rx, ry, rz = raw_xyz

        # Purge stale tracks
        stale_keys = [k for k, v in self.tracks.items() if (now - v['timestamp']) > self.max_age]
        for k in stale_keys:
            del self.tracks[k]

        if label in self.tracks:
            prev = self.tracks[label]
            px, py, pz = prev['x'], prev['y'], prev['z']
            dist = np.sqrt((rx - px) ** 2 + (ry - py) ** 2 + (rz - pz) ** 2)

            if dist <= self.max_distance:
                sx = self.alpha * rx + (1.0 - self.alpha) * px
                sy = self.alpha * ry + (1.0 - self.alpha) * py
                sz = self.alpha * rz + (1.0 - self.alpha) * pz
                self.tracks[label] = {'x': sx, 'y': sy, 'z': sz, 'timestamp': now}
                return (round(sx, 3), round(sy, 3), round(sz, 3))

        # Initialize new track anchor
        self.tracks[label] = {'x': rx, 'y': ry, 'z': rz, 'timestamp': now}
        return (round(rx, 3), round(ry, 3), round(rz, 3))

    def reset(self):
        """Clear all active spatial coordinate tracks."""
        self.tracks.clear()


def draw_header_hud(
    frame: np.ndarray,
    title: str = "3D Robot Perception & Spatial Tracking",
    fps: Optional[float] = None,
    mode_name: str = "SPATIAL_3D",
) -> np.ndarray:
    """Render a modern glassmorphic telemetry header with FPS and robotics mode tag."""
    canvas_h, canvas_w, _ = frame.shape
    tint_layer = frame.copy()

    # Dark obsidian glass banner
    cv2.rectangle(tint_layer, (0, 0), (canvas_w, 44), (10, 20, 18), -1)
    cv2.addWeighted(tint_layer, 0.88, frame, 0.12, 0, frame)

    # Branding & Subsystem Title
    cv2.putText(
        frame,
        f"AegisVision | {title}",
        (15, 28),
        cv2.FONT_HERSHEY_DUPLEX,
        0.65,
        (230, 255, 245),
        1,
        cv2.LINE_AA,
    )

    # Operational Robotics Mode Badge (Vivid Teal in BGR: 212, 182, 6)
    mode_tag = f"[{mode_name}]"
    cv2.putText(
        frame,
        mode_tag,
        (canvas_w - 240, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (212, 182, 6),
        2,
        cv2.LINE_AA,
    )

    # Real-Time Frame Rate Meter (Emerald Green in BGR: 129, 185, 16)
    if fps is not None:
        cv2.putText(
            frame,
            f"{fps:.1f} FPS",
            (canvas_w - 85, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (129, 185, 16),
            2,
            cv2.LINE_AA,
        )

    return frame


def draw_spatial_bbox(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    confidence: float,
    spatial_coords: Tuple[float, float, float],
    color: Tuple[int, int, int] = (212, 182, 6),  # Teal/Cyan in BGR
    draw_3d_box: bool = True,
) -> np.ndarray:
    """
    Render 3D spatial wireframe bounding box, precision centroid crosshair,
    and two-line metric spatial pose badge:
    [Object Name] | Conf: XX%
    Pos: [X: +0.12m, Y: -0.05m, Z: 0.65m]
    """
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    x, y, z = spatial_coords
    corner_arm = min(22, max(6, w // 4), max(6, h // 4))

    # Optional 3D projected wireframe cuboid
    if draw_3d_box:
        # Scale 3D depth perspective offset according to distance Z
        scale_depth = max(10, min(35, int(18.0 / max(0.4, z))))
        ox = -int(scale_depth * np.sign(x if abs(x) > 0.05 else 1.0))
        oy = -scale_depth

        bx1, by1 = x1 + ox, y1 + oy
        bx2, by2 = x2 + ox, y2 + oy

        # Back face wireframe
        back_color = (int(color[0] * 0.5), int(color[1] * 0.5), int(color[2] * 0.5))
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), back_color, 1)

        # Connecting isometric depth edges
        cv2.line(frame, (x1, y1), (bx1, by1), back_color, 1, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (bx2, by1), back_color, 1, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (bx1, by2), back_color, 1, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (bx2, by2), back_color, 1, cv2.LINE_AA)

    # Front primary enclosing rectangle
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)

    # Tactical corners on front face
    stroke = 2
    cv2.line(frame, (x1, y1), (x1 + corner_arm, y1), color, stroke)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_arm), color, stroke)
    cv2.line(frame, (x2, y1), (x2 - corner_arm, y1), color, stroke)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_arm), color, stroke)
    cv2.line(frame, (x1, y2), (x1 + corner_arm, y2), color, stroke)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_arm), color, stroke)
    cv2.line(frame, (x2, y2), (x2 - corner_arm, y2), color, stroke)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_arm), color, stroke)

    # Centroid crosshair
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    cv2.circle(frame, (cx, cy), 3, (0, 255, 255), -1)
    cv2.line(frame, (cx - 7, cy), (cx + 7, cy), (0, 255, 255), 1)
    cv2.line(frame, (cx, cy - 7), (cx, cy + 7), (0, 255, 255), 1)

    # Two-line metric telemetry tag
    line1 = f"{label.upper()} | {confidence*100:.0f}%"
    line2 = f"X:{x:+.2f}m Y:{y:+.2f}m Z:{z:.2f}m"

    (w1, h1), _ = cv2.getTextSize(line1, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    (w2, h2), _ = cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    badge_w = max(w1, w2) + 12
    badge_h = h1 + h2 + 14

    anchor_y = y1 - badge_h - 4
    if anchor_y < 0:
        anchor_y = y2 + 4

    # Background card for readability
    sub_img = frame[max(0, anchor_y):min(frame.shape[0], anchor_y + badge_h), x1:min(frame.shape[1], x1 + badge_w)]
    if sub_img.shape[0] > 0 and sub_img.shape[1] > 0:
        overlay = sub_img.copy()
        cv2.rectangle(overlay, (0, 0), (sub_img.shape[1], sub_img.shape[0]), (15, 22, 20), -1)
        cv2.addWeighted(overlay, 0.82, sub_img, 0.18, 0, sub_img)

    cv2.rectangle(frame, (x1, anchor_y), (x1 + badge_w, anchor_y + badge_h), color, 1)
    cv2.putText(
        frame,
        line1,
        (x1 + 6, anchor_y + h1 + 3),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (230, 255, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        line2,
        (x1 + 6, anchor_y + h1 + h2 + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (212, 182, 6),  # Teal in BGR
        1,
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
    """Backward-compatible bounding box renderer."""
    x, y, w, h = bbox
    return draw_spatial_bbox(
        frame,
        (x, y, x + w, y + h),
        label=label,
        confidence=(confidence / 100.0) if (confidence and confidence > 1.0) else (confidence or 1.0),
        spatial_coords=(0.0, 0.0, 1.0),
        color=color,
        draw_3d_box=False,
    )


def generate_synthetic_demo_frame(step: int = 0) -> np.ndarray:
    """
    Synthesize an animated robotic workstation frame with geometric manipulation items
    (cup, bottle, block) for camera-free evaluation and headless CI diagnostics.
    """
    canvas = np.full((480, 640, 3), 24, dtype=np.uint8)

    # Ground plane workspace grid
    for gx in range(0, 640, 40):
        cv2.line(canvas, (gx, 0), (gx, 480), (36, 40, 38), 1)
    for gy in range(0, 480, 40):
        cv2.line(canvas, (0, gy), (640, gy), (36, 40, 38), 1)

    # Robot workspace table boundary
    table_y = 200
    cv2.rectangle(canvas, (60, table_y), (580, 450), (45, 52, 50), -1)
    cv2.rectangle(canvas, (60, table_y), (580, 450), (70, 85, 80), 2)

    # Object 1: Synthetic Bottle (moving slightly with step)
    wobble = int(4 * np.sin(step * 0.2))
    bx, by = 180 + wobble, 260
    cv2.rectangle(canvas, (bx, by), (bx + 50, by + 130), (180, 120, 60), -1)
    cv2.rectangle(canvas, (bx + 15, by - 30), (bx + 35, by), (180, 120, 60), -1)
    cv2.putText(canvas, "BOTTLE", (bx + 3, by + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    # Object 2: Synthetic Cup
    cx, cy = 350, 290
    cv2.rectangle(canvas, (cx, cy), (cx + 60, cy + 70), (60, 160, 200), -1)
    cv2.ellipse(canvas, (cx + 30, cy), (30, 10), 0, 0, 360, (90, 190, 230), -1)
    cv2.putText(canvas, "CUP", (cx + 15, cy + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    # Object 3: Robotic target marker
    cv2.circle(canvas, (320, 400), 16, (0, 220, 180), 1)
    cv2.drawMarker(canvas, (320, 400), (0, 220, 180), cv2.MARKER_CROSS, 20, 1)
    cv2.putText(canvas, "ROBOT BASE FRAME (0, 0, 0)", (230, 435), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 180, 175), 1)

    return canvas
