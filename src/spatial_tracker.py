"""
SpatialVision 3D Kalman Filter Tracker: Trajectory Smoothing & Velocity Estimation.
Filters measurement noise and depth jitter across real-world X, Y, Z spatial coordinates
to output smooth, physically consistent 6-DoF target poses for robotic manipulation.
"""

import time
import numpy as np
from typing import Dict, List, Tuple, Optional

from src.depth_engine import SpatialObject3D
from src.config import KALMAN_PROCESS_NOISE, KALMAN_MEASUREMENT_NOISE, KALMAN_MAX_AGE_SECONDS


class KalmanFilter3D:
    """
    Constant-Velocity 3D Kalman Filter.
    State: [x, y, z, vx, vy, vz]^T
    Measurement: [x, y, z]^T
    """

    def __init__(self, initial_xyz: Tuple[float, float, float], process_noise: float = KALMAN_PROCESS_NOISE, measurement_noise: float = KALMAN_MEASUREMENT_NOISE):
        self.x = np.array([initial_xyz[0], initial_xyz[1], initial_xyz[2], 0.0, 0.0, 0.0], dtype=np.float64)

        # State covariance matrix P
        self.P = np.eye(6, dtype=np.float64) * 0.1

        # Measurement matrix H
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        # Measurement noise covariance R
        self.R = np.eye(3, dtype=np.float64) * measurement_noise

        # Base process noise Q
        self.q_var = process_noise
        self.last_time = time.time()

    def predict(self) -> np.ndarray:
        """Propagate state forward using elapsed time dt."""
        now = time.time()
        dt = max(1e-3, min(0.5, now - self.last_time))
        self.last_time = now

        # State transition matrix F
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        # Process noise covariance Q (discrete white noise acceleration)
        Q = np.eye(6, dtype=np.float64) * self.q_var
        Q[3:, 3:] *= dt

        # State and covariance propagation
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[:3]

    def update(self, measurement: Tuple[float, float, float]) -> np.ndarray:
        """Correct state estimate using incoming spatial measurement (X, Y, Z)."""
        z_meas = np.array(measurement, dtype=np.float64)

        # Innovation: y = z - H * x
        y = z_meas - (self.H @ self.x)

        # Innovation covariance: S = H * P * H^T + R
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman Gain: K = P * H^T * S^-1
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # State and covariance correction
        self.x = self.x + (K @ y)
        I = np.eye(6, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        return self.x[:3]

    @property
    def position(self) -> Tuple[float, float, float]:
        return (float(self.x[0]), float(self.x[1]), float(self.x[2]))

    @property
    def velocity(self) -> Tuple[float, float, float]:
        return (float(self.x[3]), float(self.x[4]), float(self.x[5]))


class SpatialTracker3D:
    """
    Multi-Target 3D Spatial Tracker with Kalman Filtering & Gated Association.
    Maintains persistent tracks across object classes, removing sensor noise and occlusion gaps.
    """

    def __init__(
        self,
        association_gate_meters: float = 0.35,
        max_age_seconds: float = KALMAN_MAX_AGE_SECONDS,
    ):
        self.gate_m = association_gate_meters
        self.max_age_s = max_age_seconds
        # track_key -> { 'filter': KalmanFilter3D, 'last_seen': float, 'label': str }
        self.tracks: Dict[str, Dict] = {}

    def track(self, raw_spatial_objects: List[SpatialObject3D]) -> List[SpatialObject3D]:
        """
        Process raw detections through predictive Kalman smoothing and update tracks.
        """
        now = time.time()

        # 1. Prediction step on all existing tracks
        for track_id, t_info in list(self.tracks.items()):
            t_info["filter"].predict()
            if (now - t_info["last_seen"]) > self.max_age_s:
                del self.tracks[track_id]

        # 2. Measurement association (1-to-1 gated nearest neighbor)
        candidate_pairs: List[Tuple[float, int, str]] = []
        for det_idx, raw_obj in enumerate(raw_spatial_objects):
            for track_key, t_info in self.tracks.items():
                if t_info["label"] == raw_obj.label:
                    pred_pos = t_info["filter"].position
                    dist = float(np.linalg.norm(np.array(pred_pos) - np.array(raw_obj.xyz)))
                    if dist < self.gate_m:
                        candidate_pairs.append((dist, det_idx, track_key))

        # Assign closest pairs first, enforcing strict 1-to-1 track matching
        candidate_pairs.sort(key=lambda item: item[0])
        matched_det_to_track: Dict[int, str] = {}
        used_tracks = set()

        for _, det_idx, track_key in candidate_pairs:
            if det_idx not in matched_det_to_track and track_key not in used_tracks:
                matched_det_to_track[det_idx] = track_key
                used_tracks.add(track_key)

        smoothed_objects: List[SpatialObject3D] = []
        for det_idx, raw_obj in enumerate(raw_spatial_objects):
            best_track_key = matched_det_to_track.get(det_idx)

            if best_track_key is not None:
                # Update existing track
                kf = self.tracks[best_track_key]["filter"]
                kf.update(raw_obj.xyz)
                self.tracks[best_track_key]["last_seen"] = now
                sx, sy, sz = kf.position
            else:
                # Initialize new unique track anchor
                new_key = f"{raw_obj.label}_{len(self.tracks) + 1}_{det_idx}_{int(now*1000)%10000}"
                kf = KalmanFilter3D(raw_obj.xyz)
                self.tracks[new_key] = {
                    "filter": kf,
                    "last_seen": now,
                    "label": raw_obj.label,
                }
                sx, sy, sz = raw_obj.xyz

            smoothed_objects.append(
                SpatialObject3D(
                    label=raw_obj.label,
                    class_id=raw_obj.class_id,
                    confidence=raw_obj.confidence,
                    bbox_2d=raw_obj.bbox_2d,
                    center_2d=raw_obj.center_2d,
                    x=round(sx, 3),
                    y=round(sy, 3),
                    z=round(sz, 3),
                    depth_source=raw_obj.depth_source,
                )
            )

        return smoothed_objects

    def reset(self):
        """Reset all active tracks."""
        self.tracks.clear()
