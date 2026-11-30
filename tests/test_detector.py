"""
Unit Verification Test Suite for Object Detector & 3D Kalman Tracker.
Validates 2D inference classes, 3D Kalman smoothing, and ROS 2 serialization.
"""

import unittest
import numpy as np
import time

from src.detector import Detection2D, ObjectDetector
from src.depth_engine import SpatialObject3D
from src.spatial_tracker import KalmanFilter3D, SpatialTracker3D
from src.ros2_node import SpatialPerceptionNode


class TestDetectorAndTracker(unittest.TestCase):
    """Test suite for perception inference and Kalman tracking."""

    def test_detection2d_geometry(self):
        """Validate 2D bounding box geometry properties."""
        det = Detection2D(
            label="bottle",
            class_id=39,
            confidence=0.95,
            bbox=(100, 150, 260, 450),
            centroid=(180.0, 300.0),
        )
        self.assertEqual(det.width, 160)
        self.assertEqual(det.height, 300)
        self.assertEqual(det.centroid, (180.0, 300.0))

    def test_kalman_filter_3d_smoothing(self):
        """
        Verify that a 3D Kalman Filter correctly smooths noisy coordinate measurements.
        """
        initial_pos = (0.20, -0.05, 0.70)
        kf = KalmanFilter3D(initial_xyz=initial_pos, process_noise=1e-3, measurement_noise=1e-2)

        # Predict forward
        time.sleep(0.01)
        pred = kf.predict()
        self.assertAlmostEqual(pred[0], 0.20, places=2)

        # Update with noisy measurement (+3cm noise)
        noisy_measurement = (0.23, -0.04, 0.73)
        corrected = kf.update(noisy_measurement)

        # Corrected state must be pulled towards the measurement while dampening the noise
        self.assertGreater(corrected[0], 0.20)
        self.assertLess(corrected[0], 0.23)
        self.assertAlmostEqual(corrected[2], 0.72, delta=0.03)

    def test_spatial_tracker_multitarget(self):
        """
        Validate multi-target spatial association and persistent tracking.
        """
        tracker = SpatialTracker3D(association_gate_meters=0.40)

        obj1 = SpatialObject3D("bottle", 39, 0.92, (10, 10, 50, 50), (30, 30), 0.15, -0.02, 0.65, "RGB-D")
        obj2 = SpatialObject3D("cup", 41, 0.88, (80, 80, 120, 120), (100, 100), -0.20, 0.05, 0.50, "RGB-D")

        # Cycle 1: Track initialization
        tracked_c1 = tracker.track([obj1, obj2])
        self.assertEqual(len(tracked_c1), 2)
        self.assertEqual(len(tracker.tracks), 2)

        # Cycle 2: Successive frame with slight motion
        obj1_moved = SpatialObject3D("bottle", 39, 0.93, (10, 10, 50, 50), (30, 30), 0.16, -0.02, 0.66, "RGB-D")
        tracked_c2 = tracker.track([obj1_moved])
        self.assertEqual(len(tracked_c2), 1)
        self.assertEqual(tracked_c2[0].label, "bottle")
        self.assertAlmostEqual(tracked_c2[0].x, 0.155, delta=0.02)

    def test_ros2_node_telemetry_cache(self):
        """Validate that the ROS 2 node caches structured telemetry for web UI & CLI."""
        node = SpatialPerceptionNode()
        obj = SpatialObject3D("tool", 5, 0.89, (50, 50, 100, 100), (75, 75), 0.05, 0.12, 0.45, "Prior")
        node.publish_objects([obj])

        telemetry = node.get_latest_telemetry()
        self.assertEqual(len(telemetry), 1)
        self.assertEqual(telemetry[0]["label"], "tool")
        self.assertAlmostEqual(telemetry[0]["z"], 0.45, places=2)
        self.assertAlmostEqual(telemetry[0]["distance"], obj.distance, places=3)


if __name__ == "__main__":
    unittest.main()
