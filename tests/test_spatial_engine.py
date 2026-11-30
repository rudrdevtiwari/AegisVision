"""
Unit Verification Test Suite for AegisVision 3D Spatial Robot Perception Engine.
Validates pinhole camera de-projection, metric depth estimation, coordinate smoothing,
and ROS 2 robotics bridge serialization.
"""

import unittest
import numpy as np
from src.spatial_engine import SpatialEngine, CameraIntrinsics, SpatialDetection
from src.ros2_bridge import SpatialRoboticsBridge
from src.utils import SpatialCoordinateFilter


class TestSpatialPerception(unittest.TestCase):
    """Test suite executing mathematical and spatial coordinate checks."""

    def setUp(self):
        self.intrinsics = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
        self.engine = SpatialEngine(intrinsics=self.intrinsics)
        self.bridge = SpatialRoboticsBridge()
        self.filter = SpatialCoordinateFilter(alpha=0.5)

    def test_center_deprojection(self):
        """Optical axis ray: (320, 240) at depth 1.5m must yield X=0.0m, Y=0.0m, Z=1.5m."""
        x, y, z = self.engine.deproject_pixel_to_point(320.0, 240.0, 1.5)
        self.assertAlmostEqual(x, 0.0, places=4)
        self.assertAlmostEqual(y, 0.0, places=4)
        self.assertAlmostEqual(z, 1.5, places=4)

    def test_off_center_deprojection(self):
        """Rightward offset: u=620 (300px right), Z=2.0m -> X = (300 * 2.0) / 600 = 1.0m."""
        x, y, z = self.engine.deproject_pixel_to_point(620.0, 240.0, 2.0)
        self.assertAlmostEqual(x, 1.0, places=4)
        self.assertAlmostEqual(y, 0.0, places=4)
        self.assertAlmostEqual(z, 2.0, places=4)

    def test_monocular_depth_estimation(self):
        """Bottle of height 0.22m subtending 200 pixels at fy=600 must give Z = (600*0.22)/200 = 0.66m."""
        est_z = self.engine.estimate_monocular_depth("bottle", 200.0)
        self.assertAlmostEqual(est_z, 0.66, places=2)

    def test_depth_map_kernel_extraction(self):
        """Depth map median sampling should reject boundary zeroes and extract correct depth."""
        depth_map = np.full((480, 640), 750, dtype=np.uint16)  # 750 mm = 0.75 m
        depth_m = self.engine.extract_depth_from_map((100, 100, 300, 300), depth_map)
        self.assertIsNotNone(depth_m)
        self.assertAlmostEqual(depth_m, 0.75, places=3)

    def test_coordinate_filter_smoothing(self):
        """Filter should average successive noisy coordinates using EMA."""
        p1 = self.filter.smooth("cup", (0.10, 0.00, 0.50))
        self.assertEqual(p1, (0.10, 0.00, 0.50))

        p2 = self.filter.smooth("cup", (0.12, 0.02, 0.52))
        self.assertAlmostEqual(p2[0], 0.11, places=2)
        self.assertAlmostEqual(p2[1], 0.01, places=2)
        self.assertAlmostEqual(p2[2], 0.51, places=2)

    def test_ros2_bridge_telemetry_cache(self):
        """ROS 2 bridge should cache telemetry in memory even when running standalone."""
        det = SpatialDetection("cup", 41, 0.89, (50, 50, 150, 150), (100.0, 100.0), 0.15, -0.05, 0.65, "Prior")
        self.bridge.publish_detections([det])
        telemetry = self.bridge.get_latest_telemetry()
        self.assertEqual(len(telemetry), 1)
        self.assertEqual(telemetry[0]["label"], "cup")
        self.assertAlmostEqual(telemetry[0]["z"], 0.65, places=2)


if __name__ == "__main__":
    unittest.main()
