"""
Unit Verification Test Suite for Pinhole De-Projection & Depth Extraction.
Validates inverse projection equations, optical axis rays, and depth extraction.
"""

import unittest
import numpy as np

from src.config import CameraIntrinsics
from src.depth_engine import DepthEngine, SpatialObject3D
from src.detector import Detection2D
from src.neural_depth import colorize_depth_map


class TestProjectionMath(unittest.TestCase):
    """Test suite for mathematical projection equations."""

    def setUp(self):
        # Known calibrated camera: 600px focal length, 320x240 center
        self.intrinsics = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
        self.engine = DepthEngine(intrinsics=self.intrinsics)

    def test_optical_axis_center_projection(self):
        """
        When an object is detected exactly at the optical center (cx=320, cy=240),
        its horizontal (X) and vertical (Y) offsets must be exactly 0.0 meters.
        """
        x, y, z = self.engine.deproject_pixel_to_3d(u=320.0, v=240.0, depth_z=1.5)
        self.assertAlmostEqual(x, 0.0, places=4, msg="Central pixel must project to X=0")
        self.assertAlmostEqual(y, 0.0, places=4, msg="Central pixel must project to Y=0")
        self.assertAlmostEqual(z, 1.5, places=4, msg="Z depth must match input depth")

    def test_horizontal_right_projection(self):
        """
        Pixel offset of +300 pixels to the right (u=620) at Z=1.0 meter:
        X = ((620 - 320) * 1.0) / 600 = 300 / 600 = +0.50 meters.
        """
        x, y, z = self.engine.deproject_pixel_to_3d(u=620.0, v=240.0, depth_z=1.0)
        self.assertAlmostEqual(x, 0.50, places=4)
        self.assertAlmostEqual(y, 0.0, places=4)
        self.assertAlmostEqual(z, 1.0, places=4)

    def test_vertical_down_projection(self):
        """
        Pixel offset of +120 pixels downwards (v=360) at Z=2.0 meters:
        Y = ((360 - 240) * 2.0) / 600 = 240 / 600 = +0.40 meters.
        """
        x, y, z = self.engine.deproject_pixel_to_3d(u=320.0, v=360.0, depth_z=2.0)
        self.assertAlmostEqual(x, 0.0, places=4)
        self.assertAlmostEqual(y, 0.40, places=4)
        self.assertAlmostEqual(z, 2.0, places=4)

    def test_monocular_pinhole_depth_heuristic(self):
        """
        Known bottle of height 0.22m subtending 200 pixels at fy=600:
        Z = (600 * 0.22) / 200 = 132 / 200 = 0.66 meters.
        """
        est_z = self.engine.estimate_monocular_depth(label="bottle", bbox_height_px=200.0)
        self.assertAlmostEqual(est_z, 0.66, places=2)

    def test_rgbd_median_depth_extraction(self):
        """
        A depth map containing depth values around 850mm with noisy edges
        must yield a clean median depth of 0.850 meters.
        """
        mock_depth = np.zeros((480, 640), dtype=np.uint16)
        # Fill bounding box area with 850mm
        mock_depth[100:300, 100:300] = 850
        # Add boundary noise (zeros)
        mock_depth[100:110, 100:300] = 0

        depth_m = self.engine.extract_depth_from_map(bbox=(100, 100, 300, 300), depth_map=mock_depth)
        self.assertIsNotNone(depth_m)
        self.assertAlmostEqual(depth_m, 0.85, places=3)

    def test_localize_detections_pipeline(self):
        """Verify full conversion from 2D detections to 3D spatial objects."""
        d2 = Detection2D(
            label="cup",
            class_id=41,
            confidence=0.92,
            bbox=(270, 200, 370, 300),
            centroid=(320.0, 250.0),
        )
        spatial_list = self.engine.localize_detections([d2])
        self.assertEqual(len(spatial_list), 1)
        obj3d = spatial_list[0]
        self.assertEqual(obj3d.label, "cup")
        self.assertGreater(obj3d.z, 0.1)
        self.assertGreater(obj3d.distance, 0.1)

    def test_resolution_scaled_intrinsics_projection(self):
        """
        Verify that a 1280x720 frame scales calibrated 640x480 intrinsics so the
        optical center (640, 360) still projects to X=0.0, Y=0.0.
        """
        x, y, z = self.engine.deproject_pixel_to_3d(
            u=640.0, v=360.0, depth_z=1.0, frame_shape=(720, 1280)
        )
        self.assertAlmostEqual(x, 0.0, places=4)
        self.assertAlmostEqual(y, 0.0, places=4)
        self.assertAlmostEqual(z, 1.0, places=4)

    def test_seated_person_partial_visibility_depth(self):
        """
        A seated person whose bounding box touches the bottom of a 480p frame
        uses the upper-body prior (0.55m) instead of full standing height (1.70m).
        """
        # bbox height = 330px, width = 300px, touches bottom edge (y2=480)
        est_z = self.engine.estimate_monocular_depth(
            label="person",
            bbox_height_px=330.0,
            frame_shape=(480, 640),
            bbox=(170, 150, 470, 480),
        )
        # Expected: (600 * 0.55) / 330 = 1.00m (not ~3.09m)
        self.assertAlmostEqual(est_z, 1.00, places=2)

    def test_neural_depth_integration_and_fallback(self):
        """
        Verify DepthEngine uses Depth Anything V2 metric map when enabled,
        caches last_depth_map, and falls back to Pinhole Geometric Prior when disabled.
        """
        class MockNeuralEstimator:
            def estimate_depth(self, frame_bgr, force=False):
                # Constant 0.72m metric depth map
                return np.full(frame_bgr.shape[:2], 0.72, dtype=np.float32)

        engine = DepthEngine(intrinsics=self.intrinsics, neural_estimator=MockNeuralEstimator())
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = Detection2D("bottle", 39, 0.91, (260, 140, 380, 340), (320.0, 240.0))

        # 1. With neural depth enabled
        objs_neural = engine.localize_detections(
            [det], frame_bgr=dummy_frame, use_neural_depth=True
        )
        self.assertEqual(len(objs_neural), 1)
        self.assertEqual(objs_neural[0].depth_source, "Depth Anything V2")
        self.assertAlmostEqual(objs_neural[0].z, 0.72, places=2)
        self.assertIsNotNone(engine.last_depth_map)

        # 2. With neural depth disabled -> geometric prior fallback
        objs_prior = engine.localize_detections(
            [det], frame_bgr=dummy_frame, use_neural_depth=False
        )
        self.assertEqual(objs_prior[0].depth_source, "Pinhole Geometric Prior")
        self.assertAlmostEqual(objs_prior[0].z, 0.66, places=2)

    def test_colorize_depth_map_output(self):
        """Verify depth heatmap rendering outputs valid (H, W, 3) uint8 BGR image."""
        depth_m = np.linspace(0.3, 3.0, 480 * 640, dtype=np.float32).reshape(480, 640)
        heatmap = colorize_depth_map(depth_m)
        self.assertEqual(heatmap.shape, (480, 640, 3))
        self.assertEqual(heatmap.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
