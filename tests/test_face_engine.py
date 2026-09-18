"""
Unit Verification Test Suite for AegisVision Biometric Face Engine.
Validates Viola-Jones cascade detection, localized CLAHE contrast normalization,
sample persistence, and LBPH biometric training/inference routines.
"""

import unittest
import numpy as np
import cv2
import tempfile
import shutil
from pathlib import Path
from src.face_engine import FaceEngine


class TestFaceEngine(unittest.TestCase):
    """Test suite executing mathematical and algorithmic checks on FaceEngine."""

    @classmethod
    def setUpClass(cls):
        cls.engine = FaceEngine()

    def test_preprocess_face(self):
        """Verify grayscale conversion, localized CLAHE equalization, and spatial standardization."""
        mock_roi = np.random.randint(40, 210, (130, 110, 3), dtype=np.uint8)
        processed = self.engine.preprocess_face(mock_roi)

        self.assertEqual(processed.shape, (200, 200))
        self.assertEqual(processed.dtype, np.uint8)
        self.assertGreater(processed.std(), 0, "Image patch must maintain contrast after CLAHE equalization")

    def test_preprocess_face_already_grayscale(self):
        """Verify 2D single-channel grayscale input is properly handled by CLAHE."""
        mock_gray = np.random.randint(40, 210, (130, 110), dtype=np.uint8)
        processed = self.engine.preprocess_face(mock_gray)

        self.assertEqual(processed.shape, (200, 200))
        self.assertEqual(len(processed.shape), 2)

    def test_detect_faces_empty_frame(self):
        """Ensure detector gracefully handles empty, null, or blank frames without exception."""
        boxes = self.engine.detect_faces(None)
        self.assertEqual(boxes, [])

        blank_canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        detected = self.engine.detect_faces(blank_canvas)
        self.assertIsInstance(detected, list)

    def test_sample_saving_and_training_pipeline(self):
        """Validate sample enrollment and LBPH biometric model compilation loop."""
        temp_sandbox = tempfile.mkdtemp()
        sandbox_faces_dir = Path(temp_sandbox) / "faces"
        sandbox_models_dir = Path(temp_sandbox) / "models"
        sandbox_faces_dir.mkdir(parents=True, exist_ok=True)
        sandbox_models_dir.mkdir(parents=True, exist_ok=True)

        import src.face_engine as fe
        prior_faces_dir = fe.FACES_DIR
        prior_models_dir = fe.MODELS_DIR
        prior_lbph_path = fe.LBPH_MODEL_PATH

        try:
            fe.FACES_DIR = sandbox_faces_dir
            fe.MODELS_DIR = sandbox_models_dir
            fe.LBPH_MODEL_PATH = sandbox_models_dir / "lbph_face_model.yml"
            self.engine.label_map_path = sandbox_models_dir / "label_map.json"

            # Create synthetic enrolled facial samples for 2 candidates
            for cand_id in ["CAND_A", "CAND_B"]:
                for s_idx in range(5):
                    mock_patch = np.full((150, 150, 3), (75 if cand_id == "CAND_A" else 185), dtype=np.uint8)
                    count = self.engine.save_face_sample(cand_id, mock_patch)
                    self.assertGreaterEqual(count, 1)

            self.assertEqual(len(list((sandbox_faces_dir / "CAND_A").glob("*.jpg"))), 5)
            self.assertEqual(len(list((sandbox_faces_dir / "CAND_B").glob("*.jpg"))), 5)

            # Compile recognizer
            success, feedback = self.engine.train()
            if self.engine.recognizer is not None:
                self.assertTrue(success, f"Training routine should succeed: {feedback}")
                self.assertTrue(fe.LBPH_MODEL_PATH.exists(), "Serialized model weights file must exist")

                # Verify biometric inference
                probe_crop = np.full((150, 150, 3), 75, dtype=np.uint8)
                pred_id, conf, match_flag = self.engine.predict(probe_crop)
                self.assertIsNotNone(conf)
                self.assertIsInstance(match_flag, bool)

        finally:
            fe.FACES_DIR = prior_faces_dir
            fe.MODELS_DIR = prior_models_dir
            fe.LBPH_MODEL_PATH = prior_lbph_path
            shutil.rmtree(temp_sandbox, ignore_errors=True)

    def test_predict_uninitialized_model(self):
        """Ensure biometric scoring on uninitialized model returns None gracefully."""
        test_patch = np.zeros((100, 100, 3), dtype=np.uint8)
        cached_labels = self.engine.label_to_user
        self.engine.label_to_user = {}
        pred_uid, conf, is_auth = self.engine.predict(test_patch)
        self.assertIsNone(pred_uid)
        self.assertFalse(is_auth)
        self.engine.label_to_user = cached_labels


if __name__ == "__main__":
    unittest.main()
