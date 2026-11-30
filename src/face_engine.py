"""
Biometric Vision Pipeline for AegisVision Attendance Framework.
Executes Viola-Jones Haar Cascade multi-scale localization,
Contrast Limited Adaptive Histogram Equalization (CLAHE) for illumination normalization,
and Local Binary Patterns Histograms (LBPH) for biometric verification.
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from src.config import (
    FACES_DIR,
    MODELS_DIR,
    LBPH_MODEL_PATH,
    FACE_RECOGNITION_CONFIDENCE_THRESHOLD,
    FACE_IMG_SIZE,
    CASCADE_SCALE_FACTOR,
    CASCADE_MIN_NEIGHBORS,
)


class FaceEngine:
    """Orchestrates face detection, contrast normalization, training, and biometric inference."""

    def __init__(self):
        # Resolve Viola-Jones Haar cascade from local models repository or OpenCV bundle
        local_cascade_file = MODELS_DIR / "haarcascade_frontalface_default.xml"
        if local_cascade_file.exists():
            haarcascade_file = str(local_cascade_file)
        else:
            haarcascade_file = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")

        if not os.path.exists(haarcascade_file):
            raise FileNotFoundError(f"Viola-Jones Haar model missing at: {haarcascade_file}")
        self.detector = cv2.CascadeClassifier(haarcascade_file)

        # Contrast Limited Adaptive Histogram Equalization for illumination invariance
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        # LBPH Biometric Classifier Setup
        self.recognizer = None
        self.label_map_path = MODELS_DIR / "label_map.json"
        self.label_to_user: Dict[int, str] = {}
        self.user_to_label: Dict[str, int] = {}

        self._build_recognizer_instance()
        self.load_model()

    def _build_recognizer_instance(self):
        """Instantiate LBPH Face Recognizer with standard spatial radius and neighborhood."""
        try:
            if hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create"):
                self.recognizer = cv2.face.LBPHFaceRecognizer_create(
                    radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=100.0
                )
            else:
                self.recognizer = None
        except Exception as err:
            print(f"[AEGIS ENGINE ERROR] Recognizer initialization failure: {err}")
            self.recognizer = None

    def preprocess_face(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Normalize facial ROI: convert to single-channel grayscale,
        apply localized CLAHE contrast adjustment, and scale to canonical dimensions.
        """
        if face_crop is None or face_crop.size == 0:
            return np.zeros(FACE_IMG_SIZE, dtype=np.uint8)

        if len(face_crop.shape) == 3:
            monochrome_roi = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        else:
            monochrome_roi = face_crop

        # Mitigate classroom illumination gradients via localized CLAHE
        clahe_enhanced = self.clahe.apply(monochrome_roi)
        canonical_roi = cv2.resize(clahe_enhanced, FACE_IMG_SIZE, interpolation=cv2.INTER_AREA)
        return canonical_roi

    def detect_faces(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Scan input image canvas for facial regions via multi-scale Viola-Jones cascade.
        Returns coordinates formatted as (x, y, width, height).
        """
        if frame is None or frame.size == 0:
            return []

        if len(frame.shape) == 3:
            gray_canvas = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray_canvas = frame

        detected_rois = self.detector.detectMultiScale(
            gray_canvas,
            scaleFactor=CASCADE_SCALE_FACTOR,
            minNeighbors=CASCADE_MIN_NEIGHBORS,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [(int(rx), int(ry), int(rw), int(rh)) for (rx, ry, rw, rh) in detected_rois]

    def save_face_sample(self, user_id: str, face_crop: np.ndarray) -> int:
        """
        Process, normalize, and store biometric training sample for an enrolled candidate.
        Returns aggregate count of stored samples for this candidate.
        """
        candidate_dir = FACES_DIR / str(user_id)
        candidate_dir.mkdir(parents=True, exist_ok=True)

        current_samples = list(candidate_dir.glob("*.jpg"))
        next_serial = len(current_samples) + 1

        normalized_crop = self.preprocess_face(face_crop)
        destination_path = candidate_dir / f"sample_{next_serial:03d}.jpg"
        cv2.imwrite(str(destination_path), normalized_crop)

        return len(list(candidate_dir.glob("*.jpg")))

    def train(self) -> Tuple[bool, str]:
        """
        Extract spatial LBP histograms across all enrolled candidate samples
        and serialize the trained model weights to disk.
        """
        if self.recognizer is None:
            return False, "LBPH Face Recognizer unavailable in active OpenCV compilation."

        face_samples = []
        target_labels = []
        label_index_map = {}
        user_index_map = {}
        numeric_label = 0

        enrolled_directories = [p for p in FACES_DIR.iterdir() if p.is_dir()]
        if not enrolled_directories:
            return False, "No student sample folders detected in repository."

        total_extracted = 0
        for subj_dir in enrolled_directories:
            student_id = subj_dir.name
            image_records = list(subj_dir.glob("*.jpg"))
            if not image_records:
                continue

            numeric_label += 1
            label_index_map[numeric_label] = student_id
            user_index_map[student_id] = numeric_label

            for img_record in image_records:
                matrix = cv2.imread(str(img_record), cv2.IMREAD_GRAYSCALE)
                if matrix is not None:
                    norm_matrix = cv2.resize(matrix, FACE_IMG_SIZE) if matrix.shape != FACE_IMG_SIZE else matrix
                    face_samples.append(norm_matrix)
                    target_labels.append(numeric_label)
                    total_extracted += 1

                    # Dynamic Multi-Condition Biometric Augmentation:
                    # 1. Horizontal mirror reflection
                    face_samples.append(cv2.flip(norm_matrix, 1))
                    target_labels.append(numeric_label)

                    # 2. Illumination compensation (+20 and -20 brightness)
                    face_samples.append(cv2.convertScaleAbs(norm_matrix, alpha=1.0, beta=20))
                    target_labels.append(numeric_label)
                    face_samples.append(cv2.convertScaleAbs(norm_matrix, alpha=1.0, beta=-20))
                    target_labels.append(numeric_label)

                    # 3. Dynamic contrast scaling
                    face_samples.append(cv2.convertScaleAbs(norm_matrix, alpha=1.18, beta=0))
                    target_labels.append(numeric_label)
                    face_samples.append(cv2.convertScaleAbs(norm_matrix, alpha=0.85, beta=0))
                    target_labels.append(numeric_label)

                    # 4. Micro-optical blur (simulates slight webcam focus/motion variations)
                    face_samples.append(cv2.GaussianBlur(norm_matrix, (3, 3), 0))
                    target_labels.append(numeric_label)

                    # 5. Pose rotation variations (+5 degrees and -5 degrees)
                    rot_center = (FACE_IMG_SIZE[0] // 2, FACE_IMG_SIZE[1] // 2)
                    m_pos = cv2.getRotationMatrix2D(rot_center, 5.0, 1.0)
                    m_neg = cv2.getRotationMatrix2D(rot_center, -5.0, 1.0)
                    face_samples.append(cv2.warpAffine(norm_matrix, m_pos, FACE_IMG_SIZE, borderMode=cv2.BORDER_REPLICATE))
                    target_labels.append(numeric_label)
                    face_samples.append(cv2.warpAffine(norm_matrix, m_neg, FACE_IMG_SIZE, borderMode=cv2.BORDER_REPLICATE))
                    target_labels.append(numeric_label)

        if not face_samples:
            return False, "Zero valid face samples available for biometric training."

        try:
            self.recognizer.train(face_samples, np.array(target_labels, dtype=np.int32))
            self.recognizer.save(str(LBPH_MODEL_PATH))

            # Persist numeric-to-identity mappings
            self.label_to_user = label_index_map
            self.user_to_label = user_index_map
            with open(self.label_map_path, "w", encoding="utf-8") as f:
                json.dump({str(k): v for k, v in label_index_map.items()}, f, indent=2)

            return True, f"LBPH model compiled successfully: {total_extracted} samples across {len(user_index_map)} enrolled subjects."
        except Exception as train_exc:
            return False, f"Classifier training failed: {train_exc}"

    def load_model(self) -> bool:
        """Deserialize trained LBPH weights and label registry from filesystem."""
        if not LBPH_MODEL_PATH.exists() or not self.label_map_path.exists():
            return False

        try:
            if self.recognizer is not None:
                self.recognizer.read(str(LBPH_MODEL_PATH))
            with open(self.label_map_path, "r", encoding="utf-8") as f:
                raw_json = json.load(f)
                self.label_to_user = {int(k): v for k, v in raw_json.items()}
                self.user_to_label = {v: int(k) for k, v in raw_json.items()}
            return True
        except Exception as load_err:
            print(f"[AEGIS ENGINE ERROR] Model loading failure: {load_err}")
            return False

    def predict(self, face_crop: np.ndarray) -> Tuple[Optional[str], float, bool]:
        """
        Execute biometric recognition on an input face patch using LBPH Chi-Square distance.
        Returns:
            user_id: Authenticated student identifier or None
            confidence: Normalized recognition confidence score (0 to 100%)
            is_recognized: True if statistical distance is within acceptance ceiling
        """
        if self.recognizer is None or not self.label_to_user:
            return None, 0.0, False

        prepared_roi = self.preprocess_face(face_crop)
        try:
            predicted_label, chi_square_distance = self.recognizer.predict(prepared_roi)
            # Calibrated confidence percentage mapping for LBPH Chi-Square distance
            confidence_pct = max(0.0, min(100.0, 100.0 - (chi_square_distance * 0.45)))
            is_authenticated = (chi_square_distance <= FACE_RECOGNITION_CONFIDENCE_THRESHOLD) and (predicted_label in self.label_to_user)

            if is_authenticated:
                return self.label_to_user[predicted_label], confidence_pct, True
            else:
                return None, confidence_pct, False
        except Exception as predict_err:
            print(f"[AEGIS PREDICT ERROR] Biometric scoring exception: {predict_err}")
            return None, 0.0, False
