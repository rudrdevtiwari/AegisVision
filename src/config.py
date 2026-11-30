"""
AegisVision Biometric Intelligence Suite - Configuration Specifications.
Encapsulates directory topologies, algorithmic hyperparameters, spatial metrics,
and runtime constraints for the biometric attendance engine.
"""

from pathlib import Path

# Filesystem Topology
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FACES_DIR = DATA_DIR / "faces"
MODELS_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "aegisvision.db"

# Guarantee existence of essential persistence directories
for directory in (DATA_DIR, FACES_DIR, MODELS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Viola-Jones Facial Detection Thresholds
CASCADE_SCALE_FACTOR = 1.15
CASCADE_MIN_NEIGHBORS = 5

# Local Binary Patterns Histograms (LBPH) Configuration
LBPH_MODEL_PATH = MODELS_DIR / "lbph_face_model.yml"
FACE_RECOGNITION_CONFIDENCE_THRESHOLD = 70.0  # Chi-Square statistical distance upper bound (lower = stricter identity separation)
MIN_FACE_SAMPLES = 5
FACE_IMG_SIZE = (200, 200)

# Streaming Telemetry & Audit Integrity Guard
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30
COOLDOWN_ATTENDANCE_SECONDS = 10  # Minimum temporal gap between duplicate logs for the same subject
