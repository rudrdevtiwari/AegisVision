# AegisVision 🛡️

> Autonomous Facial Biometrics & Academic Attendance Intelligence Suite

An autonomous, contactless Computer Vision attendance and biometric verification system built for the **VITyarthi — Build Your Own Project** flipped course evaluation in **Computer Vision (CV)**.

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.0%2B-green.svg)](https://opencv.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.45%2B-red.svg)](https://streamlit.io/)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-10%2F10%20Passed-brightgreen.svg)](run_tests.py)
[![Academic Evaluation](https://img.shields.io/badge/VITyarthi-100%25%20Compliant-emerald.svg)](PROJECT_REPORT.md)

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [How It Works](#-how-it-works)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Testing](#-testing)
- [Authors](#-author)

---

## 📖 Overview

**AegisVision** unites classical computer vision algorithms with transactional database persistence to deliver a resilient, high-speed biometric attendance registry. The architecture eliminates fraudulent proxy sign-ins, prevents instructional classroom downtime, and provides instant audit ledgers.

The pipeline is built on five pillars:

1. **Multi-Scale Facial Localization** — Real-time detection using Viola–Jones Haar Cascades, accelerated through *O(1)* integral image summations.
2. **Ambient Illumination Invariance** — Contrast Limited Adaptive Histogram Equalization (CLAHE) over localized 8×8 grid tiles to neutralize shadows and lighting fluctuations.
3. **Biometric Identity Classification** — Circular Local Binary Patterns Histograms (LBPH) with Chi-Square divergence scoring for robust identity matching.
4. **Relational Attendance Persistence** — ACID-compliant SQLite storage with a built-in 10-second temporal cooldown to suppress duplicate marks and buddy-punching.
5. **Dual Operational Modes** — A headless **CLI** (`cli.py`) for automated grading and CI, and a glassmorphic **Streamlit Web Studio** (`app.py`) with live FPS HUD and one-click CSV exports.

---

## ✨ Features

- **Contactless Biometric Verification** — Detection, CLAHE normalization, and LBPH recognition with bounded confidence scoring, all in real time.
- **Temporal Deduplication Guard** — Configurable cooldown window (default: 10 s) prevents rapid re-logging of the same subject.
- **Headless Terminal Diagnostics** — Fully executable without a browser (`python cli.py --demo`), ideal for automated grading.
- **Zero-Camera Verification Mode** — Animated synthetic face synthesizer lets graders evaluate the entire pipeline without a webcam.
- **Batch Sample Enrollment** — Drag-and-drop 10+ photos at once (`.jpg`, `.jpeg`, `.png`, `.webp`, `.jfif`, `.avif`).
- **Comprehensive Audit Ledger** — Searchable, filterable attendance tables with instant CSV export.
- **Automated Verification** — 10-test unit suite with a 100% pass rate (`python run_tests.py`).

---

## ⚙️ How It Works

```text
Camera / Synthetic Frame
        │
        ▼
Viola–Jones Haar Cascade  ──►  Face Detected?
        │                          │
        ▼                          ▼
Crop Face ROI (200×200)     Standby HUD / Unverified
        │
        ▼
Grayscale + CLAHE (8×8 tiles)
        │
        ▼
LBPH Extraction + Chi-Square Match
        │
        ▼
Confidence ≥ Threshold?  ──►  10 s Cooldown Check
        │                          │
        ▼                          ▼
SQLite Attendance Log  ──►  Telemetry HUD + CSV Export
```

For full architecture diagrams, mathematical formulations, and design rationale, see [PROJECT_REPORT.md](PROJECT_REPORT.md).

---

## 🛠️ Tech Stack

| Layer | Technology | Role |
|---|---|---|
| Core Runtime | Python 3.10 – 3.13 | Application logic and algorithmic execution |
| Computer Vision | OpenCV (`cv2`) 5.0+ | Haar cascade detector, CLAHE normalizer, LBPH recognizer |
| Scientific Computing | NumPy | Matrix operations and array slicing |
| Persistence | SQLite3 | ACID transactions with temporal deduplication |
| Web Interface | Streamlit | High-contrast dashboard with live HUD |
| Tabular Analytics | Pandas | Dataframe transforms and CSV exports |
| Testing & CLI | `unittest`, `argparse` | Headless execution and unit test suites |

---

## 📂 Project Structure

```text
CV/
├── src/
│   ├── config.py             # Paths, hyperparameters, and thresholds
│   ├── database.py           # SQLite persistence layer
│   ├── face_engine.py        # Viola–Jones detector, CLAHE, LBPH classifier
│   └── utils.py              # HUD overlays, FPS tracker, synthetic frame generator
├── tests/
│   ├── test_database.py      # SQLite CRUD, cooldown, analytics (5 tests)
│   └── test_face_engine.py   # Detection, CLAHE, LBPH training (5 tests)
├── data/
│   ├── faces/                # Enrolled student face samples
│   ├── models/               # Serialized LBPH weights (.yml) and label maps (.json)
│   └── aegisvision.db        # SQLite database
├── cli.py                    # Terminal interface for headless evaluation
├── app.py                    # Streamlit Web Studio
├── run_tests.py              # Unified test runner (10/10 passing)
├── generate_report_html.py   # Compiles PROJECT_REPORT.md into styled HTML
├── PROJECT_REPORT.md         # 15-section academic project report
├── statement.md              # Problem statement and scope
├── requirements.txt          # Pinned dependencies
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer
- Windows, macOS, or Linux

### Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/rudrdevtiwari/aegisvision-biometric-attendance.git
   cd aegisvision-biometric-attendance
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Verify the installation**

   ```bash
   python run_tests.py
   ```

   All 10 tests should pass.

---

## 💻 Usage

AegisVision offers two interfaces.

### Option A — Command-Line Interface (recommended for headless grading)

| Command | Purpose |
|---|---|
| `python cli.py --verify` | Run subsystem health diagnostics |
| `python cli.py --demo --frames 10` | Camera-free synthetic demo with detection + attendance logging |
| `python cli.py --train` | Train the LBPH recognizer on enrolled samples |
| `python cli.py --logs --limit 10` | Inspect the attendance audit ledger |
| `python cli.py --stats` | Display aggregate attendance analytics |
| `python cli.py --help` | Show full CLI documentation |

### Option B — Streamlit Web Studio

```bash
streamlit run app.py
```

Then open [`http://localhost:8501`](http://localhost:8501) in your browser. The web console provides live biometric streaming, candidate enrollment, the audit ledger, and institutional analytics.

---

## 🧪 Testing

Run the complete verification suite:

```bash
python run_tests.py
```

The suite covers both subsystems:

- **Database** — CRUD operations, cooldown deduplication, log filtering, analytics, soft-delete.
- **Face Engine** — Preprocessing/CLAHE, empty-frame handling, sample saving + training loop, graceful handling of an uninitialized model.

Expected result: **10 / 10 tests passed (100%)**.

---

## 👤 Author

| Author | Registration No. | GitHub |
|---|---|---|
| **Rudr Dev Tiwari** | 24BAI10282 | [@rudrdevtiwari](https://github.com/rudrdevtiwari) |

---

## 📄 License & Credits

Developed for the **VITyarthi — Build Your Own Project** evaluation at **Vellore Institute of Technology (VIT)**.

Key algorithms: Viola & Jones (CVPR 2001), Ahonen et al. (TPAMI 2006), and the [OpenCV](https://opencv.org/) library.
