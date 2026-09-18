# PROJECT REPORT

---

## 1. Cover Page

**Course Code & Name**: CSE / ECE - Computer Vision (CV)
**Evaluation Scheme**: VITyarthi - Build Your Own Project (Flipped Course Evaluation)
**Project Title**: AegisVision - Autonomous Facial Biometrics & Academic Attendance Intelligence Suite
**Student Name**: Rudr Dev Tiwari
**Registration Number**: 24BAI10282
**Submission Date**: September 2026
**Academic Institution**: Vellore Institute of Technology (VIT)

---

## 2. Executive Summary & Introduction

Computer Vision (CV) is a core frontier of modern applied artificial intelligence, giving machines the ability to ingest, transform, and interpret rich visual information from digital imagery and real-time video. In large academic institutions, maintaining tamper-resistant, verifiable student attendance records is an operational imperative.

Traditional approaches — manual paper rolls, verbal roll-calls, and shared physical biometric pads — suffer from proxy sign-ins, lecture disruption, and hygiene concerns. **AegisVision** addresses these challenges through an autonomous, contactless Computer Vision pipeline integrating:

1. **Multi-Scale Facial Localization** — Viola–Jones Haar Feature-based Cascades, accelerated through *O(1)* integral image summations.
2. **Ambient Illumination Invariance** — Contrast Limited Adaptive Histogram Equalization (CLAHE) over localized 8×8 grid tiles to neutralize shadows and lighting fluctuations.
3. **Biometric Identity Classification** — Circular Local Binary Patterns Histograms (LBPH) with Chi-Square divergence scoring for robust identity matching.
4. **Relational Attendance Persistence** — ACID-compliant SQLite storage with a built-in 10-second temporal cooldown to suppress duplicate marks and buddy-punching.
5. **Dual Operational Modes** — A headless CLI (`cli.py`) for automated grading and CI, and a glassmorphic **Streamlit Web Studio** (`app.py`) with live FPS HUD and one-click CSV exports.

---

## 3. Problem Formulation & Operational Bottlenecks

Conventional classroom attendance workflows exhibit critical administrative limitations:

- **Impersonation & Proxy Sign-ins** — Manual signature ledgers and shared ID badges are easily compromised through peer marking, undermining academic integrity.
- **Instructional Disruption & Lecture Latency** — Oral roll-calls in lecture halls of 60 to 100+ students expend 10–15% of active instructional time.
- **Hardware Contact & Hygiene Risks** — Physical fingerprint surfaces raise hygiene concerns in dense campus settings and degrade over deployment cycles.
- **Clerical Inefficiencies & Audit Latency** — Paper documents and unlinked spreadsheets are prone to misplacement and provide no real-time compliance oversight.

**AegisVision** resolves these bottlenecks with an autonomous, touchless, real-time architecture delivering sub-second face detection, illumination-robust identity matching, and atomic database persistence.

---

## 4. Functional Requirements Specification

The system implements four core decoupled functional modules:

1. **Facial Localization & Illumination Normalization (Module 1)**
   - Real-time multi-scale facial bounding box detection via Viola–Jones Haar Cascades.
   - Illumination normalization using localized CLAHE over 8×8 tiles.
   - Standardized 200×200 spatial alignment with bicubic interpolation.

2. **Candidate Biometric Enrollment & LBPH Classification (Module 2)**
   - Multi-angle facial capture enrollment across formats (`.jpg`, `.jpeg`, `.png`, `.webp`, `.jfif`, `.avif`).
   - Circular LBP micro-texture descriptor calculation.
   - Chi-Square divergence prediction with bounded normalized confidence (0–100%).
   - Serialized model persistence (`lbph_face_model.yml`) with dynamic JSON label mappings.

3. **Transactional Attendance Logging & Deduplication Guard (Module 3)**
   - Atomic SQLite persistence of candidate identity, timestamp, date, time, and confidence.
   - Configurable temporal cooldown guard (default: 10 s) suppressing duplicate entries.
   - Soft-delete candidate lifecycle management and CRUD endpoints.

4. **Visual Telemetry & Dual Operational Interfaces (Module 4)**
   - Headless Terminal Interface (`cli.py`) supporting `--verify`, `--demo`, `--train`, `--logs`, and `--stats`.
   - Streamlit Web Studio (`app.py`) with live FPS HUD overlays, corner-accented detection boxes, and instant CSV export.

---

## 5. Non-Functional Engineering Benchmarks

1. **Throughput & Frame Rate** — Sustains real-time processing at **≥25 FPS** on commodity CPUs without GPU acceleration.
2. **Usability & Presentation** — High-contrast, glassmorphic UI in Emerald Green & Vivid Teal with instant visual feedback.
3. **Robustness & Illumination Invariance** — Resilient to non-uniform classroom lighting via localized CLAHE; includes synthetic frame generation for camera-free grading.
4. **Architectural Modularity** — Structured on Object-Oriented Programming (OOP) principles across decoupled modules.
5. **Relational Data Integrity** — SQLite with transactional commits, indexed queries, and cooldown constraints preventing corrupt or redundant records.

---

## 6. System Architecture Topology

```mermaid
graph TD
    A[Camera Stream / Ingested Video Frame] --> B[Frame Capture & Resolution Normalization]
    B --> C[Viola-Jones Haar Cascade Localization]
    C --> D{Candidate Face Detected?}
    D -->|No| E[Scan for Candidate / Render Standby HUD]
    D -->|Yes| F[Crop Face Region of Interest ROI]
    F --> G[Grayscale Conversion & Localized CLAHE Equalization]
    G --> H[LBPH Micro-Texture Extraction & Chi-Square Classification]
    H --> I{Confidence >= Threshold?}
    I -->|Yes| J[Fetch Candidate Record from SQLite Registry]
    I -->|No| K[Annotate as Unverified Candidate]
    J --> L{Evaluate 10s Cooldown Guard}
    L -->|Cooldown Active| M[Suppress Duplicate Attendance Hit]
    L -->|Cooldown Clear| N[Commit Transactional Attendance Entry to SQLite]
    N --> O[Update Real-Time Telemetry HUD & Canvas]
    M --> O
    K --> O
    O --> P[CSV Audit Ledger Export & Institutional Analytics]
```

---

## 7. Formal Design Diagrams

### 7.1 Use Case Diagram

```mermaid
flowchart LR
    Student((Student / Candidate))
    Faculty((Faculty / Course Instructor))
    AegisCore[AegisVision Core Architecture]

    Student --> UC1[Present Face to Video Stream]

    Faculty --> UC2[Register Candidate Profile]
    Faculty --> UC3[Upload Batch Training Photos]
    Faculty --> UC4[Compile LBPH Recognizer Model]
    Faculty --> UC5[Monitor Live Stream & Telemetry HUD]
    Faculty --> UC6[Export Attendance Audit Ledger CSV]
    Faculty --> UC7[Inspect Longitudinal Analytics Trends]

    UC1 --> AegisCore
    UC2 --> AegisCore
    UC3 --> AegisCore
    UC4 --> AegisCore
    UC5 --> AegisCore
    UC6 --> AegisCore
    UC7 --> AegisCore
```

### 7.2 System Workflow Pipeline

```mermaid
flowchart TD
    Boot([System Launch]) --> InitCore[(Initialize SQLite Database & Face Engine)]
    InitCore --> SourceSelect{Select Video Channel}
    SourceSelect -->|Webcam| LiveCam[OpenCV VideoCapture Device 0]
    SourceSelect -->|Synthetic| SynthFeed[Synthesize Animated Test Frame]
    SourceSelect -->|Static File| FileDecode[Decode Uploaded Still Image]

    LiveCam --> PipelineExec[Execute Vision Processing Pipeline]
    SynthFeed --> PipelineExec
    FileDecode --> PipelineExec

    PipelineExec --> DetectHaar[Viola-Jones Multi-Scale Face Detection]
    DetectHaar --> CropROI[Crop Canonical Face ROI 200x200]
    CropROI --> ApplyCLAHE[Apply 8x8 Localized CLAHE Equalization]
    ApplyCLAHE --> LBPHPredict[Execute LBPH Chi-Square Classification]

    LBPHPredict --> MatchCheck{Identity Validated?}
    MatchCheck -->|Yes| CheckCooldown{Logged Within Last 10s?}
    MatchCheck -->|No| RenderUnregistered[Draw Red Bounding Box: Unverified]

    CheckCooldown -->|No| CommitRecord[Insert Timestamped Attendance Record in DB]
    CheckCooldown -->|Yes| SkipRecord[Suppress Redundant Verification Event]

    CommitRecord --> RenderVerified[Draw Emerald Box with Student Name & Conf %]
    SkipRecord --> RenderVerified
    RenderUnregistered --> CompositeHUD[Composite Telemetry HUD & Smooth FPS]
    RenderVerified --> CompositeHUD
    CompositeHUD --> WebDisplay[Render Frame on Streamlit / Output CLI]
```

### 7.3 Transactional Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Candidate as Student Candidate
    participant UI as Streamlit Web Studio
    participant FE as FaceEngine
    participant DB as SQLite Database

    Candidate->>UI: Appears Before Video Stream
    UI->>FE: detect_faces(frame)
    FE-->>UI: Bounding Box Coordinates [x, y, w, h]
    UI->>FE: predict(face_crop)
    FE->>FE: Grayscale Conversion & CLAHE Equalization
    FE->>FE: Extract LBP Histograms & Chi-Square Distance
    FE-->>UI: (user_id="STU_101", confidence=95.4%, authenticated=True)
    UI->>DB: log_attendance("STU_101", "Rudr Dev Tiwari", 95.4)
    DB->>DB: Check Cooldown Window (10 seconds)
    DB-->>UI: Success (Attendance Recorded at 10:15:30)
    UI-->>Candidate: Emerald Bounding Box & "Attendance Marked" Confirmation
```

### 7.4 Class / Component Diagram

```mermaid
classDiagram
    class DatabaseManager {
        +str db_path
        +_get_connection()
        +init_db()
        +add_user(user_id, name, roll_no, department) bool
        +get_all_users() List
        +get_user_by_id(user_id) Dict
        +delete_user(user_id) bool
        +log_attendance(user_id, name, confidence, cooldown) Tuple
        +get_attendance_logs(date, user_id) List
        +get_attendance_stats() Dict
    }

    class FaceEngine {
        +CascadeClassifier detector
        +CLAHE clahe
        +LBPHFaceRecognizer recognizer
        +detect_faces(frame) List
        +preprocess_face(face_crop) ndarray
        +save_face_sample(user_id, face_crop) int
        +train() Tuple
        +load_model() bool
        +predict(face_crop) Tuple
    }

    class FPSCounter {
        +float last_timestamp
        +float smoothed_fps
        +update() float
    }

    class StreamlitApp {
        +render_real_time_stream()
        +render_candidate_enrollment()
        +render_audit_ledger()
        +render_institutional_analytics()
    }

    StreamlitApp --> DatabaseManager
    StreamlitApp --> FaceEngine
    StreamlitApp --> FPSCounter
```

### 7.5 Database Entity-Relationship (ER) Schema

```mermaid
erDiagram
    USERS ||--o{ ATTENDANCE_LOGS : "logs verification events"
    USERS {
        string user_id PK
        string name
        string roll_no UK
        string department
        timestamp created_at
        int sample_count
        int is_active
    }
    ATTENDANCE_LOGS {
        int id PK
        string user_id FK
        string user_name
        timestamp timestamp
        string date
        string time
        real confidence
        string status
    }
```

---

## 8. Algorithmic Design Rationale

1. **Why Viola–Jones Haar Cascades for Localization?**
   - *Rationale*: Integral images allow any rectangular region sum to be computed in constant *O(1)* time regardless of scale. An AdaBoost cascade of weak classifiers enables high recall at 30+ FPS on commodity CPU hardware without GPU acceleration.

2. **Why Contrast Limited Adaptive Histogram Equalization (CLAHE)?**
   - *Rationale*: Global histogram equalization amplifies noise in predominantly dark or light facial patches. CLAHE partitions images into localized 8×8 tiles, equalizing local contrast while clipping enhancement (clipLimit=2.0) to preserve subtle facial textures under variable illumination.

3. **Why Local Binary Patterns Histograms (LBPH) for Biometric Scoring?**
   - *Rationale*: Unlike global linear projection techniques (e.g., Eigenfaces/PCA) that degrade under shadow artifacts, LBPH measures localized circular micro-textures by thresholding neighbor pixels against the central pixel. It performs accurately with limited training samples (5–10 images per candidate), trains in sub-second time, and runs on lightweight hardware.

4. **Why SQLite for Persistence?**
   - *Rationale*: SQLite is an embedded, zero-configuration, serverless relational engine supporting ACID transactions. It eliminates external database installation requirements while enforcing primary keys, foreign keys, and temporal cooldown constraints.

---

## 9. Mathematical Formulations

### 9.1 Viola–Jones Integral Image Computation

Haar features are computed using integral image representations where the value at coordinate $(x, y)$ equals the sum of all pixels above and to the left:

$$\text{ii}(x, y) = \sum_{x' \le x, y' \le y} i(x', y')$$

Any rectangular pixel area $R$ with vertices $A, B, C, D$ is evaluated in constant *O(1)* operations:

$$\text{Sum}(R) = \text{ii}(D) + \text{ii}(A) - \text{ii}(B) - \text{ii}(C)$$

### 9.2 Circular Local Binary Patterns (LBP) Formulation

For a center pixel $p_c$ at coordinate $(x_c, y_c)$ with intensity $i_c$, surrounded by $P$ equidistant circular neighbors at radius $R$:

$$\text{LBP}_{P, R} = \sum_{p=0}^{P-1} s(i_p - i_c) 2^p \quad \text{where} \quad s(x) = \begin{cases} 1 & x \ge 0 \\ 0 & x < 0 \end{cases}$$

The LBP descriptor matrix is segmented into an 8×8 grid of local cells, computing spatial histograms $H$. Classification compares probe histogram $H_1$ with reference histogram $H_2$ using Chi-Square divergence:

$$\chi^2(H_1, H_2) = \frac{1}{2} \sum_{i} \frac{(H_1(i) - H_2(i))^2}{H_1(i) + H_2(i)}$$

---

## 10. Operational Interfaces (CLI & Web Console)

### 10.1 Command-Line Interface (`cli.py`)

| Command | Purpose |
|---|---|
| `python cli.py --verify` | Automated self-diagnostics across database and vision subsystems |
| `python cli.py --demo --frames 10` | Camera-free synthetic face detection and attendance logging |
| `python cli.py --train` | Train the LBPH recognizer on enrolled face samples |
| `python cli.py --logs --limit 10` | Output the attendance audit ledger to stdout |
| `python cli.py --stats` | Display aggregate attendance analytics and check-in volumes |

### 10.2 Streamlit Web Studio (`app.py`)

Modern interactive web dashboard featuring Emerald Green & Vivid Teal styling:

1. **Real-Time Biometric Stream** — Live video canvas with smoothed FPS HUD, corner-accented bounding boxes, and instant attendance notifications.
2. **Candidate Biometric Enrollment** — Student profile registration with batch image ingestion and one-click model compilation.
3. **Attendance Audit Ledger** — Filterable tabular ledger with one-click CSV export.
4. **Institutional Analytics** — High-level KPI metric cards and daily verification volume charts.
5. **Project Architecture & Rubric** — Academic rubric and architectural reference documentation.

---

## 11. Automated Testing & Verification Suite

A 10-test unit suite implemented with Python's `unittest` framework verifies algorithmic correctness and relational integrity:

| Test Module | Test Case Routine | Verification Objective | Result |
|---|---|---|---|
| `test_database.py` | `test_user_registration_and_retrieval` | Student profile insertion and attribute retrieval | **PASS** |
| `test_database.py` | `test_attendance_logging_and_cooldown` | Attendance insertion and cooldown deduplication rejection | **PASS** |
| `test_database.py` | `test_attendance_query_and_filtering` | Log queries with candidate user_id filtering | **PASS** |
| `test_database.py` | `test_analytics_statistics` | Aggregate metrics, attendance tally, and absence counts | **PASS** |
| `test_database.py` | `test_delete_user_soft_delete` | Soft-delete removes candidate from active queries | **PASS** |
| `test_face_engine.py` | `test_preprocess_face` | Grayscale conversion, CLAHE equalization, and standardization | **PASS** |
| `test_face_engine.py` | `test_preprocess_face_already_grayscale` | 2D single-channel grayscale input handled properly | **PASS** |
| `test_face_engine.py` | `test_detect_faces_empty_frame` | Detector handles empty or blank frames without exception | **PASS** |
| `test_face_engine.py` | `test_sample_saving_and_training_pipeline` | Sample enrollment and LBPH model compilation loop | **PASS** |
| `test_face_engine.py` | `test_predict_uninitialized_model` | Scoring on uninitialized model returns None gracefully | **PASS** |

**Summary Evaluation**: **10 / 10 Tests Passed** (0 Failures, 0 Errors) in 0.60 seconds (Score: 100%).

---

## 12. Engineering Challenges & Mitigations

1. **Fluctuating Classroom Illumination**
   - *Challenge*: Natural light variations shifted Chi-Square feature distances.
   - *Mitigation*: Localized CLAHE contrast enhancement on 8×8 grid tiles prior to classification, stabilizing histograms across lighting changes.

2. **Redundant High-Speed Frame Detections**
   - *Challenge*: 30+ FPS processing caused duplicate attendance entries within seconds for a single candidate.
   - *Mitigation*: Database-level temporal cooldown constraint (10 seconds) suppressing redundant check-in attempts.

3. **Camera-Free Automated Grading**
   - *Challenge*: Evaluators without webcam hardware could not verify the pipeline in action.
   - *Mitigation*: Animated synthetic face synthesizer generating realistic geometric facial frames for zero-camera evaluation.

---

## 13. Academic Learnings & Insights

- Acquired practical expertise in foundational Computer Vision algorithms (integral images, AdaBoost Haar cascades, spatial histograms).
- Understood the importance of image preprocessing (CLAHE normalization, spatial standardization) in building robust biometric systems.
- Gained full-stack AI engineering experience: uniting classical vision inference with relational database transactions and interactive web interfaces.

---

## 14. Prospective Future Enhancements

- **Liveness Verification** — Eye-blink analysis and texture variance checks to defend against printed photo attacks.
- **Deep Metric Learning** — Lightweight MobileNet or ArcFace embeddings for large-scale multi-class recognition.
- **Edge Deployment** — Containerize the pipeline with Docker for Raspberry Pi or NVIDIA Jetson kiosks.

---

## 15. Scholarly References

1. Viola, P., & Jones, M. (2001). *Rapid object detection using a boosted cascade of simple features*. IEEE Computer Vision and Pattern Recognition (CVPR).
2. Ahonen, T., Hadid, A., & Pietikäinen, M. (2006). *Face description with local binary patterns: Application to face recognition*. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI).
3. Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools.
4. Streamlit Open-Source Framework: *The fastest way to build and share data apps*, https://docs.streamlit.io/.
