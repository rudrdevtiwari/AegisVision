# Problem Statement & System Scope: AegisVision

**Academic Program**: VITyarthi - Build Your Own Project (Flipped Course Evaluation)  
**Curriculum Domain**: Computer Vision (CV) - CSE / ECE  
**Project Title**: AegisVision - Autonomous Facial Biometrics & Academic Attendance Intelligence Suite  
**Student Name**: Rudr Dev Tiwari  
**Registration Number**: 24BAI10282  
**Institution**: Vellore Institute of Technology (VIT)  

---

## 1. Problem Formulation & Operational Context
The preservation of verifiably accurate, tamper-resistant attendance documentation remains a critical regulatory requirement across higher education institutions. Historic paradigms—principally paper-based signature rosters, oral nominal call-outs, and physical fingerprint hardware sensors—introduce pervasive administrative bottlenecks:
- **Fraudulent Proxy Sign-ins & Impersonation**: Traditional physical rosters and proximity smart cards are susceptible to unauthorized peer marking, undermining institutional academic integrity.
- **Instructional Disruption & Lecture Latency**: Manually recording roll-calls in cohorts exceeding 60 to 100 students squanders 10% to 15% of active classroom pedagogy time.
- **Contact Pathogen Transmission & Hardware Hygiene**: Shared physical fingerprint scanners raise hygiene concerns in high-density educational facilities and suffer mechanical wear over extended deployment cycles.
- **Clerical Inefficiencies & Record Auditing Latency**: Decentralized manual logs impede immediate institutional oversight, delay compliance audit reporting, and are vulnerable to physical deterioration or transcription errors.

To address these vulnerabilities, there is an imperative need for an autonomous, touchless Computer Vision pipeline that synthesizes high-velocity multi-scale facial localization, localized illumination invariance, and robust texture-based biometric classification with transactional relational integrity.

---

## 2. Project Boundary & Scope Definition
**AegisVision** formalizes the architectural design, mathematical modeling, algorithmic implementation, unit test verification, and dual-interface deployment (Terminal CLI & Streamlit Web Studio) of an autonomous biometric attendance engine:

- **Primary In-Scope Deliverables**:
  - Multi-scale real-time facial localization employing Viola-Jones Haar Feature-based Cascades evaluated via constant-time $O(1)$ integral images.
  - Illumination normalization utilizing localized Contrast Limited Adaptive Histogram Equalization (CLAHE) over $8 \times 8$ pixel tiles, mitigating non-uniform ambient classroom illumination.
  - Biometric facial feature extraction, circular texture descriptor pooling, and Chi-Square statistical distance scoring via Local Binary Patterns Histograms (LBPH).
  - ACID-compliant transactional persistence using SQLite with an integrated temporal cooldown guard (10-second deduplication threshold) to prevent redundant multiple marks and buddy-marking attempts.
  - Dual Operational Endpoints:
    1. **Headless Terminal Interface (`cli.py`)**: Designed for autonomous grading, server pipelines, continuous integration, and synthetic simulation benchmarks.
    2. **Streamlit Web Studio (`app.py`)**: Glassmorphic web dashboard with live video canvas, telemetry HUD, candidate enrollment forms, batch image ingestors, and one-click CSV audit ledger generation.
  - Camera-free synthetic facial frame synthesis enabling self-contained evaluation in zero-webcam grading sandboxes.
  - Comprehensive unit test suite with 100% automated pass verification (`run_tests.py`).

- **Out-of-Scope (Prospective Future Enhancements)**:
  - Multi-camera distributed spatial synchronization across wide-area Kubernetes clusters.
  - Physical edge microcontroller integration with physical turnstile relays and electromagnetic door strikes.

---

## 3. Beneficiary Personas & Target End-Users
1. **Instructional Faculty & Course Instructors**: Rapidly capture tamper-proof, proxy-free classroom attendance without pedagogical disruption, instantly generating exportable CSV audit records.
2. **Students & Academic Candidates**: Benefit from contactless, instantaneous biometric verification with high confidence scoring, avoiding physical queuing bottlenecks.
3. **Academic Leadership & Department Administrators**: Continuously inspect attendance trends, monitor longitudinal student presence patterns, and maintain unified compliance registries.
4. **Automated Grading Systems & Evaluators**: Execute complete headless system diagnostics, unit tests, and synthetic video inference benchmarks via standard terminal calls.

---

## 4. Architectural Module Breakdown
1. **Module 1 - Real-Time Facial Localization & Illumination Normalization**:
   - Multi-scale Viola-Jones Haar Cascade detection applying AdaBoost boosted classifiers.
   - Contrast Limited Adaptive Histogram Equalization (CLAHE) over localized $8 \times 8$ grid tiles for ambient lighting invariance.
   - Standardized $200 \times 200$ dimensional spatial alignment and cropping.

2. **Module 2 - Candidate Biometric Enrollment & LBPH Classification**:
   - Multi-view facial crop ingestion supporting standard and progressive web formats (`.jpg`, `.jpeg`, `.png`, `.webp`, `.jfif`, `.avif`).
   - Circular Local Binary Pattern (LBP) texture mapping and spatial histogram concatanation.
   - Statistical Chi-Square divergence metric computation with normalized confidence percentage scaling.
   - Persistent XML model weight serialization (`lbph_face_model.yml`) and dynamic JSON label map bindings.

3. **Module 3 - Relational Attendance Persistence & Deduplication Guard**:
   - Atomic SQLite transactions storing candidate identifier, student name, ISO timestamp, calendar date, clock time, and recognition confidence.
   - Dynamic temporal cooldown guard (configurable 10-second window) suppressing redundant verification hits.
   - Soft-delete administrative maintenance and candidate registry CRUD endpoints.

4. **Module 4 - Dual-Interface Visual Telemetry & Audit Reporting**:
   - Full-featured Command-Line Interface (`cli.py`) supporting `--verify`, `--demo`, `--train`, `--logs`, and `--stats`.
   - Modern Streamlit Web Studio (`app.py`) with Emerald/Teal high-contrast styling, real-time FPS HUD overlays, interactive charts, and CSV audit downloads.
