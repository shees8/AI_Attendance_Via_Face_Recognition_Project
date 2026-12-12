# FaceGuard AI — Automated Classroom Attendance & Anti-Spoofing System

**Institution:** Department of Computer Science, Bahria University, Lahore Campus\
**Course:** Artificial Intelligence (BSCS-5) — Complex Computing Problem (CCP)\
**Assessment Mapping:** CLO-3 (*Appraise real-world problems for machine learning-based solutions*)

---

## 1. Overview

**FaceGuard AI** is a lightweight, CPU-friendly automated attendance and presentation attack detection (anti-spoofing) prototype built for classroom environments. It balances four competing engineering constraints—**Accuracy, Spoofing Resistance, Speed, and Student Privacy**—using a two-tier open-set cosine similarity threshold, dual liveness strategies, and Fernet-encrypted biometric embeddings stored in SQLite.

### Key Features

* **Fast CPU Face Detection & Embeddings:** Powered by InsightFace (`buffalo_sc` / SCRFD-500M + MobileFaceNet), extracting L2-normalized 512-D embeddings in **\~55–65 ms per face** on a standard laptop CPU.
* **Two-Tier Open-Set Matching ($\tau_{\text{low}}, \tau_{\text{high}}$):**
  * $S \ge \tau_{\text{high}}$ (`0.48`): Automatically marks the student **`PRESENT`** (with a 45-minute duplicate lecture cooldown).
  * $\tau_{\text{low}} \le S < \tau_{\text{high}}$ (`0.36 – 0.48`) or blurry frames: Gracefully degrades to **`FLAGGED_REVIEW`** for teacher verification instead of guessing.
  * $S < \tau_{\text{low}}$ (`0.36`): Rejects unregistered persons as **`UNKNOWN`**.
* **Dual Anti-Spoofing (Liveness) Strategies:**
  1. **Passive Single-Frame Analysis (`passive_lbp_fft`):** Combines uniform Local Binary Patterns (LBP) texture entropy, 2D FFT high-frequency moiré detection, YCrCb chrominance variance, and HSV glare checks.
  2. **Active Multi-Frame Challenge-Response (`active_blink_yaw`):** Tracks 106 facial landmarks across a frame burst to verify involuntary eye blinks (Eye Aspect Ratio drop) or horizontal head-yaw movement.
  3. **Hybrid Mode:** Enforces both passive texture cues and active temporal motion.
* **Privacy-by-Design Architecture:**
  * Raw enrollment photographs are discarded immediately in RAM after feature extraction.
  * Stored 512-D embeddings are encrypted at rest via `cryptography.fernet` (AES-128-CBC + HMAC).
  * Enforces a 120-day semester retention expiry, immutable audit logging (`audit_logs`), and one-click student template deletion.
* **Interactive Teacher Dashboard:** Supports live webcam scanning, continuous auto-scan mode, multi-face group photo uploads, manual review overrides, light/dark themes, and one-click CSV export.

---

## 2. Project Structure

```text
AI_Attendance_Via_Face_Recognition_Project/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI server, REST endpoints & CSV export
│   ├── recognizer.py        # SCRFD detection, Laplacian blur filter & MobileFaceNet matching
│   ├── liveness.py          # Strategy A (Passive LBP/FFT/Chroma) & Strategy B (Active Blink/Yaw)
│   ├── database.py          # SQLite schema, Fernet template encryption, cooldowns & audit logs
│   └── static/
│       └── index.html       # Interactive web dashboard (Light/Dark mode, webcam HUD, review queue)
├── evaluation/
│   └── benchmark.py         # Offline evaluation script (FAR, FRR, EER, ROC curve, APCER, BPCER)
├── docs/
│   └── consent_form.md      # Printable informed participant consent form template
├── data/                    # Local runtime SQLite DB & encryption key (excluded from Git)
├── pyproject.toml           # Project metadata & dependencies
├── uv.lock                  # Reproducible dependency lockfile
└── README.md                # Setup, usage & reproduction guide
```

---

## 3. Hardware & Software Requirements

* **Hardware Tested:** Standard laptop CPU (Intel Core i5/i7, 8–16 GB RAM, integrated 720p webcam). No dedicated GPU is required.
* **Software:** Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) package manager.

---

## 4. Installation & Reproduction Steps

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
cd AI_Attendance_Via_Face_Recognition_Project
```

### Step 2: Install Dependencies with `uv`

```bash
uv sync
```

*(On first launch, InsightFace automatically downloads the lightweight `buffalo_sc` ONNX model pack (\~15 MB) to `~/.insightface/models/`.)*

### Step 3: Start the Web Application

```bash
uv run uvicorn app.main:app --reload
```

Open your browser and navigate to **`http://127.0.0.1:8000`**.

---

## 5. Usage Guide

1. **Enroll a Consenting Student:**
   * Click **Start Camera** to activate the webcam.
   * Enter the student's **Roll No** and **Full Name**, confirm that the written consent form (`docs/consent_form.md`) has been signed, and click **Capture 5 Frames & Enroll**.
   * Slightly turn the head during the 5-frame burst to build a multi-pose averaged embedding.
2. **Mark Attendance & Test Spoofing Resistance:**
   * Select the **Course Code** (e.g., `CSC-312-AI`) and choose a **Liveness Mode** (`Passive`, `Active`, or `Hybrid`).
   * Click **Scan & Mark Attendance** (or upload a multi-face photo via **Class Photo**).
   * To demonstrate anti-spoofing, hold up a printed photo or smartphone screen displaying an enrolled student's face—the system blocks the attempt as **`REJECTED_SPOOF`**.
3. **Teacher Review, Data Deletion & CSV Export:**
   * Filter borderline cases under the **Flagged** tab in the **Review & Audit Log** to manually **Approve** or **Reject** detections.
   * Click **Delete** next to any enrolled student to permanently erase their encrypted template.
   * Click **Export CSV** in the top bar to download `bahria_ai_attendance.csv`.

---

## 6. Running Biometric Evaluation (`evaluation/benchmark.py`)

To reproduce the quantitative metrics (FAR, FRR, EER, ROC curve, open-set Precision/Recall/F1, APCER, BPCER, and CPU latency) for the project report, organize your ethically collected test dataset into the following folder layout:

```text
dataset/
├── enrolled/<student_id_name>/*.jpg        # 10+ enrollment photos per student
├── probe_genuine/<student_id_name>/*.jpg   # Realistic classroom/corridor/occlusion test probes
├── probe_impostor/*.jpg                    # 10+ un-enrolled unknown persons
├── spoof_print/*.jpg                       # Printed photo spoofing attempts
└── spoof_screen/*.jpg                      # Phone/tablet screen replay attempts
```

Run the benchmark script:

```bash
uv run python evaluation/benchmark.py
```

Generated outputs are saved to `evaluation/results/roc_curve.png` and `evaluation/results/metrics_summary.json`.

---

## 7. Ethical & Privacy Notice

* **Informed Consent:** Biometric data collection was conducted strictly with written, voluntary consent from participating classmates (`docs/consent_form.md`).
* **Data Protection:** Raw images are never persisted to disk, `data/attendance.db` and `data/secret.key` are excluded from version control via `.gitignore`, and all templates are purged upon completion of course grading.
* **Academic Integrity:** Built on open-source libraries (InsightFace, OpenCV, FastAPI, scikit-learn) with custom open-set thresholding, dual-liveness fusion, encrypted persistence, and evaluation pipelines designed by the group.