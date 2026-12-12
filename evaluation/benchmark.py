import os
import time
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_fscore_support

from app.recognizer import FaceRecognitionEngine
from app.liveness import LivenessDetector

DATASET_DIR = Path("dataset")
RESULTS_DIR = Path("evaluation/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_images_from_dir(folder: Path):
    imgs = []
    if not folder.exists():
        return imgs
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for p in sorted(folder.glob(ext)):
            img = cv2.imread(str(p))
            if img is not None:
                imgs.append((p.name, img))
    return imgs


def run_evaluation():
    """
    Expected folder structure inside `dataset/`:
      dataset/
        enrolled/<student_id_name>/*.jpg   (10+ enrollment photos per student)
        probe_genuine/<student_id_name>/*.jpg (test sessions: low light, glasses, angles)
        probe_impostor/*.jpg               (10+ unknown people not enrolled)
        spoof_print/*.jpg                  (printed photo attacks)
        spoof_screen/*.jpg                 (phone screen replay attacks)
        spoof_video/<clip_folder>/*.jpg    (sequential frames of video replay attacks)
    """
    engine = FaceRecognitionEngine()
    liveness = LivenessDetector()

    # 1. Build Enrolled Templates
    gallery = []
    enrolled_root = DATASET_DIR / "enrolled"
    if not enrolled_root.exists():
        print("Create `dataset/` folders first (see docstring in evaluation/benchmark.py).")
        return

    for person_dir in sorted(enrolled_root.iterdir()):
        if not person_dir.is_dir():
            continue
        samples = [img for _, img in load_images_from_dir(person_dir)]
        if len(samples) >= 3:
            emb, _ = engine.build_enrollment_template(samples)
            gallery.append((person_dir.name, person_dir.name, emb))

    print(f"Loaded {len(gallery)} enrolled identities.")

    # 2. Genuine & Impostor Similarity Scores (Open-Set Recognition)
    y_true = []      # 1 = genuine enrolled student, 0 = unknown impostor
    y_scores = []    # max cosine similarity against gallery
    latencies = []
    id_preds = []
    id_targets = []

    genuine_root = DATASET_DIR / "probe_genuine"
    for person_dir in sorted(genuine_root.iterdir()):
        if not person_dir.is_dir():
            continue
        true_id = person_dir.name
        for fname, img in load_images_from_dir(person_dir):
            t0 = time.perf_counter()
            faces = engine.extract_faces(img)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if not faces:
                continue
            match = engine.match_embedding(faces[0]["embedding"], gallery)
            y_true.append(1)
            y_scores.append(match["similarity"])
            id_targets.append(true_id)
            id_preds.append(match["student_id"] if match["decision"] == "PRESENT" else "UNKNOWN")

    for fname, img in load_images_from_dir(DATASET_DIR / "probe_impostor"):
        t0 = time.perf_counter()
        faces = engine.extract_faces(img)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if not faces:
            continue
        match = engine.match_embedding(faces[0]["embedding"], gallery)
        y_true.append(0)
        y_scores.append(match["similarity"])
        id_targets.append("UNKNOWN")
        id_preds.append(match["student_id"] if match["decision"] == "PRESENT" else "UNKNOWN")

    # 3. Compute FAR, FRR, EER & ROC Curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    far = fpr
    frr = 1.0 - tpr
    eer_idx = np.nanargmin(np.abs(far - frr))
    eer = float((far[eer_idx] + frr[eer_idx]) / 2.0)
    eer_thresh = float(thresholds[eer_idx])
    roc_auc = float(auc(fpr, tpr))

    prec, rec, f1, _ = precision_recall_fscore_support(id_targets, id_preds, average="weighted", zero_division=0)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.3f}, EER = {eer*100:.2f}%)")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Accept Rate (FAR)")
    plt.ylabel("True Accept Rate (1 - FRR)")
    plt.title("Open-Set Face Recognition ROC Curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "roc_curve.png", dpi=200)
    plt.close()

    # 4. Liveness Evaluation: APCER & BPCER per Attack Type
    bona_fide_scores = []
    for person_dir in sorted(genuine_root.iterdir()):
        if not person_dir.is_dir():
            continue
        for _, img in load_images_from_dir(person_dir):
            faces = engine.extract_faces(img)
            if faces:
                res = liveness.check_passive_texture(faces[0]["crop"])
                bona_fide_scores.append(res["passed"])

    bpcer = 1.0 - (np.mean(bona_fide_scores) if bona_fide_scores else 0.0)

    spoof_metrics = {}
    for attack_type in ("spoof_print", "spoof_screen"):
        attack_passes = []
        for _, img in load_images_from_dir(DATASET_DIR / attack_type):
            faces = engine.extract_faces(img)
            if faces:
                res = liveness.check_passive_texture(faces[0]["crop"])
                attack_passes.append(res["passed"])  # True = spoof fooled the system
        apcer = float(np.mean(attack_passes)) if attack_passes else 0.0
        spoof_metrics[attack_type] = {"samples": len(attack_passes), "APCER": round(apcer, 4)}

    summary = {
        "EER": round(eer, 4),
        "EER_threshold": round(eer_thresh, 4),
        "ROC_AUC": round(roc_auc, 4),
        "OpenSet_Precision": round(float(prec), 4),
        "OpenSet_Recall": round(float(rec), 4),
        "OpenSet_F1": round(float(f1), 4),
        "Mean_Latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "BPCER_passive": round(float(bpcer), 4),
        "Spoof_Attacks": spoof_metrics,
    }

    (RESULTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_evaluation()
