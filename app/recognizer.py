import time
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np
from insightface.app import FaceAnalysis


class FaceRecognitionEngine:
    def __init__(
        self,
        model_pack: str = "buffalo_sc",
        det_size: Tuple[int, int] = (640, 640),
        tau_high: float = 0.48,
        tau_low: float = 0.36,
        min_blur_score: float = 35.0,
    ):
        self.tau_high = tau_high
        self.tau_low = tau_low
        self.min_blur_score = min_blur_score

        # Runs on CPUExecutionProvider cleanly without GPU requirements
        self.app = FaceAnalysis(name=model_pack, providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=det_size)

    @staticmethod
    def compute_blur_score(face_crop: np.ndarray) -> float:
        if face_crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def extract_faces(self, bgr_image: np.ndarray) -> List[Dict]:
        """Detects all faces in a frame and extracts normalized 512-D embeddings."""
        t0 = time.perf_counter()
        faces = self.app.get(bgr_image)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        h, w = bgr_image.shape[:2]
        results = []
        for face in faces:
            x1, y1, x2, y2 = [int(v) for v in face.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            crop = bgr_image[y1:y2, x1:x2]
            blur_score = self.compute_blur_score(crop)

            emb = face.embedding.astype(np.float32)
            emb /= np.linalg.norm(emb) + 1e-8

            results.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "det_score": float(face.det_score),
                    "blur_score": round(blur_score, 2),
                    "is_blurry": blur_score < self.min_blur_score,
                    "embedding": emb,
                    "crop": crop,
                    "latency_ms": round(elapsed_ms / max(len(faces), 1), 2),
                }
            )
        return results

    def build_enrollment_template(self, images: List[np.ndarray]) -> Tuple[np.ndarray, int]:
        """Averages L2-normalized embeddings across multiple enrollment photos."""
        embeddings = []
        for img in images:
            detected = self.extract_faces(img)
            if not detected:
                continue
            # Pick the largest face in each enrollment frame
            largest = max(
                detected,
                key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]),
            )
            if not largest["is_blurry"]:
                embeddings.append(largest["embedding"])

        if len(embeddings) < 3:
            raise ValueError(
                f"Only {len(embeddings)} sharp face samples extracted. Provide at least 3 clear photos."
            )

        mean_emb = np.mean(np.stack(embeddings, axis=0), axis=0)
        mean_emb /= np.linalg.norm(mean_emb) + 1e-8
        return mean_emb, len(embeddings)

    def match_embedding(
        self,
        query_emb: np.ndarray,
        enrolled_db: List[Tuple[str, str, np.ndarray]],
        is_blurry: bool = False,
    ) -> Dict:
        """Open-set cosine similarity matching with two-tier operating thresholds."""
        if not enrolled_db:
            return {
                "student_id": None,
                "name": "Unknown",
                "similarity": 0.0,
                "decision": "UNKNOWN",
            }

        best_id: Optional[str] = None
        best_name = "Unknown"
        best_sim = -1.0

        for sid, name, ref_emb in enrolled_db:
            sim = float(np.dot(query_emb, ref_emb))
            if sim > best_sim:
                best_sim = sim
                best_id = sid
                best_name = name

        if best_sim >= self.tau_high and not is_blurry:
            decision = "PRESENT"
        elif best_sim >= self.tau_low:
            decision = "FLAGGED_REVIEW"
        else:
            decision = "UNKNOWN"
            best_id = None
            best_name = "Unknown"

        return {
            "student_id": best_id,
            "name": best_name,
            "similarity": round(best_sim, 4),
            "decision": decision,
        }
