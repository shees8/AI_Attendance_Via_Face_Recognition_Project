from typing import List, Dict
import cv2
import numpy as np
from skimage.feature import local_binary_pattern


class LivenessDetector:
    def __init__(self, passive_threshold: float = 0.52, ear_blink_threshold: float = 0.21):
        self.passive_threshold = passive_threshold
        self.ear_blink_threshold = ear_blink_threshold

        # InsightFace 106-landmark indices for Left & Right Eyes and Nose Tip
        self.LEFT_EYE = [35, 41, 42, 39, 37, 36]
        self.RIGHT_EYE = [89, 95, 96, 93, 91, 90]
        self.NOSE_TIP = 86

    def check_passive_texture(self, face_crop: np.ndarray) -> Dict:
        """
        Strategy 1: Single-frame Passive Anti-Spoofing (LBP + 2D FFT + Glare).
        Detects screen moiré patterns, pixel grids, and printed paper flatness.
        """
        if face_crop is None or face_crop.size == 0:
            return {"passed": False, "score": 0.0, "method": "passive_lbp_fft", "details": "Empty crop"}

        resized = cv2.resize(face_crop, (128, 128))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

        # 1. Uniform LBP texture richness
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), density=True)
        lbp_entropy = float(-np.sum(hist * np.log2(hist + 1e-8)) / 3.32)

        # 2. 2D FFT high-frequency moiré / screen pixel artifact ratio
        f = np.fft.fft2(gray.astype(np.float32))
        fshift = np.fft.fftshift(f)
        mag = np.log1p(np.abs(fshift))
        cy, cx = 64, 64
        center_energy = np.mean(mag[cy - 16 : cy + 16, cx - 16 : cx + 16])
        total_energy = np.mean(mag) + 1e-8
        hf_ratio = float(1.0 - (center_energy / (total_energy * 2.2)))
        hf_ratio = np.clip(hf_ratio, 0.0, 1.0)

        # 3. Screen/glossy paper specular reflection penalty
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        glare_ratio = float(np.mean((hsv[:, :, 2] > 242) & (hsv[:, :, 1] < 25)))

        # Composite liveness score (higher = more likely genuine live skin)
        live_score = float(np.clip(0.55 * lbp_entropy + 0.45 * (1.0 - hf_ratio) - 0.8 * glare_ratio, 0.0, 1.0))
        passed = live_score >= self.passive_threshold

        return {
            "passed": passed,
            "score": round(live_score, 4),
            "method": "passive_lbp_fft",
            "details": f"LBP={lbp_entropy:.2f}, HF={hf_ratio:.2f}, Glare={glare_ratio:.2f}",
        }

    @staticmethod
    def _eye_aspect_ratio(pts_106: np.ndarray, eye_indices: List[int]) -> float:
        pts = pts_106[eye_indices]
        v1 = np.linalg.norm(pts[1] - pts[5])
        v2 = np.linalg.norm(pts[2] - pts[4])
        horiz = np.linalg.norm(pts[0] - pts[3]) + 1e-8
        return float((v1 + v2) / (2.0 * horiz))

    def check_active_challenge(self, frames_bgr: List[np.ndarray], face_app=None) -> Dict:
        """
        Strategy 2: Multi-frame Active Challenge-Response (Blink OR Head-Yaw Turn).
        Uses InsightFace 106-point landmarks across burst frames to block static photos/screens.
        """
        if len(frames_bgr) < 3 or face_app is None:
            return {
                "passed": False,
                "score": 0.0,
                "method": "active_blink_yaw",
                "details": "Need >= 3 sequential frames",
            }

        ears = []
        nose_ratios = []

        for frame in frames_bgr:
            faces = face_app.get(frame)
            if not faces:
                continue
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            lm = getattr(face, "landmark_2d_106", None)
            if lm is None:
                continue

            left_ear = self._eye_aspect_ratio(lm, self.LEFT_EYE)
            right_ear = self._eye_aspect_ratio(lm, self.RIGHT_EYE)
            ears.append((left_ear + right_ear) / 2.0)

            # Normalized nose tip X position relative to bounding box width
            x1, _, x2, _ = face.bbox
            nose_x_norm = (lm[self.NOSE_TIP][0] - x1) / max(float(x2 - x1), 1.0)
            nose_ratios.append(nose_x_norm)

        if len(ears) < 3:
            return {
                "passed": False,
                "score": 0.0,
                "method": "active_blink_yaw",
                "details": "Face landmarks lost during challenge",
            }

        min_ear = min(ears)
        max_ear = max(ears)
        blink_detected = (min_ear < self.ear_blink_threshold) and ((max_ear - min_ear) > 0.04)

        yaw_shift = max(nose_ratios) - min(nose_ratios)
        head_turn_detected = yaw_shift > 0.08

        passed = blink_detected or head_turn_detected
        score = min(1.0, max((max_ear - min_ear) * 8.0, yaw_shift * 8.0))

        return {
            "passed": passed,
            "score": round(float(score), 4),
            "method": "active_blink_yaw",
            "details": f"Blink={blink_detected} (minEAR={min_ear:.2f}), HeadTurn={head_turn_detected} (shift={yaw_shift:.3f})",
        }
