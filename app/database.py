import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import numpy as np
from cryptography.fernet import Fernet

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "attendance.db"
KEY_PATH = DATA_DIR / "secret.key"


def _get_cipher() -> Fernet:
    if not KEY_PATH.exists():
        KEY_PATH.write_bytes(Fernet.generate_key())
    return Fernet(KEY_PATH.read_bytes())


cipher = _get_cipher()


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                student_id TEXT PRIMARY KEY,
                full_name TEXT NOT NULL,
                consent_signed INTEGER NOT NULL DEFAULT 1,
                encrypted_embedding BLOB NOT NULL,
                enrolled_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT,
                detected_name TEXT NOT NULL,
                course_code TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                similarity_score REAL NOT NULL,
                liveness_passed INTEGER NOT NULL,
                liveness_method TEXT NOT NULL,
                status TEXT NOT NULL,
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                action TEXT NOT NULL,
                actor TEXT NOT NULL,
                details TEXT NOT NULL
            );
            """
        )


def log_audit(action: str, details: str, actor: str = "system") -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO audit_logs (timestamp, action, actor, details) VALUES (?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), action, actor, details),
        )


def enroll_student(
    student_id: str,
    full_name: str,
    mean_embedding: np.ndarray,
    retention_days: int = 120,
    consent_signed: bool = True,
) -> None:
    if not consent_signed:
        raise ValueError("Written informed consent is mandatory before enrollment.")

    norm_emb = mean_embedding.astype(np.float32)
    norm_emb /= np.linalg.norm(norm_emb) + 1e-8
    encrypted_blob = cipher.encrypt(norm_emb.tobytes())

    now = datetime.now()
    expires = now + timedelta(days=retention_days)

    with get_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO students
            (student_id, full_name, consent_signed, encrypted_embedding, enrolled_at, expires_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                student_id.strip(),
                full_name.strip(),
                1,
                encrypted_blob,
                now.isoformat(timespec="seconds"),
                expires.isoformat(timespec="seconds"),
            ),
        )
    log_audit("ENROLL_STUDENT", f"Enrolled {student_id} ({full_name}); expires {expires.date()}")


def load_active_embeddings() -> List[Tuple[str, str, np.ndarray]]:
    """Decrypts and returns all non-expired enrolled templates."""
    now_iso = datetime.now().isoformat(timespec="seconds")
    records: List[Tuple[str, str, np.ndarray]] = []
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT student_id, full_name, encrypted_embedding FROM students WHERE expires_at > ?",
            (now_iso,),
        ).fetchall()
        for row in rows:
            decrypted_bytes = cipher.decrypt(row["encrypted_embedding"])
            emb = np.frombuffer(decrypted_bytes, dtype=np.float32)
            records.append((row["student_id"], row["full_name"], emb))
    return records


def delete_student(student_id: str, actor: str = "admin") -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM students WHERE student_id = ?", (student_id,))
        deleted = cur.rowcount > 0
    if deleted:
        log_audit("DELETE_BIOMETRIC_DATA", f"Deleted template for {student_id}", actor=actor)
    return deleted


def record_attendance(
    student_id: Optional[str],
    detected_name: str,
    course_code: str,
    similarity_score: float,
    liveness_passed: bool,
    liveness_method: str,
    status: str,
    cooldown_minutes: int = 45,
) -> Dict:
    """Marks attendance while preventing duplicate PRESENT entries within the lecture window."""
    now = datetime.now()
    with get_conn() as conn:
        if status == "PRESENT" and student_id:
            cutoff = (now - timedelta(minutes=cooldown_minutes)).isoformat(timespec="seconds")
            existing = conn.execute(
                """
                SELECT id, timestamp FROM attendance
                WHERE student_id = ? AND course_code = ? AND status = 'PRESENT' AND timestamp >= ?
                """,
                (student_id, course_code, cutoff),
            ).fetchone()
            if existing:
                return {
                    "recorded": False,
                    "reason": f"Already marked PRESENT at {existing['timestamp']}",
                    "status": "DUPLICATE_IGNORED",
                }

        conn.execute(
            """
            INSERT INTO attendance
            (student_id, detected_name, course_code, timestamp, similarity_score, liveness_passed, liveness_method, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                detected_name,
                course_code,
                now.isoformat(timespec="seconds"),
                round(float(similarity_score), 4),
                int(liveness_passed),
                liveness_method,
                status,
            ),
        )

    log_audit("ATTENDANCE_EVENT", f"{status}: {detected_name} ({student_id}) in {course_code}")
    return {"recorded": True, "status": status, "timestamp": now.isoformat(timespec="seconds")}


def get_attendance_records(course_code: Optional[str] = None) -> List[Dict]:
    with get_conn() as conn:
        if course_code:
            rows = conn.execute(
                "SELECT * FROM attendance WHERE course_code = ? ORDER BY timestamp DESC",
                (course_code,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM attendance ORDER BY timestamp DESC").fetchall()
    return [dict(r) for r in rows]


def update_attendance_status(record_id: int, new_status: str, note: str = "", actor: str = "admin") -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE attendance SET status = ?, notes = ? WHERE id = ?",
            (new_status, note, record_id),
        )
    log_audit("ADMIN_OVERRIDE", f"Record #{record_id} set to {new_status} ({note})", actor=actor)
