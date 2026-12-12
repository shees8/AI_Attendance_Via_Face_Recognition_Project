import io
import csv
import base64
from typing import List, Optional
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from app.database import (
    init_db,
    enroll_student,
    load_active_embeddings,
    delete_student,
    record_attendance,
    get_attendance_records,
    update_attendance_status,
    get_conn,
)
from app.recognizer import FaceRecognitionEngine
from app.liveness import LivenessDetector

app = FastAPI(title="Bahria University AI Attendance CCP")

init_db()
engine = FaceRecognitionEngine(tau_high=0.48, tau_low=0.36)
liveness = LivenessDetector(passive_threshold=0.52, ear_blink_threshold=0.21)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


def decode_b64_image(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid image data")
    return img


class EnrollRequest(BaseModel):
    student_id: str
    full_name: str
    consent_signed: bool
    images: List[str]


class RecognizeRequest(BaseModel):
    course_code: str
    liveness_mode: str = "passive"  # "passive", "active", or "both"
    frames: List[str]
    tau_high: Optional[float] = None
    tau_low: Optional[float] = None


class OverrideRequest(BaseModel):
    record_id: int
    new_status: str
    note: str = ""


@app.get("/")
def serve_index():
    return FileResponse("app/static/index.html")


@app.post("/api/enroll")
def api_enroll(req: EnrollRequest):
    if not req.consent_signed:
        raise HTTPException(status_code=400, detail="Informed written consent is required.")
    try:
        bgr_images = [decode_b64_image(b64) for b64 in req.images]
        mean_emb, valid_count = engine.build_enrollment_template(bgr_images)
        enroll_student(
            student_id=req.student_id,
            full_name=req.full_name,
            mean_embedding=mean_emb,
            consent_signed=req.consent_signed,
        )
        return {
            "status": "success",
            "message": f"Enrolled {req.full_name} ({req.student_id}) using {valid_count} sharp frames.",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/recognize")
def api_recognize(req: RecognizeRequest):
    if not req.frames:
        raise HTTPException(status_code=400, detail="No frames received.")

    if req.tau_high is not None:
        engine.tau_high = req.tau_high
    if req.tau_low is not None:
        engine.tau_low = req.tau_low

    bgr_frames = [decode_b64_image(f) for f in req.frames]
    primary_frame = bgr_frames[-1]

    detected_faces = engine.extract_faces(primary_frame)
    if not detected_faces:
        return {"faces": [], "message": "No faces detected in frame."}

    enrolled_db = load_active_embeddings()
    results = []

    # Run active challenge once across burst frames if requested
    active_res = None
    if req.liveness_mode in ("active", "both"):
        active_res = liveness.check_active_challenge(bgr_frames, face_app=engine.app)


    for face in detected_faces:
        passive_res = liveness.check_passive_texture(face["crop"])

        if req.liveness_mode == "passive":
            live_passed = passive_res["passed"]
            live_method = passive_res["method"]
            live_details = passive_res["details"]
        elif req.liveness_mode == "active":
            live_passed = active_res["passed"]
            live_method = active_res["method"]
            live_details = active_res["details"]
        else:
            live_passed = passive_res["passed"] and active_res["passed"]
            live_method = "hybrid_passive+active"
            live_details = f"{passive_res['details']} | {active_res['details']}"

        match = engine.match_embedding(
            query_emb=face["embedding"],
            enrolled_db=enrolled_db,
            is_blurry=face["is_blurry"],
        )

        if not live_passed:
            final_status = "REJECTED_SPOOF"
        else:
            final_status = match["decision"]

        db_res = record_attendance(
            student_id=match["student_id"],
            detected_name=match["name"],
            course_code=req.course_code,
            similarity_score=match["similarity"],
            liveness_passed=live_passed,
            liveness_method=live_method,
            status=final_status,
        )

        results.append(
            {
                "bbox": face["bbox"],
                "student_id": match["student_id"],
                "name": match["name"],
                "similarity": match["similarity"],
                "blur_score": face["blur_score"],
                "latency_ms": face["latency_ms"],
                "liveness_passed": live_passed,
                "liveness_method": live_method,
                "liveness_details": live_details,
                "status": db_res.get("status", final_status),
            }
        )

    return {"faces": results}


@app.get("/api/students")
def api_students():
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT student_id, full_name, enrolled_at, expires_at FROM students ORDER BY enrolled_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.delete("/api/students/{student_id}")
def api_delete_student(student_id: str):
    if not delete_student(student_id):
        raise HTTPException(status_code=404, detail="Student not found.")
    return {"status": "deleted", "student_id": student_id}


@app.get("/api/attendance")
def api_attendance(course_code: Optional[str] = None):
    return get_attendance_records(course_code)


@app.post("/api/attendance/override")
def api_override(req: OverrideRequest):
    update_attendance_status(req.record_id, req.new_status, req.note)
    return {"status": "updated"}


@app.get("/api/export/csv")
def api_export_csv(course_code: Optional[str] = None):
    records = get_attendance_records(course_code)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        ["ID", "Student ID", "Name", "Course", "Timestamp", "Similarity", "Liveness Passed", "Method", "Status", "Notes"]
    )
    for r in records:
        writer.writerow(
            [
                r["id"],
                r["student_id"] or "N/A",
                r["detected_name"],
                r["course_code"],
                r["timestamp"],
                r["similarity_score"],
                bool(r["liveness_passed"]),
                r["liveness_method"],
                r["status"],
                r["notes"],
            ]
        )
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=bahria_ai_attendance.csv"},
    )
