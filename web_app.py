import base64
import shutil
import uuid
from datetime import datetime
from math import atan2, degrees, isfinite
from pathlib import Path

import cv2
import mediapipe as mp
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from kyc.face_match import compare_faces, load_face_recognizer
from kyc.faces import detect_faces, load_face_detector
from kyc.id_ocr import extract_id_text
from kyc.inputs import load_id_image, read_first_video_frame

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
SAMPLES_DIR = PROJECT_DIR / "samples"
TEMP_DIR = PROJECT_DIR / "temp_uploads"
TEMP_DIR.mkdir(exist_ok=True)

YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"

app = FastAPI(title="VeriTrust E-KYC Banking Portal")

# Preload ONNX models once at startup
detector = load_face_detector(YUNET_PATH)
recognizer = load_face_recognizer(SFACE_PATH)

# In-memory queue for flagged cases (stateless session storage)
REVIEW_QUEUE: list[dict] = []


def crop_face_to_base64(image, face_box) -> str:
    h_img, w_img = image.shape[:2]
    x, y, w, h = [int(v) for v in face_box[:4]]
    pad_x = int(w * 0.18)
    pad_y = int(h * 0.22)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        crop = image
    _, buffer = cv2.imencode(".jpg", crop)
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def validate_ocr_lines(lines: list[tuple[str, float]]) -> dict:
    errors = []
    warnings = []
    parsed_lines = []
    invalid_tokens = ("NOTVAL", "INVALID", "NULL", "NONE", "ERROR", "N/A")

    for text, conf in lines:
        status = "valid"
        upper_text = text.upper()
        if any(tok in upper_text for tok in invalid_tokens):
            status = "error"
            errors.append(f"Invalid or corrupted field token detected: '{text}'")
        elif conf < 0.65:
            status = "warning"
            warnings.append(f"Low OCR confidence ({conf*100:.0f}%) on line: '{text}'")

        parsed_lines.append({
            "text": text,
            "confidence": round(conf * 100, 1),
            "status": status
        })

    if len(lines) < 4:
        errors.append("Incomplete document fields or unreadable scan.")

    return {
        "lines": parsed_lines,
        "errors": errors,
        "warnings": warnings,
        "avg_confidence": round(sum(c for _, c in lines) / len(lines) * 100, 1) if lines else 0.0
    }


def analyze_identity_consistency(video_path: Path, ref_frame, ref_face) -> list[dict]:
    video = cv2.VideoCapture(str(video_path))
    timeline = []
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            return timeline
        sample_every = max(1, round(fps * 0.5))
        frame_index = 0
        while True:
            success, frame = video.read()
            if not success:
                break
            if frame_index % sample_every == 0:
                timestamp = round(frame_index / fps, 2)
                faces = detect_faces(detector, frame)
                if len(faces) == 1:
                    sim = compare_faces(recognizer, ref_frame, ref_face, frame, faces[0])
                    timeline.append({"time": timestamp, "similarity": round(float(sim), 3)})
            frame_index += 1
    finally:
        video.release()
    return timeline


def analyze_head_movement(video_path: Path) -> dict:
    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARKER_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        output_facial_transformation_matrixes=True,
    )
    video = cv2.VideoCapture(str(video_path))
    trajectory = []
    try:
        fps = video.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            return {"trajectory": [], "is_live": False, "yaw_range": 0.0, "max_right": 0.0, "max_left": 0.0}

        sample_every = max(1, round(fps / 5))
        baseline_yaw = None
        frame_index = 0

        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = video.read()
                if not success:
                    break
                if frame_index % sample_every == 0:
                    timestamp_ms = round(1000 * frame_index / fps)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect_for_video(mp_img, timestamp_ms)
                    matrices = result.facial_transformation_matrixes
                    if len(matrices) > 0:
                        rot = matrices[0]
                        yaw = degrees(atan2(rot[0, 2], rot[2, 2]))
                        if baseline_yaw is None:
                            baseline_yaw = yaw
                        rel_yaw = round(yaw - baseline_yaw, 1)
                        trajectory.append({"time": round(timestamp_ms / 1000, 2), "yaw": rel_yaw})
                frame_index += 1
    finally:
        video.release()

    if not trajectory:
        return {"trajectory": [], "is_live": False, "yaw_range": 0.0, "max_right": 0.0, "max_left": 0.0}

    yaws = [p["yaw"] for p in trajectory]
    max_right = max(yaws)
    max_left = min(yaws)
    yaw_range = round(max_right - max_left, 1)
    is_live = yaw_range >= 20.0

    return {
        "trajectory": trajectory,
        "is_live": is_live,
        "yaw_range": yaw_range,
        "max_right": max_right,
        "max_left": max_left,
    }


@app.get("/", response_class=HTMLResponse)
async def serve_home():
    html_file = PROJECT_DIR / "templates" / "index.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@app.post("/api/verify")
async def verify_identity(
    use_sample: bool = Form(False),
    threshold: float = Form(0.65),
    id_file: UploadFile | None = File(None),
    selfie_file: UploadFile | None = File(None),
):
    temp_files = []
    try:
        if use_sample:
            id_path = SAMPLES_DIR / "id_card.png"
            video_path = SAMPLES_DIR / "selfie.mp4"
        else:
            if not id_file or not selfie_file:
                return JSONResponse(status_code=400, content={"error": "Please upload both an ID image and a selfie video, or use the built-in sample."})
            session_id = uuid.uuid4().hex[:8]
            id_path = TEMP_DIR / f"{session_id}_id.png"
            video_path = TEMP_DIR / f"{session_id}_selfie.mp4"
            temp_files.extend([id_path, video_path])
            with id_path.open("wb") as f:
                shutil.copyfileobj(id_file.file, f)
            with video_path.open("wb") as f:
                shutil.copyfileobj(selfie_file.file, f)

        # 1. OCR extraction and schema validation
        raw_lines = extract_id_text(id_path)
        ocr_report = validate_ocr_lines(raw_lines)

        # 2. Face detection and portrait cropping
        id_image = load_id_image(id_path)
        first_frame, _ = read_first_video_frame(video_path)
        id_faces = detect_faces(detector, id_image)
        video_faces = detect_faces(detector, first_frame)

        if len(id_faces) != 1 or len(video_faces) != 1:
            return {
                "decision": "REJECTED",
                "decision_title": "Auto-Rejected — Face Count Mismatch",
                "decision_reason": f"Expected exactly 1 face per input (ID: {len(id_faces)}, Video: {len(video_faces)}).",
                "ocr": ocr_report,
                "face_match": {"detected": False, "similarity": 0.0, "threshold": threshold},
                "liveness": {"is_live": False, "yaw_range": 0.0, "trajectory": []},
                "consistency": [],
            }

        id_face_b64 = crop_face_to_base64(id_image, id_faces[0])
        selfie_face_b64 = crop_face_to_base64(first_frame, video_faces[0])

        # 3. 1:1 biometric face verification
        similarity = float(compare_faces(recognizer, id_image, id_faces[0], first_frame, video_faces[0]))

        # 4. Temporal consistency and independent liveness check
        consistency_timeline = analyze_identity_consistency(video_path, first_frame, video_faces[0])
        liveness_report = analyze_head_movement(video_path)

        # 5. Policy decision matrix
        reasons = []
        if not liveness_report["is_live"]:
            decision = "REJECTED"
            title = "Rejected — Liveness Check Failed (Spoofing Risk)"
            reasons.append(f"Head yaw range ({liveness_report['yaw_range']}°) is below the 20° liveness threshold.")
        elif similarity < (threshold - 0.15):
            decision = "REJECTED"
            title = "Rejected — Biometric Mismatch"
            reasons.append(f"Face similarity ({similarity*100:.1f}%) falls below minimum acceptance margin.")
        elif len(ocr_report["errors"]) > 0 or similarity < threshold or len(ocr_report["warnings"]) > 0:
            decision = "HUMAN_REVIEW"
            title = "Flagged — Escalated to Compliance Review"
            reasons.extend(ocr_report["errors"])
            reasons.extend(ocr_report["warnings"])
            if similarity < threshold:
                reasons.append(f"Face similarity ({similarity*100:.1f}%) is within the gray zone below threshold ({threshold*100:.0f}%).")
        else:
            decision = "VERIFIED"
            title = "Verified — Identity Confirmed"
            reasons.append("Document validation, 1:1 biometric match, and active liveness checks passed.")

        case_id = f"KYC-{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:3].upper()}"
        if decision == "HUMAN_REVIEW":
            REVIEW_QUEUE.insert(0, {
                "case_id": case_id,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "status": "PENDING",
                "similarity": round(similarity * 100, 1),
                "yaw_range": liveness_report["yaw_range"],
                "reasons": reasons,
                "id_face_b64": id_face_b64,
                "selfie_face_b64": selfie_face_b64,
                "ocr_lines": ocr_report["lines"],
            })

        return {
            "case_id": case_id,
            "decision": decision,
            "decision_title": title,
            "decision_reason": " | ".join(reasons),
            "ocr": ocr_report,
            "face_match": {
                "detected": True,
                "similarity": round(similarity, 3),
                "similarity_pct": round(similarity * 100, 1),
                "threshold_pct": round(threshold * 100, 1),
                "id_detection_score": round(float(id_faces[0][-1]) * 100, 1),
                "selfie_detection_score": round(float(video_faces[0][-1]) * 100, 1),
                "id_face_b64": id_face_b64,
                "selfie_face_b64": selfie_face_b64,
            },
            "liveness": liveness_report,
            "consistency": consistency_timeline,
        }
    finally:
        for p in temp_files:
            if p.exists():
                p.unlink(missing_ok=True)


@app.get("/api/reviews")
async def get_reviews():
    return {"reviews": REVIEW_QUEUE}


class ReviewDecision(BaseModel):
    decision: str


@app.post("/api/reviews/{case_id}/decide")
async def decide_review(case_id: str, body: ReviewDecision):
    for item in REVIEW_QUEUE:
        if item["case_id"] == case_id:
            item["status"] = body.decision
            return {"ok": True, "case": item}
    return JSONResponse(status_code=404, content={"error": "Case not found"})