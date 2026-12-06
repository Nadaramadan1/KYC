"""Model assets used by the KYC demo."""

from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
TEXT_RECOGNIZER = MODELS / "ocr" / "fine_tuned_paddleocr" / "inference"
FACE_RECOGNIZER = MODELS / "face" / "fine_tuned_sface.onnx"

TEXT_DETECTOR = MODELS / "ocr" / "PP-OCRv5_mobile_det"
FACE_DETECTOR = MODELS / "face" / "face_detection_yunet_2023mar.onnx"
FACE_LANDMARKER = MODELS / "liveness" / "face_landmarker.task"
