from pathlib import Path

import cv2


def load_face_detector(model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(f"YuNet model not found: {model_path}")

    return cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (320, 320),
        score_threshold=0.8,
    )


def detect_faces(detector, image):
    height, width = image.shape[:2]
    detector.setInputSize((width, height))

    _, faces = detector.detect(image)
    return [] if faces is None else faces