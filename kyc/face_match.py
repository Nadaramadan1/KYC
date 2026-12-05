from pathlib import Path

import cv2


def load_face_recognizer(model_path: Path):
    if not model_path.is_file():
        raise FileNotFoundError(f"SFace model not found: {model_path}")

    return cv2.FaceRecognizerSF.create(str(model_path), "")


def compare_faces(recognizer, id_image, id_face, video_frame, video_face):
    # Use YuNet's landmarks to align each face before extracting its embedding.
    aligned_id = recognizer.alignCrop(id_image, id_face)
    aligned_video = recognizer.alignCrop(video_frame, video_face)

    id_embedding = recognizer.feature(aligned_id)
    video_embedding = recognizer.feature(aligned_video)

    return float(
        recognizer.match(
            id_embedding,
            video_embedding,
            cv2.FaceRecognizerSF_FR_COSINE,
        )
    )