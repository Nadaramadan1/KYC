from pathlib import Path

import cv2
import numpy as np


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

def facenet_input(aligned_face):
    """Convert a YuNet-aligned BGR crop to a standardized RGB NCHW tensor."""
    rgb = cv2.cvtColor(
        cv2.resize(aligned_face, (160, 160), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB,
    )
    return ((rgb.transpose(2, 0, 1).astype("float32") - 127.5) / 128.0)[None]


class FaceNetRecognizer:
    """Run the exported FaceNet embedding backbone with KYC's alignment."""

    def __init__(self, model_path: Path, sface_path: Path):
        if not model_path.is_file():
            raise FileNotFoundError(f"FaceNet model not found: {model_path}")

        import onnxruntime as ort

        self.aligner = load_face_recognizer(sface_path)
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def alignCrop(self, image, face):
        return self.aligner.alignCrop(image, face)

    def feature(self, aligned_face):
        embedding = self.session.run(["embedding"], {"face": facenet_input(aligned_face)})[0]
        if embedding.shape != (1, 512) or not np.isfinite(embedding).all():
            raise ValueError("Expected a finite FaceNet embedding with shape (1, 512)")
        norm = np.linalg.norm(embedding)
        if norm <= 0:
            raise ValueError("FaceNet returned a zero embedding")
        return embedding / norm

    def match(self, first, second, distance_type):
        return self.aligner.match(first, second, distance_type)
