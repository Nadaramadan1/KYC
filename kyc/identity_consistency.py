from math import isfinite

import cv2

from kyc.face_match import cosine_similarity, face_embedding
from kyc.face_detection import detect_faces


def inspect_identity(detector, recognizer, video_path, reference_frame, reference_face):
    video = cv2.VideoCapture(str(video_path))

    try:
        if not video.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = video.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError(f"Could not read video FPS: {video_path}")

        # Inspect roughly two frames per second.
        sample_every = max(1, round(fps * 0.5))
        reference = face_embedding(recognizer, reference_frame, reference_face)
        frame_index = 0

        while True:
            success, frame = video.read()
            if not success:
                break

            if frame_index > 0 and frame_index % sample_every == 0:
                timestamp = frame_index / fps
                faces = detect_faces(detector, frame)

                if len(faces) == 1:
                    candidate = face_embedding(recognizer, frame, faces[0])
                    similarity = cosine_similarity(recognizer, reference, candidate)
                    print(f"  {timestamp:.2f}s | Similarity {similarity:.3f}")
                else:
                    print(f"  {timestamp:.2f}s | Skipped | Found {len(faces)} faces")

            frame_index += 1
    finally:
        video.release()
