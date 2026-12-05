from pathlib import Path

import cv2


def load_id_image(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"ID image not found: {path}")

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode ID image: {path}")

    return image


def read_first_video_frame(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Could not open video: {path}")

        success, frame = video.read()
        if not success or frame is None:
            raise ValueError(f"Could not decode the first video frame: {path}")

        fps = video.get(cv2.CAP_PROP_FPS)
        return frame, fps
    finally:
        video.release()