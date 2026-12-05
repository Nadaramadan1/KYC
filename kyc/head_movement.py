from math import atan2, degrees, isfinite

import cv2
import mediapipe as mp


def inspect_head_movement(video_path, model_path):
    if not model_path.is_file():
        raise FileNotFoundError(f"Face Landmarker model not found: {model_path}")

    vision = mp.tasks.vision
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        output_facial_transformation_matrixes=True,
    )

    video = cv2.VideoCapture(str(video_path))
    try:
        if not video.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        fps = video.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError(f"Could not read video FPS: {video_path}")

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
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect_for_video(image, timestamp_ms)
                    matrices = result.facial_transformation_matrixes

                    if len(matrices) == 0:
                        print(f"  {timestamp_ms / 1000:.2f}s | No face pose")
                    else:
                        rotation = matrices[0]
                        yaw = degrees(atan2(rotation[0, 2], rotation[2, 2]))
                        if baseline_yaw is None:
                            baseline_yaw = yaw

                        print(
                            f"  {timestamp_ms / 1000:.2f}s"
                            f" | Relative yaw {yaw - baseline_yaw:+.1f}°"
                        )

                frame_index += 1
    finally:
        video.release()