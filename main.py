from pathlib import Path
from kyc.inputs import load_id_image, read_first_video_frame
from kyc.faces import detect_faces, load_face_detector
from kyc.face_match import compare_faces, load_face_recognizer
from kyc.identity_consistency import inspect_identity
from kyc.head_movement import inspect_head_movement
from kyc.id_ocr import extract_id_text

PROJECT_DIR = Path(__file__).resolve().parent
ID_IMAGE_PATH = PROJECT_DIR / "samples" / "id_card.png"
VIDEO_PATH = PROJECT_DIR / "samples" / "selfie.mp4"


def main():
    id_image = load_id_image(ID_IMAGE_PATH)
    print(f"ID image shape: {id_image.shape}", flush=True)

    print("ID OCR | Recognized text")
    lines = extract_id_text(ID_IMAGE_PATH)

    if not lines:
        print("  No text recognized.")

    for text, confidence in lines:
        print(f"  [{confidence:.3f}] {text}")

    first_frame, fps = read_first_video_frame(VIDEO_PATH)
    print(f"First video frame shape: {first_frame.shape}")
    print(f"Reported video FPS: {fps:.2f}")

    yunet_path = PROJECT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
    detector = load_face_detector(yunet_path)

    id_faces = detect_faces(detector, id_image)
    video_faces = detect_faces(detector, first_frame)

    for label, faces in (("ID image", id_faces), ("First video frame", video_faces)):
        print(f"{label} | {len(faces)} face(s) detected")

        for face in faces:
            x, y, width, height = face[:4]
            print(
                f"  Box x={x:.0f}, y={y:.0f}, w={width:.0f}, h={height:.0f}"
                f" | Detection score {face[-1]:.3f}"
            )

    if len(id_faces) != 1 or len(video_faces) != 1:
        print("Face match | UNCERTAIN | Expected exactly one face in each input.")
        return

    sface_path = PROJECT_DIR / "models" / "face_recognition_sface_2021dec.onnx"
    recognizer = load_face_recognizer(sface_path)

    similarity = compare_faces(
        recognizer,
        id_image,
        id_faces[0],
        first_frame,
        video_faces[0],
    )
    print(f"Face match | SFace cosine similarity: {similarity:.3f}")
    print("Identity consistency | Comparing later frames with the first frame")
    inspect_identity(detector, recognizer, VIDEO_PATH, first_frame, video_faces[0])
    print("Head movement | Relative to the first usable face pose")

    inspect_head_movement(VIDEO_PATH, PROJECT_DIR / "models" / "face_landmarker.task",)

if __name__ == "__main__":
    main()