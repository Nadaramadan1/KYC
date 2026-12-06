"""Check Colab-to-local embedding parity and score the KYC sample pair."""

import argparse
from pathlib import Path

import numpy as np

from kyc.face_detection import detect_faces, load_face_detector
from kyc.face_match import compare_faces, load_face_recognizer
from kyc.inputs import load_id_image, read_first_video_frame
from fine_tuning.sface.training.recognizer_evaluation import SFACE, YUNET

SAMPLES = YUNET.parents[2] / "data" / "samples"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--id-image", type=Path, default=SAMPLES / "id_card.png")
    parser.add_argument("--selfie-video", type=Path, default=SAMPLES / "selfie.mp4")
    args = parser.parse_args()

    candidate = load_face_recognizer(args.model)
    with np.load(args.model.with_name("parity.npz")) as fixture:
        actual = np.stack([candidate.feature(crop).ravel() for crop in fixture["crops"]])
        np.testing.assert_allclose(actual, fixture["embeddings"], atol=1e-4, rtol=1e-3)
    print("Colab and local SFace embeddings agree within tolerance.")

    id_image = load_id_image(args.id_image)
    selfie, _ = read_first_video_frame(args.selfie_video)
    detector = load_face_detector(YUNET)
    id_faces = detect_faces(detector, id_image)
    selfie_faces = detect_faces(detector, selfie)
    if len(id_faces) != 1 or len(selfie_faces) != 1:
        raise ValueError(
            f"Expected one face in each input, found {len(id_faces)} ID and "
            f"{len(selfie_faces)} selfie faces"
        )
    for name, recognizer in (("Original SFace", load_face_recognizer(SFACE)), ("Fine-tuned SFace", candidate)):
        score = compare_faces(recognizer, id_image, id_faces[0], selfie, selfie_faces[0])
        print(f"{name} ID-to-selfie cosine similarity: {score:.6f}")


if __name__ == "__main__":
    main()
