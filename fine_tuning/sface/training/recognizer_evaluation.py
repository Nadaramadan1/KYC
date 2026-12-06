"""Evaluate embedding recognizers on the same aligned, identity-disjoint pairs."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

from kyc.face_detection import detect_faces, load_face_detector
from kyc.face_match import load_face_recognizer
from fine_tuning.sface.training.prepare_verification import DEFAULT_ARCHIVE, DEFAULT_OUTPUT

MODELS = Path(__file__).resolve().parents[3] / "models" / "face"
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = MODELS / "face_recognition_sface_2021dec.onnx"


def prepare_faces(names=("train", "val", "test")):
    splits = json.loads(DEFAULT_OUTPUT.read_text())
    identities = set()
    for groups in splits.values():
        for group in groups:
            parents = {PurePosixPath(member).parent for member in group}
            if len(group) != 2 or len(set(group)) != 2 or len(parents) != 1:
                raise ValueError("Expected two distinct images per identity.")
            identity = parents.pop()
            if identity in identities:
                raise ValueError(f"Duplicate identity across or within splits: {identity}")
            identities.add(identity)

    detector = load_face_detector(YUNET)
    aligner = load_face_recognizer(SFACE)
    prepared = {}
    source = ZipFile(DEFAULT_ARCHIVE) if DEFAULT_ARCHIVE.is_file() else nullcontext()
    with source as archive:
        for name in names:
            groups = []
            for members in splits[name]:
                crops = []
                for member in members:
                    data = (
                        archive.read(member) if archive is not None
                        else (DEFAULT_OUTPUT.parent.parent / "dataset" / PurePosixPath(member).relative_to("lfw_two_photos_noisy")).read_bytes()
                    )
                    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        break
                    faces = detect_faces(detector, image)
                    if len(faces) != 1:
                        break
                    crops.append(aligner.alignCrop(image, faces[0]))
                if len(crops) == 2:
                    groups.append(crops)
            if len(groups) < 2:
                raise ValueError(f"{name}: fewer than two usable identities")
            print(f"{name}: {len(groups)}/{len(splits[name])} usable identities", flush=True)
            prepared[name] = np.asarray(groups)
    return prepared


def pair_scores(embeddings, seed):
    embeddings = np.asarray(embeddings)
    norms = np.linalg.norm(embeddings, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Nonfinite or zero embeddings")
    first, second = (embeddings / norms).swapaxes(0, 1)
    order = np.random.default_rng(seed).permutation(len(first))
    impostor = np.empty_like(order)
    impostor[order] = np.roll(order, 1)
    return (
        np.sum(first * second, axis=-1),
        np.sum(first * second[impostor], axis=-1),
    )


def report(scores, threshold):
    genuine, impostor = scores
    false_accepts = int(np.count_nonzero(impostor.astype(np.float64) >= threshold))
    false_rejects = int(np.count_nonzero(genuine.astype(np.float64) < threshold))
    return {
        "threshold": float(threshold),
        "accuracy": 1 - (false_accepts + false_rejects) / (len(genuine) + len(impostor)),
        "far": false_accepts / len(impostor),
        "frr": false_rejects / len(genuine),
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "genuine_pairs": len(genuine),
        "impostor_pairs": len(impostor),
    }


def select_threshold(scores):
    observed = np.concatenate(scores).astype(np.float64)
    candidates = np.append(np.unique(observed), np.nextafter(observed.max(), np.inf))
    # Equal class counts. Break accuracy ties in favor of fewer false accepts.
    results = [report(scores, threshold) for threshold in candidates]
    return max(results, key=lambda row: (row["accuracy"], -row["far"], row["threshold"]))["threshold"]


def sface_scores(crops, seed, model_path=SFACE, *, flip_average=False):
    model = load_face_recognizer(model_path)

    def embed(crop):
        original = model.feature(crop).ravel()
        if not flip_average:
            return original
        mirrored = model.feature(cv2.flip(crop, 1)).ravel()
        # Give both views equal weight before cosine scoring.
        vectors = np.stack((original, mirrored))
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Nonfinite or zero SFace embedding")
        return (vectors / norms).mean(axis=0)

    embeddings = [[embed(crop) for crop in pair] for pair in crops]
    return pair_scores(embeddings, seed)


def evaluate_sface(model_path, crops, *, flip_average=False):
    validation = sface_scores(crops["val"], 43, model_path, flip_average=flip_average)
    threshold = select_threshold(validation)
    scores = sface_scores(crops["test"], 44, model_path, flip_average=flip_average)
    genuine, impostor = (group.astype(np.float64) for group in scores)
    correct = np.concatenate((genuine >= threshold, impostor < threshold))
    return report(scores, threshold), correct


def print_comparison(original, original_correct, candidate_path, crops, *, flip_average=False):
    candidate_label = "Flip average" if flip_average else "Fine-tuned"
    print(f"Evaluating SFace ({candidate_label.lower()})...", flush=True)
    candidate, candidate_correct = evaluate_sface(candidate_path, crops, flip_average=flip_average)
    total = original_correct.size
    print(f"\n{'Model':<14}{'Correct pairs':>14}{'Accuracy':>11}"
          f"{'False accepts':>17}{'False rejects':>17}{'Threshold':>12}")
    for label, result, correct in (
        ("Original", original, original_correct),
        (candidate_label, candidate, candidate_correct),
    ):
        correct_pairs = f"{correct.sum()}/{total}"
        accepts = f"{result['false_accepts']} ({result['far']:.2%})"
        rejects = f"{result['false_rejects']} ({result['frr']:.2%})"
        print(f"{label:<14}{correct_pairs:>14}{result['accuracy']:>11.2%}"
              f"{accepts:>17}{rejects:>17}{result['threshold']:>12.4f}")

    gained = np.count_nonzero(candidate_correct & ~original_correct)
    lost = np.count_nonzero(original_correct & ~candidate_correct)
    print(f"\nAccuracy change: {100 * (gained - lost) / total:+.2f} percentage points")
    print(f"Newly correct pairs: {gained}")
    print(f"Newly incorrect pairs: {lost}")
    if gained == lost:
        print("Higher test accuracy: Tie")
    else:
        winner = f"SFace ({candidate_label.lower()})" if gained > lost else "Original SFace"
        print(f"Higher test accuracy: {winner}")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate", type=Path, help="Compare this fine-tuned SFace ONNX against the original."
    )
    args = parser.parse_args()
    if args.candidate is not None and not args.candidate.is_file():
        parser.error(f"Fine-tuned SFace ONNX not found: {args.candidate}")

    cv2.setNumThreads(2)
    crops = prepare_faces(("val", "test"))
    print("Evaluating the original SFace model...", flush=True)
    original, original_correct = evaluate_sface(SFACE, crops)
    if args.candidate is None:
        print(json.dumps(original, indent=2))
        return

    print_comparison(original, original_correct, args.candidate, crops)


if __name__ == "__main__":
    main()
