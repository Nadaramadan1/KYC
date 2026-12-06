"""Train a verification classifier on frozen YuNet and SFace features."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve

from prepare_verification import DEFAULT_ARCHIVE, DEFAULT_OUTPUT

PROJECT = Path(__file__).resolve().parents[2]
MODELS = PROJECT / "models" / "face"
DETECTOR = MODELS / "face_detection_yunet_2023mar.onnx"
RECOGNIZER = MODELS / "face_recognition_sface_2021dec.onnx"


def embed(archive, member, detector, recognizer):
    image = cv2.imdecode(np.frombuffer(archive.read(member), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None or len(faces) != 1:
        return None
    feature = recognizer.feature(recognizer.alignCrop(image, faces[0])).ravel()
    norm = np.linalg.norm(feature)
    return feature / norm if norm > 0 and np.isfinite(norm) else None


def pair_features(first, second):
    return np.concatenate((np.abs(first - second), first * second), axis=-1)


def load_pairs(archive, groups, detector, recognizer, seed):
    embeddings = []
    for first, second in groups:
        left = embed(archive, first, detector, recognizer)
        right = embed(archive, second, detector, recognizer)
        if left is not None and right is not None:
            embeddings.append((left, right))
    if len(embeddings) < 2:
        raise ValueError("At least two identities with two usable faces each are required.")
    first, second = np.asarray(embeddings).transpose(1, 0, 2)
    # One impostor per genuine pair. A cyclic permutation guarantees distinct
    # identities and uses the same probe embeddings for both classes.
    order = np.random.default_rng(seed).permutation(len(first))
    impostor = np.empty_like(order)
    impostor[order] = np.roll(order, 1)
    features = np.concatenate(
        (pair_features(first, second), pair_features(first, second[impostor]))
    )
    cosine = np.concatenate(
        (np.sum(first * second, axis=1), np.sum(first * second[impostor], axis=1))
    )
    labels = np.repeat([1, 0], len(first))
    return features, cosine, labels, len(first)


def select_threshold(labels, scores):
    false_positive, true_positive, thresholds = roc_curve(labels, scores)
    valid = np.flatnonzero(np.isfinite(thresholds))
    return float(thresholds[valid[np.argmax((true_positive - false_positive)[valid])]])


def metrics(labels, scores, threshold):
    accepted = scores >= threshold
    return {
        "balanced_accuracy": float(balanced_accuracy_score(labels, accepted)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "false_accept_rate": float(np.mean(accepted[labels == 0])),
        "false_reject_rate": float(np.mean(~accepted[labels == 1])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--splits", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--detector", type=Path, default=DETECTOR)
    parser.add_argument("--recognizer", type=Path, default=RECOGNIZER)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE.parent / "verification_results.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output path: {args.output}")
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    split_identities = [
        {str(Path(member).parent) for group in splits[split] for member in group}
        for split in ("train", "val", "test")
    ]
    if len(set.union(*split_identities)) != sum(map(len, split_identities)):
        parser.error("The identities in train, validation, and test must be disjoint.")

    detector = cv2.FaceDetectorYN.create(str(args.detector), "", (320, 320), score_threshold=0.8)
    recognizer = cv2.FaceRecognizerSF.create(str(args.recognizer), "")
    prepared = {}
    with ZipFile(args.archive) as archive:
        for seed, split in enumerate(("train", "val", "test"), 42):
            print(f"Extracting {split} embeddings...", flush=True)
            prepared[split] = load_pairs(archive, splits[split], detector, recognizer, seed)

    train_features, _, train_labels, _ = prepared["train"]
    validation_features, validation_cosine, validation_labels, _ = prepared["val"]
    test_features, test_cosine, test_labels, _ = prepared["test"]
    classifier = LogisticRegression(max_iter=1000).fit(train_features, train_labels)
    baseline_threshold = select_threshold(validation_labels, validation_cosine)
    verifier_threshold = select_threshold(
        validation_labels, classifier.decision_function(validation_features)
    )
    report = {
        "coverage": {
            split: {"usable_identities": values[3], "total_identities": len(splits[split])}
            for split, values in prepared.items()
        },
        "test": {
            "cosine": metrics(test_labels, test_cosine, baseline_threshold),
            "trained_verifier": metrics(
                test_labels, classifier.decision_function(test_features), verifier_threshold
            ),
        },
        "baseline_cosine_threshold": baseline_threshold,
        "verifier": {
            "feature_order": "absolute_difference_then_elementwise_product",
            "weights": classifier.coef_[0].tolist(),
            "bias": float(classifier.intercept_[0]),
            "threshold": verifier_threshold,
        },
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps({"coverage": report["coverage"], "test": report["test"]}, indent=2))
    print(f"Saved trained verifier and metrics to {args.output}")


if __name__ == "__main__":
    main()
