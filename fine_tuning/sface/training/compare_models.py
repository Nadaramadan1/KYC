"""Compare SFace with a fine-tuned export or horizontal-flip averaging."""

import argparse
import sys
from pathlib import Path

import cv2

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fine_tuning.sface.training.recognizer_evaluation import (
    SFACE,
    evaluate_sface,
    prepare_faces,
    print_comparison,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=SFACE)
    candidate = parser.add_mutually_exclusive_group()
    candidate.add_argument("--fine-tuned", type=Path)
    candidate.add_argument(
        "--flip-average", action="store_true",
        help="Compare the same SFace ONNX with and without horizontal-flip averaging.",
    )
    args = parser.parse_args()
    flip_average = args.flip_average or args.fine_tuned is None
    candidate_path = args.original if flip_average else args.fine_tuned
    if not flip_average and args.original.resolve() == candidate_path.resolve():
        parser.error("Select two different ONNX files.")
    if not args.original.is_file():
        parser.error(f"Original ONNX file not found: {args.original}")
    if not candidate_path.is_file():
        parser.error(f"Fine-tuned ONNX file not found: {candidate_path}")

    cv2.setNumThreads(2)
    crops = prepare_faces(("val", "test"))
    print("Evaluating the original SFace model...", flush=True)
    original, original_correct = evaluate_sface(args.original, crops)
    print_comparison(original, original_correct, candidate_path, crops, flip_average=flip_average)


if __name__ == "__main__":
    main()
