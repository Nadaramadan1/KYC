"""Compare the original and fine-tuned Arabic OCR models on the same test crops."""

import argparse
from pathlib import Path

from fine_tuning.paddleocr.training.evaluate_recognition import (
    DATASET,
    MODEL,
    predict_text,
    read_test_examples,
)

DEFAULT_FINE_TUNED = Path(__file__).resolve().parent / "models_training/fine_tuned_paddleocr/inference"
INFERENCE_FILES = ("inference.json", "inference.pdiparams", "inference.yml")


def edit_distance(expected, predicted):
    previous = list(range(len(predicted) + 1))
    for row, expected_char in enumerate(expected, 1):
        current = [row]
        for col, predicted_char in enumerate(predicted, 1):
            current.append(
                min(
                    previous[col] + 1,
                    current[col - 1] + 1,
                    previous[col - 1] + (expected_char != predicted_char),
                )
            )
        previous = current
    return previous[-1]


def score(examples, predictions):
    matches = []
    edits = 0
    for (_, expected), predicted in zip(examples, predictions, strict=True):
        matches.append(predicted == expected)
        edits += edit_distance(expected, predicted)
    return matches, edits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, default=DATASET)
    parser.add_argument("--original", type=Path, default=MODEL)
    parser.add_argument("--fine-tuned", type=Path, default=DEFAULT_FINE_TUNED)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.original.resolve() == args.fine_tuned.resolve():
        parser.error("Select two different model directories.")
    for label, model in (("Original", args.original), ("Fine-tuned", args.fine_tuned)):
        missing = [name for name in INFERENCE_FILES if not (model / name).is_file()]
        if missing:
            parser.error(f"{label} export at {model} is missing {', '.join(missing)}.")

    examples = read_test_examples(args.synthetic)
    total = len(examples)
    characters = sum(len(expected) for _, expected in examples)
    if not characters:
        parser.error("The test manifest must contain reference text.")

    print(f"Evaluating {total} crops with the original model...", flush=True)
    original, original_edits = score(
        examples, predict_text(args.original, examples, args.batch_size)
    )
    print(f"Evaluating {total} crops with the fine-tuned model...", flush=True)
    tuned, tuned_edits = score(
        examples, predict_text(args.fine_tuned, examples, args.batch_size)
    )

    print("\nModel         Exact matches      Accuracy      Character error rate")
    for name, matches, edits in (
        ("Original", original, original_edits),
        ("Fine-tuned", tuned, tuned_edits),
    ):
        correct = sum(matches)
        print(f"{name:<14}{f'{correct}/{total}':<19}{correct / total:>8.2%}{edits / characters:>22.2%}")
    accuracy_change = 100 * (sum(tuned) - sum(original)) / total
    print(f"Accuracy change: {accuracy_change:+.2f} percentage points")
    print(f"Newly correct crops: {sum(new and not old for old, new in zip(original, tuned))}")
    print(f"Newly incorrect crops: {sum(old and not new for old, new in zip(original, tuned))}")


if __name__ == "__main__":
    main()
