import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent / "synthetic" / "text_crops"
MODEL = ROOT.parents[1] / "models" / "ocr" / "arabic_PP-OCRv5_mobile_rec"


def read_test_examples(dataset):
    manifest = dataset / "test.txt"
    examples = [
        line.split("\t", 1)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not examples:
        raise ValueError(f"No test examples found in {manifest}")

    return [(dataset / path, expected) for path, expected in examples]


def predict_text(model, examples, batch_size=16):
    from paddleocr import TextRecognition

    recognizer = TextRecognition(
        model_name="arabic_PP-OCRv5_mobile_rec",
        model_dir=str(model.resolve()),
        device="cpu",
        enable_mkldnn=False,
    )
    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        images = [str(path) for path, _ in batch]
        results = recognizer.predict(input=images, batch_size=batch_size)
        for _, result in zip(batch, results, strict=True):
            yield result["rec_text"]


def main():
    parser = argparse.ArgumentParser(description="Evaluate Arabic OCR on held-out crops.")
    parser.add_argument("--synthetic", type=Path, default=DATASET)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    examples = read_test_examples(args.dataset)
    correct = sum(
        predicted == expected
        for predicted, (_, expected) in zip(
            predict_text(args.model, examples), examples, strict=True
        )
    )
    print(f"Test crops: {len(examples)}")
    print(f"Exact matches: {correct}/{len(examples)}")
    print(f"Exact-match accuracy: {correct / len(examples):.2%}")


if __name__ == "__main__":
    main()
