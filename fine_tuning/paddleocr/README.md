# Arabic ID text recognition

The demo uses PP-OCRv5 to locate text on an ID card. The team fine-tuned the **recognizer** that transcribes each detected line. Its training examples are cropped Arabic text fields from synthetic ID cards.

1. [Generate the dataset](synthetic/README.md) to see how the card images, labels and crops are made. The shared OCR bundle already contains the prepared crops.
2. [Train and evaluate the recognizer](training/README.md) to reproduce the baseline, the frozen-backbone experiment and the export.
3. To use a selected export in the demo, place its three inference files in `models/ocr/fine_tuned_paddleocr/inference/`. Keep the original Arabic recognizer in `models/ocr/arabic_PP-OCRv5_mobile_rec/` for comparison.
