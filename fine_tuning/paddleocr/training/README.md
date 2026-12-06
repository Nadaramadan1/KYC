# Fine-tune the Arabic recognizer

Select an [OCR notebook and training bundle](../../README.md). The configuration step reads the original Arabic PP-OCRv5 weights and training transcriptions, builds the target alphabet, and copies classifier weights for characters shared with the original dictionary.

## Read the run

1. **Baseline.** Evaluate the adapted initial checkpoint on the validation crops before any optimizer step.
2. **Four-batch check.** Freeze the backbone weights and keep its batch normalization in evaluation mode. Compare validation accuracy after four training batches with the baseline.
3. **Full epoch.** Start again from the initial checkpoint. Train for one epoch and export the best validation checkpoint. The inference directory contains `inference.json`, `inference.pdiparams` and `inference.yml`.

## Compare the shipped models

From the project root, with the held-out crops and manifests in `fine_tuning/paddleocr/synthetic/text_crops/`, run:

```bash
python -m fine_tuning.paddleocr.training.compare_models \
  --synthetic fine_tuning/paddleocr/synthetic/text_crops \
  --original models/ocr/arabic_PP-OCRv5_mobile_rec \
  --fine-tuned models/ocr/fine_tuned_paddleocr/inference
```

Exact-match accuracy counts a crop as correct only when the whole transcription matches. Character error rate counts insertions, deletions and substitutions relative to the reference character count. These measurements cover recognition on labeled crops. Text detection on a full ID is a separate stage.
