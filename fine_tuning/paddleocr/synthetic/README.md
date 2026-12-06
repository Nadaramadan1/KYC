# Generate the Arabic OCR dataset

Run these commands from the project root using Python 3.12. Pillow needs RAQM support to shape Arabic text. Both scripts create fresh output directories, so archive any earlier generation you want to keep before rerunning.

```bash
cd fine_tuning/paddleocr/synthetic
python -m pip install -r requirements.txt
python generate_cards.py
python crop_annotated_text.py
```

| Script | Inputs | Outputs relative to this directory |
| --- | --- | --- |
| `generate_cards.py` | Front template, Arabic font and seeded field values | `synthetic/` with 1,000 card images, split manifests containing text polygons, and ground truth |
| `crop_annotated_text.py` | Card images and annotated polygons | `text_crops/` with one image per labeled region and a tab-separated transcription manifest for each split |

The generator assigns whole cards to training, validation and test before cropping. This keeps fields from one card together. The prepared bundle contains 5,834 training crops, 725 validation crops and 724 test crops. Keep the manifests with their images so the [recognizer evaluation](../training/README.md) can resolve relative paths.
