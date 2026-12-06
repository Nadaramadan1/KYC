# KYC OCR dataset generator

Use Python 3.12. From the project root, activate the project environment and run the following commands.

    cd tools/ocr_dataset
    python -m pip install -r requirements.txt
    python generate_cards.py

Pillow must have RAQM enabled for Arabic text shaping. The script checks this.
It uses seed 42 and generates 1,000 synthetic front images across seven conditions.

The output folder is dataset/. It contains flat train/, val/, and test/ folders
with 800, 100, and 100 PNGs, and sorted train.txt, val.txt, and test.txt labels.
TXT paths are relative to dataset/. ground_truth.csv contains the field values
and image condition. PNGs have no annotation borders. Fixed template text
currently has no polygons unless you add its boxes to STATIC_LABELS.

The script requires a fresh dataset/ output folder. Rename an existing output
folder before rerunning. Image pixels may vary across Pillow builds or platforms.

## Prepare recognition crops

After generating the full cards, run `crop_annotated_text.py` with the same
interpreter. It reads `dataset/` and creates a fresh `recognition_dataset/`
with cropped text lines and tab-separated transcriptions. The existing
prepared dataset has 5,834 training, 725 validation, and 724 test crops.

Use the original recognition manifests as input to the
[fine-tuning workflow](../training/README.md). Keep those original
manifests when sharing the dataset so the held-out comparison reads the
expected text in reading order.
