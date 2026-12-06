# KYC project handoff

Start here to run the KYC demo, review the OCR work, or reproduce fine-tuning.

| Location | Purpose |
| --- | --- |
| `main.py` | KYC demo entry point. Runs ID OCR, face detection and matching, identity consistency, and head movement checks. |
| `kyc/` | Application code for the demo. |
| `models/` | Runtime model assets for OCR, face recognition, and liveness. |
| `data/samples/` | Inputs for the demo. It expects `id_card.png` and `selfie.mp4`. |
| [`tools/ocr_dataset/`](fine_tuning/paddleocr/synthetic/README.md) | Generate synthetic cards, prepare labeled recognition crops. |
| [`tools/ocr_fine_tuning/`](fine_tuning/paddleocr/training/README.md) | Resize the recognition output layer, train, export, and compare models. |
| [Face verification experiments](fine_tuning/sface/README.md) | Prepare identity splits, evaluate SFace, and compare trained weights or flip averaging. |

## For instructors

Open KYC as the project in PyCharm, choose the shared Python 3.12
`KYC/.venv` interpreter, and run `main.py` with the demo inputs and runtime
models in the locations above. The demo reads ID text with `models/ocr/fine_tuned_paddleocr/inference/`
and verifies faces with `models/face/fine_tuned_sface.onnx`.

For the OCR experiment, the [fine-tuning guide](fine_tuning/paddleocr/training/README.md)
shows the configuration and evaluation process. The prepared run adapts the
original 749-class head to 57 classes. The comparison reports exact-match
accuracy and character error rate on 724 held-out synthetic crops.

## Team revision guide

Follow the rows in order for the presentation. Each owner can show one input, explain the operation, and point to the output passed to the next stage.

| Part | Read first | What to demonstrate |
| --- | --- | --- |
| Demo and inputs | `main.py`, `kyc/inputs.py` | Run the sample ID and selfie. Explain the early return when either input has zero or multiple detected faces. |
| Arabic OCR and synthetic data | `kyc/id_ocr.py`, [dataset guide](fine_tuning/paddleocr/synthetic/README.md) | Show a card, its labeled text crop, and an OCR prediction. Explain how a full-card detection differs from recognizing an individual crop. |
| OCR fine-tuning and evaluation | [training guide](fine_tuning/paddleocr/training/README.md), `tools/ocr_fine_tuning/compare_models.py` | Show one held-out crop, then compare exact-line accuracy and character error rate across the same test set. |
| Face detection and verification | `kyc/face_detection.py`, `kyc/face_match.py`, [face experiments](fine_tuning/sface/README.md) | Show how YuNet locates the face and SFace compares aligned embeddings. Identify the validation threshold used for each reported test result. |
| Video consistency and head movement | `kyc/identity_consistency.py`, `kyc/head_movement.py` | Follow one timestamp. Identity consistency compares later faces to the first selfie frame. Head movement reports yaw relative to the first usable pose. The demo leaves the final KYC decision to the reviewer. |

## Rehearsal commands

Run these from the project root using the configured Python 3.12 environment.

```bash
.venv/bin/python main.py
.venv/bin/python -m training.training.compare_models
.venv/bin/python -m training.sface.compare_models --fine-tuned models/face/sface_pairs/fine_tuned_sface.onnx
.venv/bin/python -m training.sface.compare_models --flip-average
```

The saved face training run recorded **96.09% for both models** on 256 noisy LFW test pairs. The flip-averaging experiment in the face guide uses the original weights and reports its own baseline. Use the baseline from the same experiment when presenting a change in accuracy.
