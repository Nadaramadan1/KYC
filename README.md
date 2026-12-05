# KYC Prototype — Local Setup

This project reads Arabic text from a sample ID image, compares its portrait
with a selfie video, and measures head movement.

## 1. Install Python

These instructions are for macOS on Apple Silicon using Python 3.12.

```bash
brew install python@3.12
python3.12 --version
```

## 2. Set up the project environment

Run the following from the project folder, where `main.py` is located.
If `.venv` already exists and runs Python 3.12, skip the creation command.

```bash
python3.12 -m venv .venv
./.venv/bin/python --version
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install \
  "numpy==2.3.5" \
  "pandas==3.1.2" \
  "opencv-contrib-python==4.10.0.84" \
  "mediapipe==1.3.0" \
  "paddlepaddle==3.3.1" \
  "paddleocr==3.8.0" \
  "paddlex==3.8.0"

./.venv/bin/python -m pip check
```

Expect `No broken requirements found`.

## 3. Check the models and sample inputs

The project loads these files from local paths:

```text
KYC/
├── main.py
├── kyc/
├── models/
│   ├── face_detection_yunet_2023mar.onnx
│   ├── face_recognition_sface_2021dec.onnx
│   ├── face_landmarker.task
│   ├── PP-OCRv5_mobile_det/
│   │   ├── inference.json
│   │   ├── inference.pdiparams
│   │   └── inference.yml
│   └── arabic_PP-OCRv5_mobile_rec/
│       ├── inference.json
│       ├── inference.pdiparams
│       └── inference.yml
└── samples/
    ├── id_card.png
    └── selfie.mp4
```

Use a synthetic ID image and a selfie video you have permission to use.

## 4. Run the project

```bash
./.venv/bin/python main.py
```

To run Arabic OCR on its own:

```bash
./.venv/bin/python kyc/id_ocr.py samples/id_card.png
```

If you run from an IDE, select `.venv/bin/python` as the project interpreter.

## Diagnostic messages

- **PaddlePaddle `No ccache found`** — Install the optional compiler cache
  with `brew install ccache` if you want to address this warning.
- **MediaPipe `ALREADY_EXISTS`** — MediaPipe 1.3.0 can emit this message
  when initializing the face landmarker. The project sample still produced
  yaw readings and exited with code `0`. Check that your run produces the
  expected output and completes successfully.
