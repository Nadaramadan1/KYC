# KYC Prototype — Windows Setup

## 1. Install Python

Install **Python 3.12 for Windows (64-bit)** from [python.org](https://www.python.org/downloads/windows/). Then open PowerShell and verify the version:

```powershell
py -3.12 --version
```

## 2. Create the virtual environment

Open PowerShell in the KYC folder that contains `main.py`. Create a local `.venv` on Windows. If your project copy includes a `.venv` from macOS, rename that folder before running these commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

## 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install "numpy==2.3.5" "pandas==3.1.2" "opencv-contrib-python==4.10.0.84" "mediapipe==1.3.0" "paddlepaddle==3.3.1" "paddleocr==3.8.0" "paddlex==3.8.0"
.\.venv\Scripts\python.exe -m pip check
```

The dependency check should print `No broken requirements found`.

## 4. Check the required files

| Path | Required files |
|---|---|
| `models/` | `face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`, `face_landmarker.task` |
| `models/PP-OCRv5_mobile_det/` | `inference.json`, `inference.pdiparams`, `inference.yml` |
| `models/arabic_PP-OCRv5_mobile_rec/` | `inference.json`, `inference.pdiparams`, `inference.yml` |
| `samples/` | `id_card.png`, `selfie.mp4` |

## 5. Run the project

The full pipeline runs Arabic OCR, compares the ID portrait with the selfie
video, and reports head movement.

```powershell
.\.venv\Scripts\python.exe main.py
```

To run only Arabic OCR:

```powershell
.\.venv\Scripts\python.exe kyc\id_ocr.py samples\id_card.png
```

If you use an IDE, select `.venv\Scripts\python.exe` as the project interpreter.
The commands above use that interpreter directly, so virtual environment
activation is optional.
