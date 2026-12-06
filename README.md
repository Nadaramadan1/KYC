<div align="center">

#  VeriTrust | End-to-End E-KYC & Identity Verification Engine

**AI-powered identity verification combining active 3D head-pose liveness, Arabic/English document OCR, logical date validation, 1:1 biometric face matching, and human-in-the-loop compliance review.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face_Spaces-10b981?style=for-the-badge&logo=huggingface&logoColor=white)](https://nadaramadan10-veritrust-ekyc.hf.space)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV](https://img.shields.io/badge/Vision-OpenCV_%26_MediaPipe-2563eb?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![PaddleOCR](https://img.shields.io/badge/OCR-PaddleOCR_v5-0f172a?style=for-the-badge)](https://github.com/PaddlePaddle/PaddleOCR)

</div>

---

## Key Features

- **Active 3D Head-Pose Liveness Detection:** Real-time interactive challenge-response (`Center → Right → Left`) measuring 3D yaw angles and enforcing a minimum `20°` rotation range alongside temporal face consistency checks across frames to block replay and identity-swap attacks.
- **Egyptian National ID OCR & Preprocessing:** Custom image enhancement pipeline (bicubic upscaling, LAB-space CLAHE contrast enhancement, and gentle unsharp masking) to suppress security guilloche patterns before running PaddleOCR (`PP-OCRv5`).
- **Domain-Specific Post-Processing & Date Consistency:** Normalizes Eastern Arabic numerals (`٠-٩`), filters decorative emblem and barcode artifacts, corrects common Arabic character confusions, and validates calendar bounds and document expiration dates.
- **1:1 Biometric Face Verification:** Detects and aligns facial landmarks using **YuNet** and extracts 128-D embeddings via **SFace** to compute cosine similarity between the ID portrait and the live selfie against a configurable threshold.
- **Risk-Based Policy & Compliance Queue:** Routes sessions into `VERIFIED`, `HUMAN_REVIEW` (gray-zone similarity or low-confidence fields), or `REJECTED`, complete with an analyst review queue and downloadable JSON audit reports.

---

## System Architecture & Pipeline

```mermaid
flowchart TD
    A[" User Browser<br/>(WebRTC Camera & ID Upload)"] --> B[" FastAPI Backend Engine"]

    B --> C[" 3D Liveness<br/>MediaPipe FaceLandmarker"]
    B --> D[" ID OCR & Preprocessing<br/>LAB-CLAHE + PaddleOCR v5"]
    B --> E[" 1:1 Face Match<br/>YuNet + SFace Embeddings"]
    B --> F[" Temporal Consistency<br/>SFace Across Liveness Frames"]

    C --> G{" Policy & Consistency Engine"}
    D --> G
    E --> G
    F --> G

    G -->|All Checks Pass| H[" VERIFIED<br/>Identity Confirmed"]
    G -->|Gray Zone / Warning| I[" HUMAN REVIEW<br/>Compliance Queue"]
    G -->|Spoof / Mismatch| J[" REJECTED<br/>Access Denied"]

    style A fill:#0f172a,stroke:#334155,color:#ffffff
    style B fill:#1e293b,stroke:#475569,color:#ffffff
    style G fill:#0f172a,stroke:#10b981,stroke-width:2px,color:#ffffff
    style H fill:#ecfdf5,stroke:#10b981,color:#065f46
    style I fill:#fffbeb,stroke:#f59e0b,color:#92400e
    style J fill:#fef2f2,stroke:#ef4444,color:#991b1b
```

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & Serving** | Python 3.12, FastAPI, Uvicorn, Gradio (Hugging Face Wrapper), Pydantic |
| **Computer Vision & Biometrics** | OpenCV DNN (`YuNet` Face Detector, `SFace` Face Recognizer), MediaPipe `FaceLandmarker` |
| **Document OCR** | PaddlePaddle, PaddleOCR (`PP-OCRv5_mobile_det`, `arabic_PP-OCRv5_mobile_rec`) |
| **Frontend & Visualization** | HTML5, Tailwind CSS, Vanilla JavaScript (WebRTC), Chart.js |

---

## Project Structure

```text
veritrust-ekyc/
├── app.py                  # Hugging Face Spaces entrypoint mounting FastAPI
├── web_app.py              # Core FastAPI server, CV/OCR pipelines, and decision engine
├── requirements.txt        # Python dependencies
├── kyc/
│   ├── faces.py            # YuNet face detection wrapper
│   ├── face_match.py       # SFace embedding extraction & cosine similarity
│   └── id_ocr.py           # PaddleOCR engine initialization & inference
├── models/                 # Pretrained ONNX & MediaPipe task weights
├── templates/
│   └── index.html          # Multi-step E-KYC wizard & Compliance Review UI
└── static/
    ├── css/style.css       # Enterprise UI styling
    └── js/app.js           # Real-time webcam pose tracking & report rendering
```

---

## Local Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Nadaramadan10/veritrust-ekyc.git](https://github.com/Nadaramadan10/veritrust-ekyc.git)
   cd veritrust-ekyc
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the FastAPI server locally:**
   ```bash
   uvicorn web_app:app --host 127.0.0.1 --port 8000 --reload
   ```

4. Open `http://127.0.0.1:8000` in your browser.

---

## Decision Policy Rules

| Outcome | Trigger Conditions |
| :--- | :--- |
| **VERIFIED** | Liveness yaw range `≥ 20°`, temporal face similarity `≥ 0.35`, no date/schema errors, and 1:1 face similarity `≥ Threshold` (default `45%`). |
| **HUMAN_REVIEW** | Liveness passed, but 1:1 face similarity falls in the gray zone (`Threshold - 12% ≤ Sim < Threshold`) or an OCR field triggers a low-confidence warning. |
| **REJECTED** | Insufficient head rotation (`< 20°`), identity swap detected across liveness frames (`< 0.35`), face count mismatch, or face similarity below `Threshold - 12%`. |