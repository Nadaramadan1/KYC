# VeriTrust | End-to-End E-KYC & Identity Verification Engine

**VeriTrust** is an AI-powered Electronic Know Your Customer (E-KYC) web application that automates identity verification through active 3D head-pose liveness detection, Arabic/English document OCR, logical date consistency validation, 1:1 biometric face matching, and a human-in-the-loop compliance review queue.

**Live Demo:** [VeriTrust on Hugging Face Spaces](https://nadaramadan10-veritrust-ekyc.hf.space)

---

## Key Features

- **Active 3D Head-Pose Liveness Detection:** Real-time interactive challenge-response (`Center → Right → Left`) measuring 3D yaw angles and enforcing a minimum $20^\circ$ rotation range alongside temporal face consistency checks across frames to prevent replay and identity-swap attacks.
- **Egyptian National ID OCR & Preprocessing:** Custom image preprocessing pipeline (bicubic upscaling, LAB-space CLAHE contrast enhancement, and gentle unsharp masking) designed to suppress security guilloche background patterns before running PaddleOCR (`PP-OCRv5`).
- **Domain-Specific Post-Processing & Date Consistency:** Normalizes Eastern Arabic numerals (`٠-٩`), filters decorative emblem/barcode artifacts, corrects common Arabic character confusions, and validates calendar bounds and document expiration dates.
- **1:1 Biometric Face Verification:** Detects and aligns facial landmarks using **YuNet** and extracts 128-D embeddings via **SFace** to compute cosine similarity between the ID portrait and the live selfie against a configurable decision threshold.
- **Risk-Based Decision Engine & Compliance Queue:** Automatically routes sessions into `VERIFIED`, `HUMAN_REVIEW` (gray-zone similarity or low-confidence fields), or `REJECTED`, complete with a live analyst review queue and downloadable JSON audit reports.

---

## System Architecture & Pipeline

```text
[User Browser (WebRTC Camera / ID Upload)]
                    │
                    ▼
        ┌───────────────────────┐
        │   FastAPI Backend     │
        └───────────┬───────────┘
                    │
    ┌───────────────┼────────────────┬────────────────────┐
    ▼               ▼                ▼                    ▼
[3D Liveness]   [ID Preprocessing] [1:1 Face Match]   [Temporal Check]
 MediaPipe       CLAHE + Sharpen    YuNet + SFace      SFace Across
 FaceLandmarker  + PaddleOCR v5     Cosine Similarity  Liveness Frames
    │               │                │                    │
    └───────────────┴────────────────┴────────────────────┘
                                     │
                                     ▼
                    ┌────────────────────────────────┐
                    │   Policy & Consistency Engine  │
                    └──────┬─────────────────┬───────┘
                           ▼                 ▼
                    [Auto Decision]   [Compliance Queue]
                 (Verified/Rejected)  (Human-in-the-Loop)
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
| **VERIFIED** | Liveness yaw range $\ge 20^\circ$, temporal face similarity $\ge 0.35$, no date/schema errors, and 1:1 face similarity $\ge \text{Threshold}$ (default `45%`). |
| **HUMAN_REVIEW** | Liveness passed, but 1:1 face similarity falls in the gray zone ($\text{Threshold} - 12\% \le \text{Sim} < \text{Threshold}$) or an OCR field triggers a low-confidence warning. |
| **REJECTED** | Insufficient head rotation ($< 20^\circ$), identity swap detected across liveness frames ($< 0.35$), face count mismatch, or face similarity below $\text{Threshold} - 12\%$. |