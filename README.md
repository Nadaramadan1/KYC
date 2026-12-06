# Egyptian ID and selfie verification

This educational KYC demo reads Arabic text from an ID image, compares the portrait with the first frame of a selfie video, and checks how the face and head pose change in later frames. It prints observations for a reviewer. The two models fine-tuned in this project are the Arabic text recognizer and the SFace embedding model.

## Run the sample

From the repository root, use a Python 3.12 environment with PaddlePaddle, PaddleOCR, OpenCV and MediaPipe. On Apple Silicon, a fresh environment can be set up with:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install paddlepaddle==3.3.1 paddleocr==3.8.0 opencv-contrib-python==4.10.0.84 mediapipe==1.3.0
python main.py
```

The sample inputs are `data/samples/id_card.png` and `data/samples/selfie.mp4`. To try another pair, change the two input paths at the top of [main.py](main.py). The demo uses the exported weights in [models](models/) and runs independently of the training ZIPs.

| Stage | What to look for in the terminal |
| --- | --- |
| Arabic OCR | Recognized text and confidence from the ID image |
| Face detection | YuNet face counts for the ID and first video frame. The program stops if either count differs from one. |
| Face verification | Cosine similarity between the two aligned SFace embeddings |
| Video checks | Identity consistency across later frames and head movement relative to the first usable pose |

## Team guides

- [Arabic OCR](fine_tuning/paddleocr/README.md) covers synthetic card generation, recognition training and held-out evaluation.
- [SFace](fine_tuning/sface/README.md) explains the face pairs, the trainable projection and the model comparison.
- [Training environments](fine_tuning/README.md) lists the six notebooks, required inputs and export locations.
