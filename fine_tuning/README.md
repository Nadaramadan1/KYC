# Fine-tuning the KYC models

Choose a track to reproduce its training in Google Colab. Each ZIP contains the notebook, original model weights, training inputs, and project code needed by that notebook.

| Track | Notebook | Colab upload | Runtime |
| --- | --- | --- | --- |
| Arabic text recognition | [paddleocr_colab.ipynb](paddleocr/paddleocr_colab.ipynb) | [KYC_OCR_Colab.zip](paddleocr/paddleocr_colab_file.zip) | GPU |
| Face verification | [face_recognizer_colab.ipynb](sface/face_recognizer_colab.ipynb) | [face_colab.zip](sface/face_recognizer_colab_file.zip) | CPU or GPU |

## Run on Kaggle

Import [paddleocr_kaggle.ipynb](paddleocr/paddleocr_kaggle.ipynb) or [face_recognizer_kaggle.ipynb](sface/face_recognizer_kaggle.ipynb) into Kaggle. Obtain the corresponding training ZIP separately from the team and attach it as a private dataset using **Add Input**. Enable **Internet**, choose an NVIDIA GPU, and run all cells. The final cell prints the export directory under `/kaggle/working`. Save a notebook version with outputs or download the export before ending the session.

## Run in Colab

1. Create a folder named `DEPI - KYC` under **My Drive** and upload the ZIP for your track. Keep its filename and leave it compressed.
2. Open the corresponding notebook in Colab. For OCR, select **Runtime → Change runtime type → GPU**.
3. Run the cells in order and authorize Drive access when prompted. The last training or export cell prints the output folder in Drive.

## PaddleOCR

The team generated synthetic ID cards and cropped their annotated text fields. Each crop is one training example paired with its transcription. The [generation scripts](paddleocr/synthetic/) show how the dataset was built. The ZIP already includes the prepared crops and labels.

The notebook prepares a smaller Arabic recognition head from the original recognizer, freezes the backbone, checks validation accuracy, trains for one epoch, and exports the selected checkpoint. The dataset has 5,834 training crops, 725 validation crops, and 724 held-out test crops. Use exact-text accuracy and character error rate to compare recognizers on the test split.

To use a new export in the demo, copy its three inference files into `models/ocr/fine_tuned_paddleocr/inference/` at the project root.

## SFace

This track starts with existing noisy LFW face photos. The [split manifest](sface/training/verification_splits.json) assigns identities to training, validation, and test sets. YuNet detects the faces, and SFace aligns them before feature extraction.

The notebook trains the final SFace projection using matching and nonmatching faces. It selects the checkpoint and threshold on validation, then compares both models on the same held-out photo pairs. The Drive output includes `fine_tuned_sface.onnx`, `metrics.json`, and `parity.npz` for checking exported embeddings.

To use a new export in the demo, copy `fine_tuned_sface.onnx` into `models/face/` at the project root.
