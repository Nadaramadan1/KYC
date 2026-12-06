# Reproduce the training runs

Choose one notebook per model. Obtain the ZIP for that model from the team. Each bundle contains the training inputs, baseline weights and supporting code. Open the notebook from the repository to use the current setup cells.

| Model and required bundle | Colab | Kaggle | Apple Silicon Mac |
| --- | --- | --- | --- |
| Arabic OCR · `paddleocr_colab_file.zip` | [CUDA](paddleocr/paddleocr_colab.ipynb) | [CUDA](paddleocr/paddleocr_kaggle.ipynb) | [CPU](paddleocr/paddleocr_mac.ipynb) |
| SFace · `face_recognizer_colab_file.zip` | [CUDA](sface/face_recognizer_colab.ipynb) | [CUDA](sface/face_recognizer_kaggle.ipynb) | [Metal GPU](sface/face_recognizer_mac.ipynb) |

| Environment | Before running all cells | Where to find the export |
| --- | --- | --- |
| Colab | Upload the ZIP to **My Drive → DEPI - KYC**. Select an NVIDIA GPU and authorize Drive access. | The final cell prints a new directory in the same Drive folder. |
| Kaggle | Attach the training bundle as a private dataset. Enable Internet and select an NVIDIA GPU. | Download the export under `/kaggle/working` or save a notebook version with outputs. |
| Mac | Place the ZIP beside its notebook. Open it in the project using a native arm64 Python 3.12 kernel with internet access. | A new export directory in the track’s `local_runs/` folder. |

For the training method, evaluation commands and demo model paths, see [Arabic OCR](paddleocr/README.md) and [SFace](sface/README.md).
