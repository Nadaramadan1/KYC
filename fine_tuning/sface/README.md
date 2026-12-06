# Fine-tune SFace for face verification

The model compares two aligned face images using cosine similarity between their 128-dimensional embeddings. Training begins with the original OpenCV SFace ONNX weights and the existing noisy LFW photo pairs. The [split manifest](training/verification_splits.json) assigns identities to train, validation and test.

## What changes during training

YuNet locates the faces. OpenCV aligns each crop and caches features from the frozen SFace backbone. PyTorch updates the final linear projection using same-identity pairs and hard negatives mined from other training identities. The notebook selects an epoch on validation and writes its projection weights back into an ONNX model that the demo can load.

Choose a [notebook for your environment](../README.md). The last cell saves `fine_tuned_sface.onnx`, `metrics.json` and `parity.npz`. The parity fixture provides example inputs and expected embeddings for checking the export.

## Compare the shipped models

With the face dataset in `fine_tuning/sface/dataset/`, run this command from the project root:

```bash
python -m fine_tuning.sface.training.compare_models \
  --fine-tuned models/face/fine_tuned_sface.onnx
```

The command evaluates the original and fine-tuned ONNX files on the same aligned pairs. Read accuracy alongside false acceptance and false rejection rates. The test pairs compare photos from noisy LFW; performance on ID portraits paired with selfie video frames requires a separate evaluation on that input type.
