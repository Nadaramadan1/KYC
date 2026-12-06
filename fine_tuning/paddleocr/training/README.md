# Train Arabic OCR in Google Colab

Run each numbered block in a separate Colab cell. Enable a GPU runtime first. The notebook trains the recognition head while keeping the pretrained backbone and its BatchNorm statistics fixed. It saves the inference model to Drive for local comparison in PyCharm.

## Cell 1 — Mount Drive and unpack the training bundle

The bundle must contain a top-level `KYC/` directory. This cell accepts either of the archive names used for this project.

```python
from google.colab import drive
from pathlib import Path
import shutil

drive.mount("/content/drive")

drive_dir = Path("/content/drive/MyDrive/DEPI - KYC")
archive_names = ("paddleocr_colab_file.zip", "OCR_Colab.zip")
archive = next(
    (drive_dir / name for name in archive_names if (drive_dir / name).is_file()),
    None,
)
assert archive is not None, f"Upload your OCR ZIP to {drive_dir}"

shutil.unpack_archive(str(archive), "/content")
%cd /content/KYC
!nvidia-smi
```

## Cell 2 — Get PaddleOCR and install dependencies

```bash
%%bash
set -e
cd /content/KYC

checkout=training/training/PaddleOCR
git init -q "$checkout"
git -C "$checkout" fetch --depth 1 https://github.com/PaddlePaddle/PaddleOCR.git 5cf92330404ea5860077b488557bdce2268e980e
git -C "$checkout" checkout --detach FETCH_HEAD

python -m pip install paddlepaddle-gpu==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
python -m pip install paddleocr==3.8.0 -r "$checkout/requirements.txt"
python -c "import paddle; assert paddle.device.cuda.device_count() > 0; print('Ready to train on:', paddle.device.cuda.get_device_name(0))"
```

## Cell 3 — Apply the backbone freeze

```python
import os
import re
from pathlib import Path

ocr_dir = Path("/content/KYC/training/training")
run_dir = next(
    (p for p in (ocr_dir / "models_training/kyc_arabic", ocr_dir / "runs/kyc_arabic")
     if (p / "train.yaml").is_file()),
    None,
)
assert run_dir is not None, "Prepared train.yaml missing from the Colab bundle"
os.environ["KYC_OCR_RUN_DIR"] = str(run_dir)

tools = ocr_dir / "PaddleOCR/training"
train_file = tools / "train.py"
program_file = tools / "program.py"
train_source = train_file.read_text()
program_source = program_file.read_text()

freeze = (
    "    for parameter in model.backbone.parameters():\n"
    "        parameter.stop_gradient = True\n\n"
)
if freeze not in train_source:
    anchor = "    # build optim\n"
    assert train_source.count(anchor) == 1, "Unexpected train.py version"
    train_source = train_source.replace(anchor, freeze + anchor, 1)

if "model.backbone.eval()" not in program_source:
    program_source, count = re.subn(
        r"^([ ]*)model\.train\(\)$",
        r"\1model.train()\n\1model.backbone.eval()",
        program_source,
        flags=re.MULTILINE,
    )
    assert count == 3, "Unexpected program.py version"

smoke_flag = '                if os.environ.get("KYC_OCR_SMOKE") == "1":\n'
if smoke_flag not in program_source:
    anchor = "                logger.info(cur_metric_str)\n"
    assert program_source.count(anchor) == 1, "Validation log line not found"
    program_source = program_source.replace(
        anchor, anchor + smoke_flag + "                    return\n", 1
    )

train_file.write_text(train_source)
program_file.write_text(program_source)
print(f"Backbone freeze applied. Using {run_dir}")
```

## Cell 4 — Measure validation accuracy before training

```bash
%%bash
set -e
cd "${KYC_OCR_RUN_DIR:?Run cell 3 first}"

python ../../PaddleOCR/training/eval.py -c train.yaml -o \
  Global.use_gpu=True \
  Global.pretrained_model=initial
```

## Cell 5 — Check validation accuracy after four batches

```bash
%%bash
set -e
cd "${KYC_OCR_RUN_DIR:?Run cell 3 first}"

KYC_OCR_SMOKE=1 python ../../PaddleOCR/training/train.py -c train.yaml -o \
  Global.use_gpu=True \
  Global.epoch_num=1 \
  Global.pretrained_model=initial \
  Global.save_model_dir=checkpoints_frozen_smoke \
  'Global.eval_batch_step=[0,4]'
```

Compare the `acc` values from cells 4 and 5. Both use the same 725 validation crops. In the successful check, accuracy rose from 81.52% to 85.10%. If accuracy drops sharply, inspect the validation output before starting the full run.

## Cell 6 — Train one epoch and export to Drive

This starts from `initial.pdparams`, trains for one epoch, and exports the best validation checkpoint. For another experiment, choose fresh checkpoint and Drive output names so each export is easy to identify.

```bash
%%bash
set -e
cd "${KYC_OCR_RUN_DIR:?Run cell 3 first}"

python ../../PaddleOCR/training/train.py -c train.yaml -o \
  Global.use_gpu=True \
  Global.epoch_num=1 \
  Global.pretrained_model=initial \
  Global.save_model_dir=checkpoints_frozen_epoch1

test -s checkpoints_frozen_epoch1/best_accuracy.pdparams

export_dir="/content/drive/MyDrive/DEPI - KYC/ocr_frozen_epoch1/inference"
python ../../PaddleOCR/training/export_model.py -c train.yaml -o \
  Global.pretrained_model=checkpoints_frozen_epoch1/best_accuracy \
  "Global.save_inference_dir=$export_dir"

for file in inference.json inference.pdiparams inference.yml; do
  test -s "$export_dir/$file"
done
ls -lh "$export_dir"
```

## Compare the export locally

Download `ocr_frozen_epoch1/inference/` from Drive and place the three files directly in `tools/ocr_fine_tuning/models_training/ocr_frozen_epoch1/inference/`. Run `compare_models.py` in PyCharm with the KYC project's Python interpreter. The script compares both recognizers on the same 724 test crops and reports exact-match accuracy and character error rate.
