"""Train, export, and compare the Arabic OCR recognizer."""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

OCR_DIR = Path(__file__).resolve().parent
PROJECT_DIR = OCR_DIR.parents[1]
PADDLE_TOOLS = OCR_DIR / "PaddleOCR" / "training"
DEFAULT_RUN = OCR_DIR / "models_training" / "kyc_arabic"


def run_step(name, arguments, directory):
    print(f"\n{name}", flush=True)
    result = subprocess.run([sys.executable, *arguments], cwd=directory, check=False)
    if result.returncode:
        raise SystemExit(f"{name} failed (exit code {result.returncode}). See the output above.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--synthetic", type=Path, help="Dataset folder for the held-out comparison")
    parser.add_argument("--gpu", action="store_true", help="Train with a PaddlePaddle GPU build")
    parser.add_argument("--epochs", type=int, help="Override the number of training epochs")
    parser.add_argument("--skip-comparison", action="store_true", help="Stop after export so the models can be compared separately.",)
    args = parser.parse_args()
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")

    run_dir = args.run_dir.resolve()
    config = run_dir / "train.yaml"
    if not config.is_file():
        parser.error(f"Training configuration is missing: {config}")

    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    configured_dataset = settings["Train"]["synthetic"]["data_dir"]
    test_dataset = args.dataset.resolve() if args.dataset else (run_dir / configured_dataset).resolve()
    if not (test_dataset / "test.txt").is_file():
        parser.error(f"Test manifest is missing: {test_dataset / 'test.txt'}")

    train_source = (PADDLE_TOOLS / "train.py").read_text(encoding="utf-8")
    program_source = (PADDLE_TOOLS / "program.py").read_text(encoding="utf-8")

    if (
        "for parameter in model.backbone.parameters():" not in train_source
        or "parameter.stop_gradient = True" not in train_source
        or program_source.count("model.backbone.eval()") < 3
    ):
        parser.error("Apply the backbone freeze patch from Colab cell 3 first.")
    train = [str(PADDLE_TOOLS / "train.py"), "-c", config.name]
    overrides = []
    if args.gpu:
        import paddle

        if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
            parser.error("--gpu requires a PaddlePaddle GPU build and a visible CUDA device")
        overrides.append("Global.use_gpu=True")
    if args.epochs is not None:
        overrides.append(f"Global.epoch_num={args.epochs}")
    if overrides:
        train.extend(["-o", *overrides])
    run_step("1/3 Training OCR", train, run_dir)

    best_checkpoint = run_dir / "checkpoints" / "best_accuracy"
    if not best_checkpoint.with_suffix(".pdparams").is_file():
        raise SystemExit(f"Training finished without a best checkpoint at {best_checkpoint}.pdparams.")

    export_dir = run_dir / "inference"
    run_step(
        "2/3 Exporting OCR",
        [
            str(PADDLE_TOOLS / "export_model.py"), "-c", config.name, "-o",
            f"Global.pretrained_model={best_checkpoint}",
            f"Global.save_inference_dir={export_dir}",
        ],
        run_dir,
    )
    if args.skip_comparison:
        print(f"Export saved to {export_dir}")
        return
    comparison = [
        "-m", "training.training.compare_models", "--fine-tuned", str(export_dir),
        "--synthetic", str(test_dataset),
    ]
    run_step("3/3 Comparing OCR models", comparison, PROJECT_DIR)


if __name__ == "__main__":
    main()
