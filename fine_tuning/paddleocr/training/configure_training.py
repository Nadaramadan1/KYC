"""Configure Arabic PP-OCRv5 fine-tuning for a supplied recognition synthetic."""

import argparse
import copy
import math
import os
import sys
from pathlib import Path

import numpy as np
import paddle
import yaml
from bidi.algorithm import get_display
from PIL import Image

ROOT = Path(__file__).resolve().parent
PADDLE_OCR = ROOT / "PaddleOCR"
DEFAULT_DATA = ROOT.parent / "synthetic" / "text_crops"
DEFAULT_MODEL = ROOT.parents[2] / "models" / "ocr" / "arabic_PP-OCRv5_mobile_rec"
DEFAULT_DICT = PADDLE_OCR / "ppocr/utils/dict/ppocrv5_arabic_dict.txt"
CTC_WEIGHT = "head.ctc_head.fc.weight"
CTC_BIAS = "head.ctc_head.fc.bias"


def read_split(dataset, split):
    rows = []
    seen = set()
    manifest = dataset / f"{split}.txt"
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        image_name, separator, label = line.partition("\t")
        image = (dataset / image_name).resolve()
        if (
            not separator or not label.strip() or "\t" in label
            or not image.is_relative_to(dataset) or not image.is_file()
            or image in seen
        ):
            raise ValueError(f"{manifest}:{number}: invalid or duplicate crop entry")
        with Image.open(image) as crop:
            width, height = crop.size
        seen.add(image)
        rows.append((image, get_display(label), width / height))
    if not rows:
        raise ValueError(f"Empty manifest: {manifest}")
    return rows


def recover_export(source, architecture, classes):
    sys.path.insert(0, str(PADDLE_OCR))
    from ppocr.modeling.architectures import build_model

    exported = paddle.jit.load(str(source / "inference"))
    original = {
        tensor.name.removesuffix("_0"): tensor
        for tensor in exported.state_dict().values()
    }
    architecture["Head"]["out_channels_list"] = {
        "CTCLabelDecode": classes,
        "NRTRLabelDecode": classes + 3,
    }
    with paddle.utils.unique_name.guard():
        model = build_model(architecture)
        unfused = model.state_dict()
        for layer in model.sublayers():
            if hasattr(layer, "rep"):
                layer.rep()
    state = model.state_dict()
    required = [
        key for key in state if not key.startswith(("head.gtc_head.", "head.before_gtc."))
    ]
    recovered = {}
    for key in required:
        value = original.get(state[key].name)
        if value is None or value.shape != state[key].shape:
            raise ValueError(f"Cannot recover pretrained parameter: {key}")
        recovered[key] = value
    model.set_state_dict({**state, **recovered})
    model.eval()
    probe = paddle.to_tensor(
        np.random.default_rng(42).normal(size=(2, 3, 48, 320)).astype("float32")
    )
    with paddle.no_grad():
        np.testing.assert_allclose(
            model(probe).numpy(), exported(probe).numpy(), rtol=1e-4, atol=1e-5
        )
    training_state = {key: value for key, value in recovered.items() if key in unfused}
    for key, tensor in recovered.items():
        if not key.endswith(".reparam_conv.weight"):
            continue
        prefix = key.removesuffix(".reparam_conv.weight")
        training_state[f"{prefix}.conv_kxk.0.conv.weight"] = tensor
        for name, value in unfused.items():
            if not name.startswith(prefix + ".") or name in training_state:
                continue
            if name.endswith(".conv_kxk.0.bn.weight"):
                training_state[name] = paddle.ones_like(value) * (1.0 + 1e-5) ** 0.5
            elif name.endswith(".conv_kxk.0.bn.bias"):
                training_state[name] = recovered[f"{prefix}.reparam_conv.bias"]
            elif name.endswith("._variance"):
                training_state[name] = paddle.ones_like(value)
            else:
                training_state[name] = paddle.zeros_like(value)
    with paddle.utils.unique_name.guard():
        training_model = build_model(architecture)
    training_model.set_state_dict({**training_model.state_dict(), **training_state})
    training_model.eval()
    with paddle.no_grad():
        np.testing.assert_allclose(
            training_model(probe).numpy(), exported(probe).numpy(), rtol=1e-4, atol=1e-5
        )
    return training_state


def resize_head(state, original, target):
    old_tokens = ["<blank>", *original, " "]
    new_tokens = ["<blank>", *target, " "]
    weight = state[CTC_WEIGHT].numpy()
    bias = state[CTC_BIAS].numpy()
    if weight.shape != (120, len(old_tokens)) or bias.shape != (len(old_tokens),):
        raise ValueError("Checkpoint CTC dimensions do not match its character dictionary.")
    if old_tokens == new_tokens:
        return state

    old_indices = {token: index for index, token in enumerate(old_tokens)}
    rng = np.random.default_rng(42)
    limit = weight.shape[0] ** -0.5
    updated_weight = rng.uniform(
        -limit, limit, size=(weight.shape[0], len(new_tokens))
    ).astype(weight.dtype)
    updated_bias = np.zeros(len(new_tokens), dtype=bias.dtype)
    for index, token in enumerate(new_tokens):
        if token in old_indices:
            old_index = old_indices[token]
            updated_weight[:, index] = weight[:, old_index]
            updated_bias[index] = bias[old_index]

    # NRTR uses its own token-indexed embedding and classifier.
    state = {key: value for key, value in state.items() if not key.startswith("head.gtc_head.")}
    state[CTC_WEIGHT] = paddle.to_tensor(updated_weight)
    state[CTC_BIAS] = paddle.to_tensor(updated_bias)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", "--synthetic", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--source-dictionary", type=Path, default=DEFAULT_DICT)
    parser.add_argument("--output", type=Path, default=ROOT / "models_training" / "kyc_arabic")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument(
        "--dataset-alphabet", "--synthetic-alphabet", action="store_true",
        help="Limit the CTC output to train-set characters plus space and blank.",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a fresh output directory: {output}")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")

    dataset = args.dataset.resolve()
    splits = {split: read_split(dataset, split) for split in ("train", "val", "test")}
    image_sets = [{image for image, _, _ in rows} for rows in splits.values()]
    if sum(map(len, image_sets)) != len(set.union(*image_sets)):
        raise ValueError("An image path occurs in more than one split.")

    source = args.pretrained.resolve()
    if source.is_dir():
        metadata = yaml.safe_load((source / "inference.yml").read_text(encoding="utf-8"))
        original = metadata["PostProcess"]["character_dict"]
    else:
        original = args.source_dictionary.read_text(encoding="utf-8").splitlines()
    if any(len(c) != 1 or c == " " for c in original):
        raise ValueError("Expected a single-character dictionary, with space added by PaddleOCR.")

    train_chars = set("".join(label for _, label, _ in splits["train"])) - {" "}
    target = list(dict.fromkeys(
        c for c in original if not args.dataset_alphabet or c in train_chars
    ))
    target.extend(sorted(train_chars - set(target)))
    unknown = {
        c for _, label, _ in splits["val"] for c in label
    } - set(target) - {" "}
    if unknown:
        raise ValueError(f"Validation characters missing from the output alphabet: {sorted(unknown)!r}")

    rows = splits["train"] + splits["val"]
    max_length = max(len(label) for _, label, _ in rows) + 2
    # Use a common width for training, validation, and export, with room for CTC repeats.
    width = max(
        320,
        max(math.ceil(48 * ratio) for _, _, ratio in rows),
        max(8 * (len(label) + sum(a == b for a, b in zip(label, label[1:])))
            for _, label, _ in rows),
    )
    width = math.ceil(width / 8) * 8
    if width > 3200:
        raise ValueError(f"Crop width requirement exceeds the recognizer limit: {width}")

    config = yaml.safe_load((ROOT / "kyc_arabic_rec.yaml").read_text())
    config["Architecture"]["Head"]["head_list"][1]["NRTRHead"]["max_text_length"] = max_length
    if source.is_dir():
        state = recover_export(source, copy.deepcopy(config["Architecture"]), len(original) + 2)
    else:
        state = paddle.load(str(source))
    state = resize_head(state, original, target)

    output.mkdir(parents=True, exist_ok=False)
    (output / "characters.txt").write_text("\n".join(target) + "\n", encoding="utf-8")
    paddle.save(state, str(output / "initial.pdparams"))

    config["Global"].update(
        use_gpu=args.gpu, distributed=False, epoch_num=args.epochs,
        character_dict_path="characters.txt", pretrained_model="initial",
        save_model_dir="checkpoints", save_epoch_step=1,
        max_text_length=max_length, d2s_train_image_shape=[3, 48, width],
    )
    config["Optimizer"]["lr"].update(learning_rate=0.0001, warmup_epoch=0)
    steps = math.ceil(len(splits["train"]) / args.batch_size)
    config["Global"]["eval_batch_step"] = [0, steps]
    for key, split in (("Train", "train"), ("Eval", "val")):
        section = config[key]
        manifest = output / f"{split}.txt"
        manifest.write_text(
            "".join(f"{image.relative_to(dataset).as_posix()}\t{label}\n"
                    for image, label, _ in splits[split]),
            encoding="utf-8",
        )
        section["dataset"].update(
            data_dir=os.path.relpath(dataset, output), label_file_list=[manifest.name]
        )
        section["loader"].update(
            batch_size_per_card=args.batch_size, num_workers=0, drop_last=False,
            shuffle=key == "Train",
        )
    train = config["Train"]
    train["sampler"].update(scales=[[width, 48]], first_bs=args.batch_size, fix_bs=True)
    train["dataset"]["transforms"][1]["RecConAug"].update(
        max_text_length=max_length, image_shape=[48, width, 3]
    )
    config["Eval"]["dataset"]["transforms"][2]["RecResizeImg"]["image_shape"] = [3, 48, width]
    (output / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Configured {output}")
    print(f"Train/validation/test: {', '.join(str(len(splits[s])) for s in splits)} crops")
    print(f"CTC classes: {len(original) + 2} → {len(target) + 2}")
    print(f"Maximum label length: {max_length - 2}; input width: {width}")


if __name__ == "__main__":
    main()
