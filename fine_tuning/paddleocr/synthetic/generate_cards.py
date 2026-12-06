"""Render synthetic ID cards and write split manifests with text polygons."""

import csv
import json
import random
from collections import Counter

from PIL import Image, ImageEnhance, ImageFilter, features
import card_rendering as generator


VARIANT_COUNTS = {
    "clean": 100,
    "noisy_high": 150,
    "noisy_extreme": 150,
    "dark_high": 150,
    "dark_extreme": 150,
    "brightened_high": 150,
    "brightened_extreme": 150,
}

# Grain strength, blur radius, JPEG quality.
NOISY_SETTINGS = {
    "noisy_high": ((12, 22), (0.2, 0.5), (55, 80)),
    "noisy_extreme": ((25, 38), (0.5, 0.9), (35, 55)),
}

# Exposure multiplier, grain strength, JPEG quality.
DARK_SETTINGS = {
    "dark_high": ((0.42, 0.60), (2, 5), (55, 80)),
    "dark_extreme": ((0.24, 0.38), (3, 7), (40, 65)),
}

# Exposure multiplier, white blend, JPEG quality.
BRIGHT_SETTINGS = {
    "brightened_high": ((1.05, 1.20), (0.12, 0.25), (60, 85)),
    "brightened_extreme": ((1.20, 1.40), (0.28, 0.45), (45, 70)),
}


def apply_effect(image, variant, rng):
    if variant == "clean":
        return image

    if variant in NOISY_SETTINGS:
        grain, blur, quality = NOISY_SETTINGS[variant]
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(*blur)))
        image = generator.add_camera_noise(image, rng.uniform(*grain), rng)

    elif variant in DARK_SETTINGS:
        exposure, grain, quality = DARK_SETTINGS[variant]
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(*exposure))
        image = generator.add_camera_noise(image, rng.uniform(*grain), rng)

    elif variant in BRIGHT_SETTINGS:
        exposure, washout, quality = BRIGHT_SETTINGS[variant]
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(*exposure))
        white = Image.new("RGB", image.size, "white")
        image = Image.blend(image, white, rng.uniform(*washout))

    else:
        raise ValueError(f"Unknown image variant: {variant}")

    return generator.add_jpeg_artifacts(image, rng.randint(*quality))


def build_cards(rng):
    missing_fields = (
        [""] * 950
        + ["address"] * 20
        + ["full_name"] * 10
        + ["date_of_birth"] * 10
        + ["national_id"] * 10
    )
    rng.shuffle(missing_fields)

    variants = [
        variant
        for variant, count in VARIANT_COUNTS.items()
        for _ in range(count)
    ]
    rng.shuffle(variants)

    name_plan, address_plan = generator.make_content_plan(rng)
    test_ids = rng.sample(range(10**13), len(variants))

    cards = []
    for index, (missing_field, variant, test_id) in enumerate(
        zip(missing_fields, variants, test_ids, strict=True), start=1
    ):
        name_parts = 3 if missing_field == "full_name" else next(name_plan)
        address_lines = 1 if missing_field == "address" else next(address_plan)

        person = generator.generate_person(
            index, missing_field, test_id, rng, name_parts, address_lines
        )
        cards.append((index, person, variant))

    # Shuffle the full set before assigning any card to a split.
    rng.shuffle(cards)
    return cards


def split_by_variant(cards, rng):
    groups = {variant: [] for variant in VARIANT_COUNTS}
    splits = {"train": [], "val": [], "test": []}

    for card in cards:
        groups[card[2]].append(card)

    for group in groups.values():
        rng.shuffle(group)
        train_end = len(group) * 8 // 10
        val_end = train_end + len(group) // 10

        splits["train"].extend(group[:train_end])
        splits["val"].extend(group[train_end:val_end])
        splits["test"].extend(group[val_end:])

    for split_cards in splits.values():
        rng.shuffle(split_cards)

    return splits


def main():
    if not features.check_feature("raqm"):
        raise RuntimeError("Pillow needs RAQM support to render Arabic text.")

    rng = random.Random(generator.SEED)

    with Image.open(generator.TEMPLATE_PATH) as source:
        template = source.convert("RGB").resize(
            generator.IMAGE_SIZE,
            Image.Resampling.LANCZOS,
        )

    cards = build_cards(rng)
    splits = split_by_variant(cards, rng)

    output = generator.BASE / "synthetic"
    output.mkdir(exist_ok=False)
    records = []

    for split, split_cards in splits.items():
        (output / split).mkdir()
        counts = Counter()
        label_rows = []

        for index, person, variant in split_cards:
            filename = f"front_{index:05d}.png"
            relative_path = f"{split}/{filename}"
            image, annotations = generator.render_front(template, person, filename)
            image = apply_effect(image, variant, rng)
            image.save(output / relative_path)

            paddle_labels = [
                {
                    "transcription": annotation["transcription"],
                    "points": annotation["points"],
                }
                for annotation in annotations
            ]
            label_rows.append(
                f"{relative_path}\t"
                f"{json.dumps(paddle_labels, ensure_ascii=False)}\n"
            )

            records.append({
                "image_filename": relative_path,
                "split": split,
                "image_variant": variant,
                **person,
            })
            counts[variant] += 1

        (output / f"{split}.txt").write_text(
            "".join(sorted(label_rows)), encoding="utf-8"
        )
        print(f"\n{split}: {len(split_cards)} images")
        for variant in VARIANT_COUNTS:
            print(f"  {variant}: {counts[variant]}")

    with (output / "ground_truth.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"\nGenerated {len(records)} front images in {output}")


if __name__ == "__main__":
    main()