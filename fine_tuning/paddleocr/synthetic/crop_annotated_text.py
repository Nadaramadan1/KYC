import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "synthetic"
OUTPUT = ROOT / "text_crops"


def main():
    OUTPUT.mkdir(exist_ok=False)

    for split in ("train", "val", "test"):
        (OUTPUT / split).mkdir()
        count = 0

        with (SOURCE / f"{split}.txt").open(encoding="utf-8") as labels:
            with (OUTPUT / f"{split}.txt").open("w", encoding="utf-8") as manifest:
                for row in labels:
                    image_path, annotation_json = row.rstrip("\n").split("\t", 1)

                    with Image.open(SOURCE / image_path) as image:
                        for index, annotation in enumerate(json.loads(annotation_json)):
                            xs, ys = zip(*annotation["points"])
                            box = (min(xs), min(ys), max(xs), max(ys))
                            crop = image.crop(box)

                            filename = f"{Path(image_path).stem}_line_{index:02d}.png"
                            crop_path = Path(split) / filename
                            crop.save(OUTPUT / crop_path)

                            transcription = annotation["transcription"]
                            manifest.write(f"{crop_path.as_posix()}\t{transcription}\n")
                            count += 1

        print(f"{split}: {count} text-line crops")


if __name__ == "__main__":
    main()