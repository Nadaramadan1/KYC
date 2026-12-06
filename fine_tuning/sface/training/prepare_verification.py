"""Build identity-disjoint verification pairs from the KYC face archive."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = HERE / "generated_cards.zip"
DEFAULT_OUTPUT = HERE / "verification_splits.json"


def build_splits(archive, seed):
    people = defaultdict(list)
    with ZipFile(archive) as images:
        for name in images.namelist():
            path = PurePosixPath(name)
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                people[str(path.parent)].append(name)
    groups = [tuple(sorted(people[key])) for key in sorted(people)]
    if len(groups) < 20 or any(len(group) != 2 for group in groups):
        raise ValueError("Expected at least 20 identity folders with exactly two images each.")
    random.Random(seed).shuffle(groups)
    train_end = len(groups) * 8 // 10
    val_end = len(groups) * 9 // 10
    return {
        "train": groups[:train_end],
        "val": groups[train_end:val_end],
        "test": groups[val_end:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    splits = build_splits(args.archive, args.seed)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(splits, handle, indent=2)
    for name, groups in splits.items():
        print(f"{name}: {len(groups)} identities, {2 * len(groups)} images")


if __name__ == "__main__":
    main()
