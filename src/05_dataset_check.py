"""校验数据集的图片/标签配对与 YOLO 标注合法性。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common import add_dataset_arg, list_images, load_class_names, resolve_dataset, split_paths

SPLITS = ("train", "val", "test")


def check_split(dataset: Path, split: str, class_names: dict[int, str]) -> dict:
    images_dir, labels_dir = split_paths(dataset, split)
    images = list_images(images_dir)
    labels = sorted(labels_dir.glob("*.txt")) if labels_dir.is_dir() else []

    image_names = {p.stem for p in images}
    label_names = {p.stem for p in labels}
    no_label = image_names - label_names
    no_image = label_names - image_names

    invalid: list[tuple[str, int, str]] = []
    class_counts: dict[int, int] = {}
    max_class_id = max(class_names) if class_names else -1

    for label_file in labels:
        for line_no, line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                invalid.append((label_file.name, line_no, "Wrong number of values"))
                continue
            try:
                class_id = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                invalid.append((label_file.name, line_no, "Non-numeric value"))
                continue

            if class_id not in class_names or class_id < 0 or class_id > max_class_id:
                invalid.append((label_file.name, line_no, f"Invalid class ID {class_id}"))

            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                invalid.append((label_file.name, line_no, "Coordinates out of [0, 1]"))
            elif x - w / 2 < 0 or x + w / 2 > 1 or y - h / 2 < 0 or y + h / 2 > 1:
                invalid.append((label_file.name, line_no, "Box extends beyond image"))

            class_counts[class_id] = class_counts.get(class_id, 0) + 1

    print("\n" + "=" * 50)
    print(f"CHECKING: {split.upper()}")
    print("=" * 50)
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Images without label:", len(no_label))
    print("Labels without image:", len(no_image))

    if no_label:
        print("First 10 images without matching labels:")
        for name in sorted(no_label)[:10]:
            print("  IMAGE :", name)
    if no_image:
        print("First 10 labels without matching images:")
        for name in sorted(no_image)[:10]:
            print("  LABEL :", name)

    print("\nDefects per class:")
    for class_id in sorted(class_counts):
        name = class_names.get(class_id, f"class_{class_id}")
        print(f"  {class_id} {name:<17}: {class_counts[class_id]}")

    print("\nInvalid annotations:", len(invalid))
    for problem in invalid[:10]:
        print(" ", problem)

    return {
        "images": len(images),
        "labels": len(labels),
        "no_label": len(no_label),
        "no_image": len(no_image),
        "invalid": len(invalid),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate YOLO dataset images, labels and annotations")
    add_dataset_arg(parser)
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 when problems are found")
    args = parser.parse_args()

    dataset = resolve_dataset(args.dataset)
    if not dataset.is_dir():
        parser.error(f"Dataset directory not found: {dataset}")

    class_names = load_class_names(dataset / "data.yaml")
    print(f"Dataset : {dataset}")
    print(f"Classes : {class_names}")

    summaries = [check_split(dataset, split, class_names) for split in SPLITS]
    print("\nDataset check finished.")
    total_problems = sum(
        s["no_label"] + s["no_image"] + s["invalid"] for s in summaries
    )
    print("Total problems:", total_problems)

    if args.strict and total_problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
