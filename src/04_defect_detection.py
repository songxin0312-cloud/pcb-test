"""读取 YOLO 标注并在原图上画出缺陷真值框（教学/核对示例）。"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from common import add_image_args, load_class_names, resolve_dataset, resolve_image_arg


def guess_label_path(image_path: Path, dataset: Path) -> Path | None:
    """根据图片路径推断对应的标签文件。"""
    parts = image_path.resolve().parts
    for split in ("train", "val", "test"):
        if split in parts:
            base = Path(*parts[: parts.index(split) + 1])
            candidate = base / "labels" / f"{image_path.stem}.txt"
            if candidate.is_file():
                return candidate
    for split in ("train", "val", "test"):
        candidate = dataset / split / "labels" / f"{image_path.stem}.txt"
        if candidate.is_file():
            return candidate
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize YOLO ground-truth boxes on a PCB image")
    add_image_args(parser, "带 YOLO 标签的图片")
    args = parser.parse_args()

    image_path = resolve_image_arg(args)
    if image_path is None:
        parser.error("Image not found; pass --image or check --dataset")

    dataset = resolve_dataset(args.dataset)
    label_path = guess_label_path(image_path, dataset)
    if label_path is None:
        parser.error(f"No matching YOLO label for {image_path.name}")

    class_names = load_class_names(dataset / "data.yaml")
    labels = label_path.read_text(encoding="utf-8").splitlines()
    print("Image:", image_path)
    print("Label:", label_path)
    print("YOLO labels:")
    for label in labels:
        print(" ", label.strip())

    img = cv2.imread(str(image_path))
    if img is None:
        parser.error(f"Image could not be loaded: {image_path}")

    height, width = img.shape[:2]
    for label in labels:
        parts = label.strip().split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        x_center, y_center, box_w, box_h = map(float, parts[1:])
        x1 = int((x_center - box_w / 2) * width)
        y1 = int((y_center - box_h / 2) * height)
        x2 = int((x_center + box_w / 2) * width)
        y2 = int((y_center + box_h / 2) * height)

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            img,
            class_names.get(class_id, f"class_{class_id}"),
            (x1, max(15, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2,
        )

    if not args.no_show:
        cv2.imshow("PCB Training Image", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
