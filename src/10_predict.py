"""对单张图片或整个文件夹做批量缺陷检测，输出标注图、检测明细与按图汇总。"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

from common import CLASS_NAMES, DEFAULT_WEIGHTS, PROJECT_ROOT, get_device, load_class_names


def parse_conf_by_class(spec: str | None) -> dict[str, float]:
    """解析 'spur=0.45,short=0.3' 形式的按类别置信度阈值。"""
    thresholds: dict[str, float] = {}
    if not spec:
        return thresholds
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid class threshold '{item}', expected 'class=float'")
        name, value = item.split("=", 1)
        name = name.strip()
        thresholds[name] = float(value.strip())
    return thresholds


def confidence_for(class_name: str, global_conf: float, per_class: dict[str, float]) -> float:
    return per_class.get(class_name, global_conf)


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect PCB defects in an image or a folder of images")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--source", default=r"E:\james\数据\dataset\test\images")
    parser.add_argument("--output", default=None, help="Output folder (default: runs/predictions)")
    parser.add_argument("--conf", type=float, default=0.25, help="Global confidence threshold")
    parser.add_argument(
        "--conf-by-class",
        default=None,
        help="Per-class confidence overrides, e.g. 'spur=0.45,spurious_copper=0.35'",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        parser.error(f"Weights not found: {weights} (先运行 08_train.py 或传 --weights)")

    try:
        per_class_conf = parse_conf_by_class(args.conf_by_class)
    except ValueError as exc:
        parser.error(str(exc))

    device = get_device(args.device)
    output_folder = Path(args.output) if args.output else Path("runs") / "predictions"
    output_folder.mkdir(parents=True, exist_ok=True)

    # 预测阶段用最低阈值召回全部候选，再逐框按类别阈值过滤
    predict_conf = min([args.conf, *per_class_conf.values()]) if per_class_conf else args.conf

    print("=" * 50)
    print("PREDICTING")
    print("=" * 50)
    print("Weights      :", weights)
    print("Source       :", args.source)
    print("Output       :", output_folder)
    print("Device       :", device)
    print(f"Confidence   : global={args.conf}, per_class={per_class_conf}, predict_floor={predict_conf}")

    model = YOLO(str(weights))
    fallback_yaml = PROJECT_ROOT / "runs" / "data.yaml"
    fallback_names = load_class_names(fallback_yaml if fallback_yaml.is_file() else None)

    detections: list[dict] = []
    image_counts_by_name: list[tuple[str, Counter]] = []
    class_totals: Counter = Counter()
    image_count = 0
    defect_images = 0
    model_names: dict[int, str] | None = None

    results = model.predict(
        source=args.source,
        conf=predict_conf,
        imgsz=args.imgsz,
        device=device,
        stream=True,
        verbose=False,
    )

    for result in results:
        image_name = Path(result.path).name
        image_count += 1
        if model_names is None:
            model_names = {int(k): str(v) for k, v in result.names.items()}

        kept_indices: list[int] = []
        image_counts: Counter = Counter()
        for index, box in enumerate(result.boxes):
            class_id = int(box.cls[0])
            class_name = model_names.get(
                class_id, fallback_names.get(class_id, f"class_{class_id}")
            )
            confidence = float(box.conf[0])
            if confidence < confidence_for(class_name, args.conf, per_class_conf):
                continue
            kept_indices.append(index)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append({
                "image": image_name,
                "class": class_name,
                "confidence": round(confidence, 4),
                "x1": round(x1),
                "y1": round(y1),
                "x2": round(x2),
                "y2": round(y2),
            })
            image_counts[class_name] += 1
            class_totals[class_name] += 1

        # 让保存的标注图也只显示通过阈值的框
        if per_class_conf and len(kept_indices) != len(result.boxes):
            try:
                result.boxes = result.boxes[kept_indices]
            except Exception:
                pass

        result.save(filename=str(output_folder / image_name))

        if image_counts:
            defect_images += 1
        image_counts_by_name.append((image_name, image_counts))

    names = model_names or fallback_names or CLASS_NAMES
    ordered_classes = [names[i] for i in sorted(names)]
    per_image: list[dict] = []
    for image_name, image_counts in image_counts_by_name:
        row = {"image": image_name, "defect_count": sum(image_counts.values()),
               "result": "NG" if image_counts else "PASS"}
        for name in ordered_classes:
            row[name] = image_counts.get(name, 0)
        per_image.append(row)

    detections_path = output_folder / "detections.csv"
    with open(detections_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "class", "confidence", "x1", "y1", "x2", "y2"]
        )
        writer.writeheader()
        writer.writerows(detections)

    summary_path = output_folder / "summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image", "defect_count", "result", *ordered_classes]
        )
        writer.writeheader()
        writer.writerows(per_image)

    print("\nImages processed     :", image_count)
    print("Images with defects  :", defect_images, f"(NG {defect_images} / PASS {image_count - defect_images})")
    print("Total defects found  :", len(detections))
    print("Defects by class     :", dict(class_totals))
    print("Detections CSV       :", detections_path)
    print("Summary CSV          :", summary_path)


if __name__ == "__main__":
    main()
