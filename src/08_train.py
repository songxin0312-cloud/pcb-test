"""在 PCB 缺陷数据集上训练 YOLO 模型。"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from common import (
    DEFAULT_PRETRAINED,
    PROJECT_ROOT,
    add_dataset_arg,
    ensure_training_yaml,
    get_device,
    resolve_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO on the PCB defect dataset")
    add_dataset_arg(parser)
    parser.add_argument("--model", default=DEFAULT_PRETRAINED, help="Pretrained weights name or path")
    parser.add_argument("--data", default=None, help="Explicit data.yaml (overrides --dataset)")
    parser.add_argument("--name", default="pcb_yolo_30epochs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8, help="RTX 3060 6GB 建议 4~8")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="'auto' 自动选择 CUDA 或 CPU")
    parser.add_argument("--fraction", type=float, default=1.0, help="Use part of the train set (quick checks)")
    parser.add_argument("--copy-paste", type=float, default=0.0, help="Copy-paste augmentation for tiny defects, e.g. 0.1")
    parser.add_argument("--close-mosaic", type=int, default=0, help="Disable mosaic in the last N epochs, e.g. 10")
    parser.add_argument("--cache", choices=["none", "disk", "ram"], default="none", help="Cache images for faster epochs")
    args = parser.parse_args()

    dataset = resolve_dataset(args.dataset)
    if not dataset.is_dir():
        parser.error(f"Dataset directory not found: {dataset}")

    data_yaml = Path(args.data) if args.data else ensure_training_yaml(dataset)
    device = get_device(args.device)
    close_mosaic = min(args.close_mosaic, max(0, args.epochs - 1))
    cache = {"none": False, "disk": "disk", "ram": "ram"}[args.cache]

    print("=" * 50)
    print("TRAINING")
    print("=" * 50)
    print("Dataset      :", dataset)
    print("Data yaml    :", data_yaml)
    print("Model        :", args.model)
    print("Device       :", device)
    print(f"Epochs/Batch : {args.epochs} / {args.batch} @ {args.imgsz}")
    print(f"Augmentation : copy_paste={args.copy_paste}, close_mosaic={close_mosaic}, cache={args.cache}")
    print("Run          :", PROJECT_ROOT / "runs" / args.name)

    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=device,
        fraction=args.fraction,
        copy_paste=args.copy_paste,
        close_mosaic=close_mosaic,
        cache=cache,
        project=str(PROJECT_ROOT / "runs"),
        name=args.name,
    )

    print("\nBest weights:", PROJECT_ROOT / "runs" / args.name / "weights" / "best.pt")


if __name__ == "__main__":
    main()
