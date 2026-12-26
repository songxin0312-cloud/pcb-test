"""评估训练好的模型，输出总体/逐类指标、图表与 CSV 报告。"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ultralytics import YOLO

from common import (
    DEFAULT_WEIGHTS,
    PROJECT_ROOT,
    add_dataset_arg,
    ensure_training_yaml,
    get_device,
    resolve_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained model on a dataset split")
    add_dataset_arg(parser)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--data", default=None, help="Explicit data.yaml (overrides --dataset)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--name", default="pcb_eval_test")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        parser.error(f"Weights not found: {weights} (先运行 08_train.py 或传 --weights)")

    dataset = resolve_dataset(args.dataset)
    data_yaml = Path(args.data) if args.data else ensure_training_yaml(dataset)
    device = get_device(args.device)

    print("=" * 50)
    print(f"EVALUATING ON {args.split.upper()}")
    print("=" * 50)
    print("Weights  :", weights)
    print("Data yaml:", data_yaml)
    print("Device   :", device)

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        project=str(PROJECT_ROOT / "runs"),
        name=args.name,
        workers=2,
    )

    precision, recall, map50, map50_95 = metrics.mean_results()
    print("\n" + "=" * 50)
    print("OVERALL")
    print("=" * 50)
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"mAP50     : {map50:.4f}")
    print(f"mAP50-95  : {map50_95:.4f}")

    rows = metrics.summary()
    print("\n" + "=" * 50)
    print("PER CLASS")
    print("=" * 50)
    print(f"{'Class':<17}{'Inst':>6}{'P':>8}{'R':>8}{'mAP50':>8}{'50-95':>8}")
    for row in rows:
        print(
            f"{row['Class']:<17}{int(row['Instances']):>6}"
            f"{row['Box-P']:>8.3f}{row['Box-R']:>8.3f}"
            f"{row['mAP50']:>8.3f}{row['mAP50-95']:>8.3f}"
        )

    report_folder = PROJECT_ROOT / "src" / "reports"
    report_folder.mkdir(parents=True, exist_ok=True)
    report_path = report_folder / f"{args.name}_per_class.csv"
    with open(report_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nPlots saved to :", metrics.save_dir)
    print("CSV saved to   :", report_path)


if __name__ == "__main__":
    main()
