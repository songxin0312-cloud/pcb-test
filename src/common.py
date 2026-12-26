"""项目共享配置与工具函数。

集中管理数据集路径、类别名、设备选择以及 data.yaml 兼容性处理，
避免每个脚本重复硬编码路径。
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 可用环境变量 PCB_DATASET 覆盖；默认指向本机 Kaggle PCB 数据集
DEFAULT_DATASET = Path(os.environ.get("PCB_DATASET", r"E:\james\数据\dataset"))
DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "pcb_yolo_30epochs-2" / "weights" / "best.pt"
DEFAULT_PRETRAINED = "yolo26n.pt"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_NAMES = {
    0: "mouse_bite",
    1: "spur",
    2: "missing_hole",
    3: "short",
    4: "open_circuit",
    5: "spurious_copper",
}


def resolve_dataset(dataset: str | Path | None = None) -> Path:
    """把数据集路径规范化为绝对路径，相对路径优先按项目根目录解析。"""
    path = Path(dataset) if dataset else DEFAULT_DATASET
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        path = candidate if candidate.exists() else path.resolve()
    return path


def split_paths(dataset: Path, split: str) -> tuple[Path, Path]:
    """返回指定 split 的 images / labels 目录。"""
    base = dataset / split
    images = base / "images"
    labels = base / "labels"
    if images.is_dir() and labels.is_dir():
        return images, labels
    return base, base


def list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_data_yaml(yaml_path: Path) -> dict:
    """只依赖标准库解析 YOLO data.yaml 的常用字段（path/train/val/test/names）。"""
    result: dict = {}
    current_key = None
    names: dict[int, str] = {}
    inline_names: list[str] | None = None

    for raw_line in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if not raw_line.startswith((" ", "\t")) and ":" in line:
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            current_key = key
            if key == "names" and value:
                if value.startswith("[") and value.endswith("]"):
                    inline_names = [
                        item.strip().strip("'\"")
                        for item in value[1:-1].split(",")
                        if item.strip()
                    ]
                else:
                    result[key] = value
            elif key in {"path", "train", "val", "test"} and value:
                result[key] = value.strip("'\"")
            continue

        if current_key == "names" and ":" in line:
            key, value = line.split(":", 1)
            try:
                names[int(key.strip())] = value.strip().strip("'\"")
            except ValueError:
                continue

    if inline_names is not None:
        names = {i: name for i, name in enumerate(inline_names)}
    if names:
        result["names"] = names
    return result


def load_class_names(data_yaml: Path | None = None) -> dict[int, str]:
    """从 data.yaml 读取类别名；失败时回退到内置类别表。"""
    if data_yaml and data_yaml.is_file():
        parsed = parse_data_yaml(data_yaml)
        names = parsed.get("names")
        if isinstance(names, dict) and names:
            return {int(k): str(v) for k, v in names.items()}
    return dict(CLASS_NAMES)


def ensure_training_yaml(dataset: Path) -> Path:
    """返回 Ultralytics 可直接使用的 data.yaml。

    Kaggle 下载的原始 data.yaml 常写成 `path: ../pcb-defect-dataset` 和
    `train: train`，当数据集放在别的目录时会失效。这里先检测原文件是否可用，
    不可用则在 runs/ 下生成一份使用绝对路径的规范配置，不改动用户的数据集。
    """
    original = dataset / "data.yaml"
    if original.is_file():
        cfg = parse_data_yaml(original)
        base = dataset / cfg["path"] if cfg.get("path") else dataset
        if not base.is_absolute():
            base = (original.parent / base).resolve()
        splits_ok = all(
            (base / cfg[key]).is_dir()
            for key in ("train", "val")
            if key in cfg
        )
        if splits_ok:
            return original

    names = load_class_names(original if original.is_file() else None)
    lines = [f"path: {dataset.as_posix()}"]
    for split in ("train", "val", "test"):
        folder = dataset / split / "images"
        if folder.is_dir():
            lines.append(f"{split}: {folder.as_posix()}")
    lines.append("")
    lines.append("names:")
    for class_id in sorted(names):
        lines.append(f"  {class_id}: {names[class_id]}")

    output = PROJECT_ROOT / "runs" / "data.yaml"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def get_device(device: str = "auto") -> str:
    """auto 模式下自动选择 CUDA 0 或 CPU。"""
    if device != "auto":
        return device
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def default_sample_image(dataset: Path) -> Path | None:
    """为 OpenCV 示例脚本挑选一张示例图片。"""
    images_dir, _ = split_paths(dataset, "train")
    preferred = images_dir / "l_light_01_missing_hole_01_1_600.jpg"
    if preferred.is_file():
        return preferred
    found = list_images(images_dir)
    return found[0] if found else None


def add_dataset_arg(parser, description: str = "数据集根目录（含 train/val/test 与 data.yaml）") -> None:
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help=f"{description}；默认 %(default)s，可用环境变量 PCB_DATASET 覆盖",
    )


def add_image_args(parser, description: str = "输入图片路径") -> None:
    add_dataset_arg(parser, "数据集根目录（用于定位默认示例图）")
    parser.add_argument("--image", default=None, help=f"{description}；不传则自动取 train 中的示例图")
    parser.add_argument("--no-show", action="store_true", help="不弹出 OpenCV 窗口（适合无头环境）")


def resolve_image_arg(args) -> Path | None:
    """从 --image 或数据集默认示例图中解析出图片路径。"""
    if args.image:
        path = Path(args.image)
        return path if path.is_file() else None
    return default_sample_image(resolve_dataset(args.dataset))
