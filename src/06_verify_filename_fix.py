"""预演或执行标签文件名修复（_256.txt -> _600.txt）。

默认只预演，不修改任何文件；加 --apply 才会真正改名。
只有某个 split 的所有不匹配项都能安全一一映射时，才处理该 split。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import add_dataset_arg, list_images, resolve_dataset, split_paths

SPLITS = ("train", "val", "test")


def build_plan(dataset: Path, split: str) -> dict:
    images_dir, labels_dir = split_paths(dataset, split)
    image_names = {p.stem for p in list_images(images_dir)}
    label_names = {p.stem for p in labels_dir.glob("*.txt")} if labels_dir.is_dir() else set()

    unmatched_images = image_names - label_names
    unmatched_labels = label_names - image_names

    mappings: list[tuple[Path, Path]] = []
    unsafe: list[str] = []
    used_old: set[str] = set()

    for image_name in sorted(unmatched_images):
        if not image_name.endswith("_600"):
            unsafe.append(image_name)
            continue

        expected_old = image_name[:-4] + "_256"
        if expected_old not in unmatched_labels or expected_old in used_old:
            unsafe.append(image_name)
            continue

        destination = labels_dir / f"{image_name}.txt"
        if destination.exists():
            unsafe.append(image_name)
            continue

        used_old.add(expected_old)
        mappings.append((labels_dir / f"{expected_old}.txt", destination))

    safe = (
        not unsafe
        and len(mappings) == len(unmatched_images)
        and len(mappings) == len(unmatched_labels)
    )
    return {
        "split": split,
        "unmatched_images": len(unmatched_images),
        "unmatched_labels": len(unmatched_labels),
        "mappings": mappings,
        "unsafe": unsafe,
        "safe": safe,
    }


def run(dataset: Path, apply: bool = False) -> int:
    total = 0
    for split in SPLITS:
        plan = build_plan(dataset, split)
        print("\n" + "=" * 55)
        print(f"{'APPLYING' if apply else 'VERIFYING'} {split.upper()}")
        print("=" * 55)
        print("Unmatched images :", plan["unmatched_images"])
        print("Unmatched labels :", plan["unmatched_labels"])
        print("Safe mappings    :", len(plan["mappings"]))
        print("Unsafe items     :", len(plan["unsafe"]))

        if not plan["safe"]:
            print("SAFETY CHECK FAILED - nothing changed in this split.")
            for name in plan["unsafe"][:10]:
                print("  UNSAFE:", name)
            continue

        if apply and plan["mappings"]:
            for old_path, new_path in plan["mappings"]:
                old_path.rename(new_path)
            print("Renamed labels   :", len(plan["mappings"]))
        elif plan["mappings"]:
            print("First 10 proposed fixes:")
            for old_path, new_path in plan["mappings"][:10]:
                print(f"  {old_path.name} -> {new_path.name}")

        total += len(plan["mappings"])

    action = "Total labels renamed" if apply else "Total labels ready to rename"
    print("\n" + "=" * 55)
    print("REPAIR COMPLETE" if apply else "DRY RUN COMPLETE")
    print(f"{action}: {total}")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview or apply safe label filename repairs")
    add_dataset_arg(parser)
    parser.add_argument("--apply", action="store_true", help="Actually rename label files (default: dry run)")
    args = parser.parse_args()

    dataset = resolve_dataset(args.dataset)
    if not dataset.is_dir():
        parser.error(f"Dataset directory not found: {dataset}")
    run(dataset, apply=args.apply)


if __name__ == "__main__":
    main()
