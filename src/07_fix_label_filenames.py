"""兼容入口：等价于 `python src/06_verify_filename_fix.py --apply`。"""

from __future__ import annotations

import argparse
from importlib import import_module

from common import add_dataset_arg, resolve_dataset

fixer = import_module("06_verify_filename_fix")


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply safe label filename repairs")
    add_dataset_arg(parser)
    args = parser.parse_args()

    dataset = resolve_dataset(args.dataset)
    if not dataset.is_dir():
        parser.error(f"Dataset directory not found: {dataset}")
    fixer.run(dataset, apply=True)


if __name__ == "__main__":
    main()
