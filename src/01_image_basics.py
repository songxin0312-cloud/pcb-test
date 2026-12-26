"""读取 PCB 图片并打印尺寸信息（OpenCV 入门示例）。"""

from __future__ import annotations

import argparse

import cv2

from common import add_image_args, resolve_image_arg


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a PCB image and inspect its dimensions")
    add_image_args(parser, "要查看的 PCB 图片")
    args = parser.parse_args()

    image_path = resolve_image_arg(args)
    if image_path is None:
        parser.error("Image not found; pass --image or check --dataset")

    print("Loading image:", image_path)
    image = cv2.imread(str(image_path))
    if image is None:
        parser.error(f"Image could not be loaded: {image_path}")

    height, width, channels = image.shape
    print("\nImage Loaded Successfully!")
    print("----------------------------")
    print(f"Height       : {height}")
    print(f"Width        : {width}")
    print(f"Channels     : {channels}")
    print(f"Total Pixels : {height * width}")

    if not args.no_show:
        cv2.imshow("AI PCB Inspection System", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
