"""灰度化、高斯模糊与 Canny 边缘检测（OpenCV 基础示例）。"""

from __future__ import annotations

import argparse

import cv2

from common import PROJECT_ROOT, add_image_args, resolve_image_arg


def main() -> None:
    parser = argparse.ArgumentParser(description="Grayscale, Gaussian blur and Canny edge detection")
    add_image_args(parser, "要处理的 PCB 图片")
    args = parser.parse_args()

    image_path = resolve_image_arg(args)
    if image_path is None:
        parser.error("Image not found; pass --image or check --dataset")

    image = cv2.imread(str(image_path))
    if image is None:
        parser.error(f"Image could not be loaded: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    output_folder = PROJECT_ROOT / "images"
    output_folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_folder / "gray.jpg"), gray)
    cv2.imwrite(str(output_folder / "blur.jpg"), blur)
    cv2.imwrite(str(output_folder / "edges.jpg"), edges)
    print("Images saved to:", output_folder)

    if not args.no_show:
        cv2.imshow("Original", image)
        cv2.imshow("Gray", gray)
        cv2.imshow("Blur", blur)
        cv2.imshow("Edges", edges)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
