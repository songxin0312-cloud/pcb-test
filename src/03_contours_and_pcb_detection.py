"""用边缘与轮廓找出 PCB 区域（传统视觉示例）。"""

from __future__ import annotations

import argparse

import cv2

from common import PROJECT_ROOT, add_image_args, resolve_image_arg


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the PCB region with contours")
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

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print("Contours Found:", len(contours))
    if not contours:
        parser.error("No contours found; try adjusting Canny thresholds")

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    result = image.copy()
    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.drawContours(result, [largest_contour], -1, (255, 0, 0), 2)

    output_folder = PROJECT_ROOT / "images"
    output_folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_folder / "pcb_detected.jpg"), result)
    print("Saved:", output_folder / "pcb_detected.jpg")

    if not args.no_show:
        cv2.imshow("Original", image)
        cv2.imshow("Edges", edges)
        cv2.imshow("PCB Detection", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
