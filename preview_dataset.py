from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2


def read_class_name(data_yaml: Path) -> str:
    if not data_yaml.exists():
        return "object"
    for line in data_yaml.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("0:"):
            return stripped.split(":", 1)[1].strip()
    return "object"


def yolo_to_bbox(line: str, width: int, height: int):
    parts = line.split()
    if len(parts) != 5:
        return None
    _, x_center, y_center, box_width, box_height = map(float, parts)
    w = int(box_width * width)
    h = int(box_height * height)
    x = int(x_center * width - w / 2)
    y = int(y_center * height - h / 2)
    return x, y, w, h


def draw_label(image, label_path: Path, class_name: str):
    height, width = image.shape[:2]
    if not label_path.exists():
        return image

    for line in label_path.read_text(encoding="utf-8").splitlines():
        bbox = yolo_to_bbox(line, width, height)
        if bbox is None:
            continue
        x, y, w, h = bbox
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            image,
            class_name,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview YOLO labels.")
    parser.add_argument("--dataset", default="dataset", help="Dataset folder.")
    parser.add_argument("--split", default="train", choices=("train", "val"))
    parser.add_argument("--count", type=int, default=12, help="Number of images.")
    parser.add_argument("--out", default="dataset/preview_grid.jpg", help="Output image.")
    parser.add_argument("--show", action="store_true", help="Show preview window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = Path(args.dataset)
    image_dir = dataset / "images" / args.split
    label_dir = dataset / "labels" / args.split
    out_path = Path(args.out)
    class_name = read_class_name(dataset / "data.yaml")

    images = sorted(image_dir.glob("*.jpg"))
    if not images:
        raise SystemExit(f"No images found in {image_dir}")

    selected = random.sample(images, min(args.count, len(images)))
    tiles = []

    for image_path in selected:
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        image = draw_label(image, label_path, class_name)
        image = cv2.resize(image, (320, 240))
        tiles.append(image)

    if not tiles:
        raise SystemExit("Could not load preview images.")

    columns = min(4, len(tiles))
    rows = []
    for start in range(0, len(tiles), columns):
        row_tiles = tiles[start : start + columns]
        while len(row_tiles) < columns:
            filler = row_tiles[0].copy()
            filler[:] = 255
            row_tiles.append(filler)
        rows.append(cv2.hconcat(row_tiles))

    grid = cv2.vconcat(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)

    if args.show:
        cv2.imshow("Dataset preview", grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print(f"Saved preview: {out_path}")


if __name__ == "__main__":
    main()
