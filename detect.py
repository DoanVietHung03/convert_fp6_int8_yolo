from __future__ import annotations

import argparse
from pathlib import Path


def load_yolo():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: ultralytics\n"
            "Install it with: pip install ultralytics"
        ) from exc
    return YOLO


def parse_source(value: str):
    if value.isdigit():
        return int(value)
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the trained detector.")
    parser.add_argument(
        "--weights",
        default="runs/detect/runs/detect/glasses_box_demo/weights/best_int8.onnx",
        help="Path to trained weights.",
    )
    parser.add_argument(
        "--source",
        default="video.mp4",
        help="Image, video, folder, or webcam index such as 0.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", default=None, help="Example: cpu or 0.")
    parser.add_argument("--show", action="store_true", help="Show live window.")
    parser.add_argument("--project", default="outputs", help="Output folder.")
    parser.add_argument("--name", default="predict", help="Output run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = Path(args.weights)

    if not weights.exists():
        raise SystemExit(
            f"Weights not found: {weights}\n"
            "Train first with: python train.py"
        )

    YOLO = load_yolo()
    model = YOLO(str(weights))

    predict_kwargs = {
        "source": parse_source(args.source),
        "conf": args.conf,
        "imgsz": args.imgsz,
        "show": args.show,
        "save": True,
        "stream": True,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        predict_kwargs["device"] = args.device

    save_dir = Path(args.project) / args.name
    for result in model.predict(**predict_kwargs):
        save_dir = getattr(result, "save_dir", save_dir)

    print("\nDetection complete.")
    print(f"Saved output to: {save_dir}")


if __name__ == "__main__":
    main()
