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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny YOLO detector.")
    parser.add_argument("--data", default="dataset/data.yaml", help="YOLO data YAML.")
    parser.add_argument("--model", default="yolov8n.pt", help="Base model weights.")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size.")
    parser.add_argument("--batch", type=int, default=4, help="Batch size.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers.")
    parser.add_argument("--patience", type=int, default=15, help="Early stop patience.")
    parser.add_argument("--device", default=None, help="Example: cpu, 0, or 0,1.")
    parser.add_argument("--project", default="runs/detect", help="Output folder.")
    parser.add_argument("--name", default="glasses_box_demo", help="Run name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)

    if not data_path.exists():
        raise SystemExit(
            f"Dataset YAML not found: {data_path}\n"
            "Create it first with: python create_dataset.py --overwrite"
        )

    YOLO = load_yolo()
    model = YOLO(args.model)

    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "patience": args.patience,
        "project": args.project,
        "name": args.name,
        "exist_ok": True,
    }
    if args.device:
        train_kwargs["device"] = args.device

    model.train(**train_kwargs)

    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    print("\nTraining complete.")
    print(f"Best weights: {best_weights}")
    print(f"Run detection: python detect.py --weights {best_weights} --source video.mp4")


if __name__ == "__main__":
    main()
