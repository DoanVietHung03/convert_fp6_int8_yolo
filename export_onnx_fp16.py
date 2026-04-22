from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_WEIGHTS = Path("runs/detect/glasses_box_demo/weights/best.pt")


def load_yolo():
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency: ultralytics\n"
            "Install it with: pip install -r requirements.txt"
        ) from exc
    return YOLO


def load_onnx_tools():
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError as exc:
        raise SystemExit(
            "Missing ONNX conversion dependencies.\n"
            "Install them with: pip install -r requirements.txt"
        ) from exc
    return onnx, float16


def find_latest_best_pt() -> Path | None:
    candidates = sorted(
        Path(".").glob("runs/**/best.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def resolve_weights(value: str | None) -> Path:
    if value:
        weights = Path(value)
    elif DEFAULT_WEIGHTS.exists():
        weights = DEFAULT_WEIGHTS
    else:
        weights = find_latest_best_pt()

    if weights is None or not weights.exists():
        raise SystemExit(
            "Could not find best.pt.\n"
            "Train first with: python train.py\n"
            "Or pass: --weights path/to/best.pt"
        )

    return weights


def convert_to_fp16(onnx_path: Path, output_path: Path, keep_io_types: bool) -> None:
    onnx, float16 = load_onnx_tools()

    model = onnx.load(str(onnx_path))
    model_fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=keep_io_types,
    )
    onnx.save(model_fp16, str(output_path))
    onnx.checker.check_model(str(output_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO best.pt to ONNX FP16.")
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to best.pt. If omitted, the newest runs/**/best.pt is used.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size.")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version.")
    parser.add_argument("--device", default="cpu", help="Use cpu or 0 for GPU export.")
    parser.add_argument("--dynamic", action="store_true", help="Use dynamic image shape.")
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Ask Ultralytics to simplify the exported ONNX graph.",
    )
    parser.add_argument(
        "--pure-fp16",
        action="store_true",
        help="Also make model inputs/outputs FP16. Default keeps inputs/outputs FP32.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .onnx path. Default: same folder as weights, best_fp16.onnx.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = resolve_weights(args.weights)
    output_path = Path(args.output) if args.output else weights.with_name("best_fp16.onnx")

    YOLO = load_yolo()
    model = YOLO(str(weights))

    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=args.simplify,
        half=False,
        device=args.device,
    )
    fp32_onnx = Path(exported)

    convert_to_fp16(
        onnx_path=fp32_onnx,
        output_path=output_path,
        keep_io_types=not args.pure_fp16,
    )

    print("\nExport complete.")
    print(f"Weights: {weights}")
    print(f"FP32 ONNX: {fp32_onnx}")
    print(f"FP16 ONNX: {output_path}")
    if not args.pure_fp16:
        print("Note: model weights are FP16, but inputs/outputs stay FP32 for easier use.")


if __name__ == "__main__":
    main()
