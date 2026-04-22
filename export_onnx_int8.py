from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np


DEFAULT_WEIGHTS = Path("runs/detect/glasses_box_demo/weights/best.pt")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_EXCLUDED_NODE_NAMES = ("/model.22/Sigmoid", "/model.22/Concat_3")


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
        from onnxruntime.quantization import (
            CalibrationDataReader,
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_static,
        )
    except ImportError as exc:
        raise SystemExit(
            "Missing INT8 export dependencies.\n"
            "Install them with: pip install -r requirements.txt"
        ) from exc

    return {
        "onnx": onnx,
        "CalibrationDataReader": CalibrationDataReader,
        "CalibrationMethod": CalibrationMethod,
        "QuantFormat": QuantFormat,
        "QuantType": QuantType,
        "quantize_static": quantize_static,
    }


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


def collect_calibration_images(dataset: Path, limit: int, seed: int) -> list[Path]:
    image_root = dataset / "images"
    if not image_root.exists():
        raise SystemExit(f"Dataset images folder not found: {image_root}")

    images = [
        path
        for path in image_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not images:
        raise SystemExit(f"No calibration images found under: {image_root}")

    images.sort()
    random.Random(seed).shuffle(images)
    return images[: min(limit, len(images))]


def letterbox(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)

    top = (size - new_height) // 2
    left = (size - new_width) // 2
    canvas[top : top + new_height, left : left + new_width] = resized
    return canvas


def preprocess_image(image_path: Path, size: int) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not read calibration image: {image_path}")

    image = letterbox(image, size)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    image = np.transpose(image, (2, 0, 1))
    return np.expand_dims(image, axis=0)


def make_reader_class():
    tools = load_onnx_tools()
    BaseReader = tools["CalibrationDataReader"]

    class ImageCalibrationReader(BaseReader):
        def __init__(self, image_paths: list[Path], input_name: str, imgsz: int):
            self.image_paths = image_paths
            self.input_name = input_name
            self.imgsz = imgsz
            self.index = 0

        def get_next(self):
            if self.index >= len(self.image_paths):
                return None
            image_path = self.image_paths[self.index]
            self.index += 1
            return {self.input_name: preprocess_image(image_path, self.imgsz)}

        def rewind(self):
            self.index = 0

    return ImageCalibrationReader


def get_input_name(onnx_path: Path) -> str:
    tools = load_onnx_tools()
    model = tools["onnx"].load(str(onnx_path))
    return model.graph.input[0].name


def export_fp32_onnx(weights: Path, args: argparse.Namespace) -> Path:
    existing_onnx = weights.with_suffix(".onnx")
    if args.reuse_onnx and existing_onnx.exists():
        return existing_onnx

    YOLO = load_yolo()
    model = YOLO(str(weights))
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=False,
        simplify=args.simplify,
        half=False,
        device=args.device,
    )
    return Path(exported)


def quant_format_from_arg(value: str):
    tools = load_onnx_tools()
    if value == "qdq":
        return tools["QuantFormat"].QDQ
    return tools["QuantFormat"].QOperator


def get_nodes_to_exclude(onnx_path: Path, quantize_output_head: bool) -> list[str]:
    if quantize_output_head:
        return []

    tools = load_onnx_tools()
    model = tools["onnx"].load(str(onnx_path))
    existing_names = {node.name for node in model.graph.node}
    return [name for name in DEFAULT_EXCLUDED_NODE_NAMES if name in existing_names]


def mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO best.pt to ONNX INT8.")
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to best.pt. If omitted, the newest runs/**/best.pt is used.",
    )
    parser.add_argument("--dataset", default="dataset", help="Dataset folder.")
    parser.add_argument("--imgsz", type=int, default=640, help="Export/calibration size.")
    parser.add_argument("--opset", type=int, default=13, help="ONNX opset version.")
    parser.add_argument("--device", default="cpu", help="Use cpu or 0 for ONNX export.")
    parser.add_argument(
        "--calibration-samples",
        type=int,
        default=64,
        help="Number of dataset images used for INT8 calibration.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Calibration sample seed.")
    parser.add_argument(
        "--format",
        choices=("qoperator", "qdq"),
        default="qoperator",
        help="Quantized ONNX format. qoperator is usually smaller.",
    )
    parser.add_argument(
        "--simplify",
        action="store_true",
        help="Ask Ultralytics to simplify the exported ONNX graph.",
    )
    parser.add_argument(
        "--reuse-onnx",
        action="store_true",
        help="Reuse best.onnx beside best.pt if it already exists.",
    )
    parser.add_argument(
        "--quantize-output-head",
        action="store_true",
        help=(
            "Also quantize YOLO final Sigmoid/Concat nodes. This is slightly more "
            "aggressive, but may zero class confidence on small models."
        ),
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output .onnx path. Default: same folder as weights, best_int8.onnx.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.calibration_samples <= 0:
        raise ValueError("--calibration-samples must be positive")

    tools = load_onnx_tools()
    weights = resolve_weights(args.weights)
    dataset = Path(args.dataset)
    output_path = Path(args.output) if args.output else weights.with_name("best_int8.onnx")

    fp32_onnx = export_fp32_onnx(weights, args)
    input_name = get_input_name(fp32_onnx)
    nodes_to_exclude = get_nodes_to_exclude(
        onnx_path=fp32_onnx,
        quantize_output_head=args.quantize_output_head,
    )
    calibration_images = collect_calibration_images(
        dataset=dataset,
        limit=args.calibration_samples,
        seed=args.seed,
    )

    reader_class = make_reader_class()
    reader = reader_class(calibration_images, input_name, args.imgsz)

    tools["quantize_static"](
        model_input=str(fp32_onnx),
        model_output=str(output_path),
        calibration_data_reader=reader,
        quant_format=quant_format_from_arg(args.format),
        activation_type=tools["QuantType"].QUInt8,
        weight_type=tools["QuantType"].QInt8,
        calibrate_method=tools["CalibrationMethod"].MinMax,
        per_channel=True,
        nodes_to_exclude=nodes_to_exclude,
    )

    tools["onnx"].checker.check_model(str(output_path))

    print("\nINT8 export complete.")
    print(f"Weights: {weights}")
    print(f"FP32 ONNX: {fp32_onnx} ({mb(fp32_onnx):.2f} MB)")
    print(f"INT8 ONNX: {output_path} ({mb(output_path):.2f} MB)")
    print(f"Calibration images: {len(calibration_images)}")
    if nodes_to_exclude:
        print(f"Kept output head FP32: {', '.join(nodes_to_exclude)}")
    if mb(output_path) > 4:
        print("Note: still above 4 MB. Try --format qoperator, fewer classes, or a smaller model.")


if __name__ == "__main__":
    main()
