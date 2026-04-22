from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO


DEFAULT_WEIGHTS = Path(
    "runs/detect/runs/detect/glasses_box_demo/weights/best_int8.onnx"
)
MODEL_PRIORITY = (
    "best_int8.onnx",
    "best_fp16.onnx",
    "best.onnx",
    "best.pt",
)


def find_best_weights() -> Path | None:
    for filename in MODEL_PRIORITY:
        candidates = sorted(
            Path(".").glob(f"runs/**/{filename}"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return None


def resolve_weights() -> Path:
    env_path = os.getenv("MODEL_WEIGHTS")
    if env_path:
        weights = Path(env_path)
    elif DEFAULT_WEIGHTS.exists():
        weights = DEFAULT_WEIGHTS
    else:
        weights = find_best_weights()

    if weights is None or not weights.exists():
        raise RuntimeError(
            "Could not find model weights. Set MODEL_WEIGHTS=path/to/model.onnx "
            "or train/export a model first."
        )

    return weights


def read_image(contents: bytes) -> np.ndarray:
    buffer = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=400, detail="Uploaded file is not a valid image."
        )
    return image


def box_to_dict(box, class_names: dict[int, str]) -> dict[str, Any]:
    class_id = int(box.cls[0])
    x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
    return {
        "class_id": class_id,
        "class_name": class_names.get(class_id, str(class_id)),
        "confidence": float(box.conf[0]),
        "box": {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "width": x2 - x1,
            "height": y2 - y1,
        },
    }


weights_path = resolve_weights()
model = YOLO(str(weights_path))

app = FastAPI(
    title="YOLO Model API",
    description="Simple HTTP API for running YOLO detection with local weights.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "YOLO Model API is running.",
        "docs": "/docs",
        "detect": "POST /detect",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "weights": str(weights_path),
    }


@app.get("/model")
def model_info() -> dict[str, Any]:
    return {
        "weights": str(weights_path),
        "class_names": model.names,
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    imgsz: int = Query(640, ge=32, le=2048),
    device: str | None = Query(None, description="Example: cpu or 0"),
) -> dict[str, Any]:
    contents = await file.read()
    image = read_image(contents)
    height, width = image.shape[:2]

    predict_kwargs: dict[str, Any] = {
        "conf": conf,
        "imgsz": imgsz,
        "verbose": False,
    }
    if device:
        predict_kwargs["device"] = device

    result = model.predict(image, **predict_kwargs)[0]
    detections = [box_to_dict(box, model.names) for box in result.boxes]

    return {
        "filename": file.filename,
        "image": {
            "width": width,
            "height": height,
        },
        "weights": str(weights_path),
        "count": len(detections),
        "detections": detections,
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "5050"))
    uvicorn.run(app, host=host, port=port)
