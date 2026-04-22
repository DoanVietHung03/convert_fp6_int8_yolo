# Glasses Box Detection Demo

Small YOLO object detection demo for one object class: `glasses_box`.

## Setup

```bash
pip install -r requirements.txt
```

## 1. Create dataset from video

Auto mode asks you to draw the first box, then uses an OpenCV tracker.

```bash
python create_dataset.py --video video.mp4 --overwrite
```

Useful options:

```bash
python create_dataset.py --every 10 --max-frames 100
python create_dataset.py --mode manual --every 20 --max-frames 50
python create_dataset.py --bbox 100,120,300,220
python create_dataset.py --roi-width 800 --roi-height 600
```

Check labels:

```bash
python preview_dataset.py --show
```

## 2. Train

```bash
python train.py --epochs 50
```

Best weights are saved to:

```text
runs/detect/glasses_box_demo/weights/best.pt
```

## 3. Detect

Run on the same video:

```bash
python detect.py --source video.mp4
```

Run with webcam:

```bash
python detect.py --source 0 --show
```

## 4. Export ONNX FP16

```bash
python export_onnx_fp16.py
```

The script uses the newest `runs/**/best.pt` if you do not pass `--weights`.

```bash
python export_onnx_fp16.py --weights runs/detect/glasses_box_demo/weights/best.pt
```

## 5. Export ONNX INT8

Use this when the FP16 ONNX file is still too large for edge deployment.

```bash
python export_onnx_int8.py --reuse-onnx
```

The script uses images in `dataset/images` for calibration and usually creates a
smaller `best_int8.onnx` beside `best.pt`. It keeps the final YOLO output head in
FP32 so class confidence does not get quantized to zero.
