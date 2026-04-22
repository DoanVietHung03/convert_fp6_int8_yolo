from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2


DEFAULT_ROI_WIDTH = 960
DEFAULT_ROI_HEIGHT = 720


@dataclass
class SavedSample:
    image_path: Path
    label_path: Path | None
    split: str


def parse_bbox(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = [int(float(part.strip())) for part in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--bbox must use x,y,w,h")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("--bbox width and height must be positive")
    return x, y, w, h


def safe_reset_dir(path: Path) -> None:
    if not path.exists():
        return
    resolved = path.resolve()
    cwd = Path.cwd().resolve()
    if resolved == cwd or cwd not in resolved.parents:
        raise RuntimeError(f"Refusing to delete outside this project: {resolved}")
    shutil.rmtree(resolved)


def make_dirs(out_dir: Path) -> None:
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "previews").mkdir(parents=True, exist_ok=True)


def create_tracker():
    tracker_names = (
        "TrackerCSRT_create",
        "TrackerKCF_create",
        "TrackerMIL_create",
    )
    for name in tracker_names:
        factory = getattr(cv2, name, None)
        if factory:
            return factory()

    legacy = getattr(cv2, "legacy", None)
    if legacy:
        for name in tracker_names:
            factory = getattr(legacy, name, None)
            if factory:
                return factory()

    return None


def resize_for_roi(frame, max_width: int, max_height: int):
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    if scale >= 1.0:
        return frame, 1.0

    resized = cv2.resize(
        frame,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def scale_bbox_to_original(
    bbox: tuple[int, int, int, int],
    scale: float,
) -> tuple[int, int, int, int]:
    if scale == 1.0:
        return bbox
    x, y, w, h = bbox
    return (
        int(round(x / scale)),
        int(round(y / scale)),
        int(round(w / scale)),
        int(round(h / scale)),
    )


def select_roi(
    window_name: str,
    frame,
    max_width: int = DEFAULT_ROI_WIDTH,
    max_height: int = DEFAULT_ROI_HEIGHT,
):
    display_frame, scale = resize_for_roi(frame, max_width, max_height)
    try:
        roi = cv2.selectROI(
            window_name,
            display_frame,
            showCrosshair=True,
            fromCenter=False,
        )
        cv2.destroyWindow(window_name)
    except cv2.error as exc:
        raise RuntimeError(
            "OpenCV could not open the ROI window. Try running on a desktop session "
            "or pass --bbox x,y,w,h."
        ) from exc
    x, y, w, h = [int(v) for v in roi]
    if w <= 0 or h <= 0:
        return None
    return scale_bbox_to_original((x, y, w, h), scale)


def clamp_bbox(bbox: tuple[int, int, int, int], width: int, height: int):
    x, y, w, h = bbox
    x = max(0, min(int(x), width - 1))
    y = max(0, min(int(y), height - 1))
    w = max(1, min(int(w), width - x))
    h = max(1, min(int(h), height - y))
    return x, y, w, h


def bbox_to_yolo(bbox: tuple[int, int, int, int], width: int, height: int) -> str:
    x, y, w, h = clamp_bbox(bbox, width, height)
    x_center = (x + w / 2) / width
    y_center = (y + h / 2) / height
    box_width = w / width
    box_height = h / height
    return f"0 {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}\n"


def choose_split(sample_index: int, val_ratio: float) -> str:
    if val_ratio <= 0:
        return "train"
    return "val" if random.random() < val_ratio else "train"


def draw_preview(frame, bbox: tuple[int, int, int, int], label: str):
    preview = frame.copy()
    x, y, w, h = bbox
    cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(
        preview,
        label,
        (x, max(20, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return preview


def save_sample(
    frame,
    bbox: tuple[int, int, int, int] | None,
    out_dir: Path,
    split: str,
    stem: str,
    class_name: str,
    save_preview: bool,
) -> SavedSample:
    image_path = out_dir / "images" / split / f"{stem}.jpg"
    label_path = out_dir / "labels" / split / f"{stem}.txt"

    ok = cv2.imwrite(str(image_path), frame)
    if not ok:
        raise RuntimeError(f"Could not write image: {image_path}")

    if bbox is None:
        return SavedSample(image_path=image_path, label_path=None, split=split)

    height, width = frame.shape[:2]
    label_path.write_text(bbox_to_yolo(bbox, width, height), encoding="utf-8")

    if save_preview:
        preview_path = out_dir / "previews" / f"{stem}.jpg"
        cv2.imwrite(str(preview_path), draw_preview(frame, bbox, class_name))

    return SavedSample(image_path=image_path, label_path=label_path, split=split)


def move_sample(sample: SavedSample, out_dir: Path, target_split: str) -> SavedSample:
    new_image = out_dir / "images" / target_split / sample.image_path.name
    new_label = None
    shutil.move(str(sample.image_path), str(new_image))
    if sample.label_path and sample.label_path.exists():
        new_label = out_dir / "labels" / target_split / sample.label_path.name
        shutil.move(str(sample.label_path), str(new_label))
    return SavedSample(image_path=new_image, label_path=new_label, split=target_split)


def ensure_train_val(samples: list[SavedSample], out_dir: Path) -> list[SavedSample]:
    labeled = [sample for sample in samples if sample.label_path is not None]
    if len(labeled) < 2:
        return samples

    train_count = sum(1 for sample in labeled if sample.split == "train")
    val_count = sum(1 for sample in labeled if sample.split == "val")

    if train_count == 0:
        sample = next(sample for sample in labeled if sample.split == "val")
        samples[samples.index(sample)] = move_sample(sample, out_dir, "train")
    elif val_count == 0:
        sample = next(sample for sample in reversed(labeled) if sample.split == "train")
        samples[samples.index(sample)] = move_sample(sample, out_dir, "val")

    return samples


def write_data_yaml(out_dir: Path, class_name: str) -> None:
    content = "\n".join(
        [
            f"path: {out_dir.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "names:",
            f"  0: {class_name}",
            "",
        ]
    )
    (out_dir / "data.yaml").write_text(content, encoding="utf-8")


def should_sample(frame_index: int, start_frame: int, every: int) -> bool:
    if frame_index < start_frame:
        return False
    return (frame_index - start_frame) % every == 0


def build_dataset(args: argparse.Namespace) -> None:
    video_path = Path(args.video)
    out_dir = Path(args.out)

    if args.roi_width <= 0 or args.roi_height <= 0:
        raise ValueError("--roi-width and --roi-height must be positive")

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if args.overwrite:
        safe_reset_dir(out_dir)
    make_dirs(out_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if args.start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    samples: list[SavedSample] = []
    tracker = None
    bbox = parse_bbox(args.bbox)
    initialized = False
    frame_index = args.start_frame
    sampled_count = 0

    random.seed(args.seed)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index < args.start_frame:
            frame_index += 1
            continue

        if args.mode == "auto" and initialized and tracker is not None:
            tracking_ok, tracked_box = tracker.update(frame)
            if tracking_ok:
                bbox = tuple(int(v) for v in tracked_box)
            else:
                print(f"Tracker lost object at frame {frame_index}. Select ROI again.")
                new_bbox = select_roi(
                    "Select object, then press ENTER",
                    frame,
                    args.roi_width,
                    args.roi_height,
                )
                if new_bbox is None:
                    bbox = None
                    tracker = None
                    initialized = False
                else:
                    bbox = new_bbox
                    tracker = create_tracker()
                    if tracker is not None:
                        tracker.init(frame, bbox)

        if not should_sample(frame_index, args.start_frame, args.every):
            frame_index += 1
            continue

        if args.max_frames and sampled_count >= args.max_frames:
            break

        current_bbox = bbox

        if args.mode == "manual":
            current_bbox = select_roi(
                "Select object, then press ENTER",
                frame,
                args.roi_width,
                args.roi_height,
            )
        elif args.mode == "auto" and not initialized:
            if current_bbox is None:
                print("Select the object once. The tracker will follow it.")
                current_bbox = select_roi(
                    "Select object, then press ENTER",
                    frame,
                    args.roi_width,
                    args.roi_height,
                )
            if current_bbox is not None:
                tracker = create_tracker()
                if tracker is None:
                    print("No OpenCV tracker found. Falling back to the same ROI.")
                else:
                    tracker.init(frame, current_bbox)
                bbox = current_bbox
                initialized = True
        elif args.mode == "extract":
            current_bbox = None

        if args.mode != "extract" and current_bbox is None:
            print(f"Skipping frame {frame_index}: no label selected.")
            frame_index += 1
            continue

        height, width = frame.shape[:2]
        if current_bbox is not None:
            current_bbox = clamp_bbox(current_bbox, width, height)

        split = choose_split(sampled_count, args.val_ratio)
        stem = f"{video_path.stem}_{frame_index:06d}"
        samples.append(
            save_sample(
                frame=frame,
                bbox=current_bbox,
                out_dir=out_dir,
                split=split,
                stem=stem,
                class_name=args.class_name,
                save_preview=not args.no_preview and current_bbox is not None,
            )
        )
        sampled_count += 1

        print(
            f"Saved {sampled_count}"
            f"{f'/{args.max_frames}' if args.max_frames else ''}"
            f" from frame {frame_index}/{total_frames or '?'}"
        )

        frame_index += 1

    cap.release()
    cv2.destroyAllWindows()

    samples = ensure_train_val(samples, out_dir)
    write_data_yaml(out_dir, args.class_name)

    train_count = sum(1 for sample in samples if sample.split == "train")
    val_count = sum(1 for sample in samples if sample.split == "val")
    labeled_count = sum(1 for sample in samples if sample.label_path is not None)

    print("\nDone.")
    print(f"Dataset: {out_dir.resolve()}")
    print(f"Images: train={train_count}, val={val_count}, labeled={labeled_count}")
    print(f"YAML: {out_dir / 'data.yaml'}")
    if args.mode != "extract":
        print("Quick check: open dataset/previews to inspect the generated boxes.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a small YOLO detection dataset from one video."
    )
    parser.add_argument("--video", default="video.mp4", help="Input video path.")
    parser.add_argument("--out", default="dataset", help="Output dataset folder.")
    parser.add_argument("--class-name", default="glasses_box", help="Class name.")
    parser.add_argument("--mode", choices=("auto", "manual", "extract"), default="auto")
    parser.add_argument("--bbox", default=None, help="Optional first box: x,y,w,h.")
    parser.add_argument("--every", type=int, default=15, help="Sample every N frames.")
    parser.add_argument("--max-frames", type=int, default=80, help="Max saved samples.")
    parser.add_argument("--start-frame", type=int, default=0, help="Frame to start at.")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random split seed.")
    parser.add_argument(
        "--roi-width",
        type=int,
        default=DEFAULT_ROI_WIDTH,
        help="Max ROI popup width.",
    )
    parser.add_argument(
        "--roi-height",
        type=int,
        default=DEFAULT_ROI_HEIGHT,
        help="Max ROI popup height.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Delete old dataset.")
    parser.add_argument("--no-preview", action="store_true", help="Skip preview images.")
    return parser.parse_args()


if __name__ == "__main__":
    build_dataset(parse_args())
