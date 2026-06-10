"""Media validation, simulated detection replay, and preview rendering."""

import hashlib
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def media_type_for(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    raise ValueError("仅支持 JPG/PNG/BMP/WebP 图片和 MP4/AVI/MOV/MKV 视频")


def _template_detections(width: int, height: int, seed: str) -> list[dict]:
    digest = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)
    count = 2 + digest % 3
    classes = ["person", "car", "bicycle", "person"]
    detections = []
    for index in range(count):
        box_w = max(40, int(width * (0.16 + (index % 2) * 0.05)))
        box_h = max(50, int(height * (0.30 + (index % 3) * 0.04)))
        x1 = int((width - box_w) * ((index + 1) / (count + 1)) * 0.9)
        y1 = int(height * (0.12 + 0.08 * (index % 2)))
        x2 = min(width - 1, x1 + box_w)
        y2 = min(height - 1, y1 + box_h)
        detections.append(
            {
                "class": classes[index % len(classes)],
                "confidence": round(0.62 + ((digest >> (index * 3)) % 34) / 100, 2),
                "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
        )
    return detections


def _draw_preview(image: Image.Image, detections: list[dict], output_path: str) -> None:
    canvas = image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    colors = {"person": "#34d399", "car": "#60a5fa", "bicycle": "#f59e0b"}
    for det in detections:
        bbox = det["bbox"]
        color = colors.get(det["class"], "#f472b6")
        coords = [bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]]
        draw.rectangle(coords, outline=color, width=max(2, canvas.width // 320))
        label = f"{det['class']} {det['confidence']:.2f}"
        text_box = draw.textbbox((coords[0], coords[1]), label, font=font)
        draw.rectangle(text_box, fill=color)
        draw.text((coords[0], coords[1]), label, fill="black", font=font)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    canvas.save(output_path, quality=90)


def _stats(detections: list[dict], frames: int = 1) -> dict:
    counts = Counter(item["class"] for item in detections)
    return {
        "class_counts": dict(counts),
        "total_detections": len(detections),
        "sampled_frames": frames,
    }


def simulate_image(input_path: str, preview_dir: str, task_id: str) -> dict:
    started = time.perf_counter()
    with Image.open(input_path) as image:
        detections = _template_detections(image.width, image.height, task_id)
        preview_name = f"{task_id}_image.jpg"
        _draw_preview(image, detections, os.path.join(preview_dir, preview_name))
        dimensions = {"width": image.width, "height": image.height}
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "detections": detections,
        "stats": _stats(detections),
        "performance": {
            "inference_time_ms": elapsed_ms,
            "fps": round(1000 / elapsed_ms, 2) if elapsed_ms else 0,
            "dimensions": dimensions,
            "backend": "simulation-replay",
        },
        "preview_paths": [preview_name],
    }


def simulate_video(
    input_path: str,
    preview_dir: str,
    task_id: str,
    interval_seconds: float = 2.0,
    max_frames: int = 12,
) -> dict:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("视频处理需要安装 opencv-python-headless") from exc

    started = time.perf_counter()
    capture = cv2.VideoCapture(input_path)
    if not capture.isOpened():
        raise ValueError("无法读取上传的视频文件")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(fps * interval_seconds))
    frame_index = 0
    sampled = 0
    all_detections: list[dict[str, Any]] = []
    preview_paths = []
    while sampled < max_frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        frame_detections = _template_detections(
            image.width, image.height, f"{task_id}:{frame_index}"
        )
        for item in frame_detections:
            item["frame_index"] = frame_index
            item["timestamp_seconds"] = round(frame_index / fps, 2)
        preview_name = f"{task_id}_frame_{sampled:02d}.jpg"
        _draw_preview(image, frame_detections, os.path.join(preview_dir, preview_name))
        preview_paths.append(preview_name)
        all_detections.extend(frame_detections)
        sampled += 1
        frame_index += step
        if total_frames and frame_index >= total_frames:
            break
    capture.release()
    if not preview_paths:
        raise ValueError("视频中没有可读取的画面")
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return {
        "detections": all_detections,
        "stats": _stats(all_detections, sampled),
        "performance": {
            "processing_time_ms": elapsed_ms,
            "source_fps": round(fps, 2),
            "sample_interval_seconds": interval_seconds,
            "sampled_frames": sampled,
            "backend": "simulation-replay",
        },
        "preview_paths": preview_paths,
    }
