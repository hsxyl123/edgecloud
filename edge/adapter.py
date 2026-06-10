"""Adapters for converting YOLOv5 output into the cloud JSON protocol."""

from collections import Counter
from typing import Any, Iterable


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def convert_rows(rows: Iterable[Iterable[Any]], names: Any = None) -> list[dict]:
    """Convert xyxy rows: x1, y1, x2, y2, confidence, class_id."""
    converted = []
    for row in rows:
        values = row.tolist() if hasattr(row, "tolist") else list(row)
        if len(values) < 6:
            continue
        x1, y1, x2, y2, confidence, class_id = values[:6]
        class_id = int(class_id)
        converted.append(
            {
                "class": _class_name(names, class_id),
                "class_id": class_id,
                "confidence": round(float(confidence), 4),
                "bbox": {
                    "x1": round(float(x1), 2),
                    "y1": round(float(y1), 2),
                    "x2": round(float(x2), 2),
                    "y2": round(float(y2), 2),
                },
            }
        )
    return converted


def convert_yolov5_results(results: Any, image_index: int = 0) -> list[dict]:
    """
    Convert a YOLOv5 ``results`` object returned by ``model(image)``.

    It supports the common ``results.xyxy[index]`` interface used by the
    official PyTorch Hub implementation.
    """
    if not hasattr(results, "xyxy"):
        raise TypeError("YOLOv5 结果对象缺少 xyxy 属性")
    names = getattr(results, "names", None)
    rows = results.xyxy[image_index]
    return convert_rows(rows, names)


def build_stats(detections: list[dict]) -> dict:
    counts = Counter(item.get("class", "unknown") for item in detections)
    return {
        "class_counts": dict(counts),
        "total_detections": len(detections),
    }
