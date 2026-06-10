"""Task scheduling rules shared by simulated and Atlas edge devices."""

from dataclasses import dataclass
from typing import Iterable, Mapping, Any


VALID_DISPATCH_MODES = {"auto", "edge", "cloud"}


@dataclass(frozen=True)
class DispatchDecision:
    task_type: str
    reason: str


def decide_dispatch(
    detections: Iterable[Mapping[str, Any]],
    query: str = "",
    dispatch_mode: str = "auto",
    max_edge_objects: int = 8,
    min_confidence: float = 0.55,
) -> DispatchDecision:
    """Return whether a task stays on edge or is offloaded to the cloud."""
    if dispatch_mode not in VALID_DISPATCH_MODES:
        raise ValueError(f"Unsupported dispatch mode: {dispatch_mode}")
    if dispatch_mode == "edge":
        return DispatchDecision("simple", "用户强制在边缘端处理")
    if dispatch_mode == "cloud":
        return DispatchDecision("complex", "用户强制调度到云端分析")

    items = list(detections)
    if query.strip():
        return DispatchDecision("complex", "任务包含语义分析问题")
    frame_counts: dict[Any, int] = {}
    for item in items:
        frame_key = item.get("frame_index", "single")
        frame_counts[frame_key] = frame_counts.get(frame_key, 0) + 1
    object_count = max(frame_counts.values(), default=0)
    if object_count >= max_edge_objects:
        return DispatchDecision(
            "complex",
            f"单帧检测目标数 {object_count} 达到云端调度阈值 {max_edge_objects}",
        )

    confidences = [
        float(item.get("confidence", item.get("conf", 1.0)))
        for item in items
    ]
    if confidences and min(confidences) < min_confidence:
        return DispatchDecision(
            "complex",
            f"最低置信度 {min(confidences):.2f} 低于阈值 {min_confidence:.2f}",
        )
    return DispatchDecision("simple", "常规目标检测由边缘端直接完成")
