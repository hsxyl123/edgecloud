"""Atlas edge integration package."""

from .adapter import convert_yolov5_results
from .client import EdgeClient

__all__ = ["EdgeClient", "convert_yolov5_results"]
