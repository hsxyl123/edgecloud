import pytest

from cloud.services.scheduler import decide_dispatch


def test_simple_task_stays_on_edge():
    decision = decide_dispatch([{"confidence": 0.9}], "", "auto")
    assert decision.task_type == "simple"


def test_query_low_confidence_and_count_offload():
    assert decide_dispatch([], "分析风险", "auto").task_type == "complex"
    assert decide_dispatch([{"confidence": 0.4}], "", "auto").task_type == "complex"
    many = [{"confidence": 0.9} for _ in range(8)]
    assert decide_dispatch(many, "", "auto").task_type == "complex"


def test_video_uses_max_objects_per_frame():
    detections = [
        {"confidence": 0.9, "frame_index": frame}
        for frame in range(10)
    ]
    assert decide_dispatch(detections, "", "auto").task_type == "simple"


def test_manual_modes_and_invalid_mode():
    assert decide_dispatch([], "", "edge").task_type == "simple"
    assert decide_dispatch([], "", "cloud").task_type == "complex"
    with pytest.raises(ValueError):
        decide_dispatch([], "", "unknown")
