from PIL import Image

from cloud.services.media import media_type_for, simulate_image, simulate_video


def test_image_simulation_creates_annotated_preview(tmp_path):
    source = tmp_path / "input.jpg"
    Image.new("RGB", (640, 480), "white").save(source)
    preview_dir = tmp_path / "previews"

    result = simulate_image(str(source), str(preview_dir), "task-image")

    assert result["detections"]
    assert result["performance"]["backend"] == "simulation-replay"
    assert (preview_dir / result["preview_paths"][0]).exists()


def test_media_type_validation():
    assert media_type_for("a.JPG") == "image"
    assert media_type_for("a.mp4") == "video"


def test_video_sampling_creates_keyframes(tmp_path):
    cv2 = __import__("cv2")
    import numpy as np

    source = str(tmp_path / "input.avi")
    writer = cv2.VideoWriter(
        source,
        cv2.VideoWriter_fourcc(*"MJPG"),
        5,
        (160, 120),
    )
    for index in range(15):
        writer.write(np.full((120, 160, 3), index * 10, dtype=np.uint8))
    writer.release()

    result = simulate_video(
        source,
        str(tmp_path / "previews"),
        "task-video",
        interval_seconds=1,
        max_frames=3,
    )
    assert result["stats"]["sampled_frames"] == 3
    assert len(result["preview_paths"]) == 3
