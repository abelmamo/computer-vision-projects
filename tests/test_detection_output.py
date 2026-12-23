"""Checks that detections on a video are saved as a playable video."""
import numpy as np
import pytest

from test_models import load_module

cv2 = pytest.importorskip("cv2")


def test_video_frames_go_to_one_video_and_images_to_images(tmp_path):
    source = tmp_path / "clip.avi"
    clip = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 48))
    for value in range(5):
        clip.write(np.full((48, 64, 3), value * 40, np.uint8))
    clip.release()

    writer = load_module("object-detection", "writer").OutputWriter(tmp_path / "out")
    for value in range(5):
        video_path = writer.write(source, np.full((48, 64, 3), value * 40, np.uint8))
    image_path = writer.write(tmp_path / "photo.png", np.zeros((10, 20, 3), np.uint8))
    writer.close()

    saved = cv2.VideoCapture(str(video_path))
    assert video_path.name == "detected_clip.mp4"
    assert saved.get(cv2.CAP_PROP_FRAME_COUNT) == 5
    assert saved.get(cv2.CAP_PROP_FPS) == pytest.approx(12.0)
    assert cv2.imread(str(image_path)).shape == (10, 20, 3)
