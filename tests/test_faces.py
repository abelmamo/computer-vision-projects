"""Tests for the face project's helpers. They need neither dlib nor OpenCV."""
from test_models import load_module


def test_largest_face_is_enrolled_not_the_first():
    faces = load_module("face-detection-recognition", "faces")
    background = (10, 40, 40, 10)     # 30 x 30, listed first
    subject = (20, 220, 170, 100)     # 150 x 120
    assert faces.largest_face([background, subject]) == subject
    assert faces.largest_face([background]) == background
