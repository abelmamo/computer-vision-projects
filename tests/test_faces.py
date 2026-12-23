"""Tests for the face project's helpers. They need neither dlib nor OpenCV."""
import numpy as np
import pytest

from test_models import load_module


def test_largest_face_is_enrolled_not_the_first():
    faces = load_module("face-detection-recognition", "faces")
    background = (10, 40, 40, 10)     # 30 x 30, listed first
    subject = (20, 220, 170, 100)     # 150 x 120
    assert faces.largest_face([background, subject]) == subject
    assert faces.largest_face([background]) == background


def test_match_picks_the_closest_person_within_tolerance():
    faces = load_module("face-detection-recognition", "faces")
    known = [np.array([0.0, 0.0]), np.array([1.0, 0.0])]
    names = ["alice", "bob"]
    name, distance = faces.match_face(np.array([0.8, 0.0]), known, names)
    assert name == "bob" and distance == pytest.approx(0.2)
    # Distance 0.5 passes a tolerance of 0.6 but not one of 0.4.
    far = np.array([1.5, 0.0])
    assert faces.match_face(far, known, names, tolerance=0.6)[0] == "bob"
    assert faces.match_face(far, known, names, tolerance=0.4) == ("Unknown", pytest.approx(0.5))


def test_empty_database_gives_unknown():
    faces = load_module("face-detection-recognition", "faces")
    assert faces.match_face(np.zeros(2), [], []) == ("Unknown", None)


def test_error_rates_and_suggested_threshold():
    evaluate = load_module("face-detection-recognition", "evaluate")
    encodings = [[0.0], [0.3], [1.0], [1.2]]
    names = ["alice", "alice", "bob", "bob"]
    same, different = evaluate.pair_distances(encodings, names)
    assert sorted(same) == pytest.approx([0.2, 0.3])
    assert sorted(different) == pytest.approx([0.7, 0.9, 1.0, 1.2])

    strict = evaluate.error_rates(same, different, 0.25)
    assert (strict["false_reject_rate"], strict["false_accept_rate"]) == (0.5, 0.0)
    loose = evaluate.error_rates(same, different, 0.95)
    assert (loose["false_reject_rate"], loose["false_accept_rate"]) == (0.0, 0.5)

    best = evaluate.threshold_for_far(same, different, max_far=0.0)
    assert 0.69 <= best["threshold"] < 0.7 + 1e-9 and best["false_reject_rate"] == 0.0
