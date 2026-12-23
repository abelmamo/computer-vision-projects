"""Small helpers that need neither a camera nor the dlib models."""
import numpy as np


def largest_face(boxes):
    """
    The box with the largest area. Boxes are (top, right, bottom, left), as
    returned by face_recognition.face_locations.
    """
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))


def match_face(encoding, known_encodings, known_names, tolerance: float = 0.6):
    """
    Returns (name, distance) of the closest enrolled photo, or "Unknown" if it
    is farther than the tolerance. The distance is Euclidean, the same as
    face_recognition.face_distance.
    """
    if len(known_encodings) == 0:
        return "Unknown", None

    distances = np.linalg.norm(np.asarray(known_encodings) - encoding, axis=1)
    best = int(np.argmin(distances))
    name = known_names[best] if distances[best] <= tolerance else "Unknown"
    return name, float(distances[best])
