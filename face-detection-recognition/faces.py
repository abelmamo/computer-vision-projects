"""Small helpers that need neither a camera nor the dlib models."""


def largest_face(boxes):
    """
    The box with the largest area. Boxes are (top, right, bottom, left), as
    returned by face_recognition.face_locations.
    """
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
