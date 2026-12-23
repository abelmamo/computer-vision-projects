# Face Detection & Recognition

Two-stage pipeline: fast Haar-cascade face **detection** (OpenCV), plus a
full face **recognition** system built on `face_recognition` (dlib
embeddings) that enrolls known identities from example photos and matches
new faces against them.

## Setup

```bash
pip install -r requirements.txt
```

> `face_recognition` depends on `dlib`, which needs CMake and a C++ compiler
> to build. On Ubuntu: `sudo apt install cmake build-essential`.

## 1. Detect faces (no enrollment needed)

```bash
# Image
python detect_faces.py path/to/photo.jpg

# Webcam
python detect_faces.py
```

Draws bounding boxes around every detected face and saves to `./outputs/`.

## 2. Enroll known people

Organize reference photos as one folder per person:

```
known_faces/
  alice/  1.jpg  2.jpg
  bob/    1.jpg  2.jpg
```

```bash
python enroll.py known_faces/ --out known_faces.pkl
```

This computes a 128-d face embedding per photo and stores it in
`known_faces.pkl`. If a photo contains several faces, the largest one is
enrolled and a warning is printed, so people in the background are not saved
under someone else's name.

## 3. Recognize faces

```bash
# Image
python recognize.py path/to/photo.jpg --db known_faces.pkl

# Webcam (live)
python recognize.py --db known_faces.pkl
```

Each detected face is compared against the enrolled database by embedding
distance; matches below `--tolerance` (default 0.6) are labeled with the
person's name, otherwise "Unknown".

## 4. Choose the tolerance

```bash
python evaluate.py --db known_faces.pkl --max-far 0.01
```

A loose tolerance accepts strangers and a strict one rejects people who are
enrolled. This script compares every pair of enrolled photos, reports the false
accept and false reject rates at the default tolerance of 0.6, and suggests the
loosest tolerance that keeps false accepts within `--max-far`. It needs at
least two photos per person. With few photos the rates are rough: 1% cannot be
measured with fewer than 100 different-person pairs.

## Files

- `detect_faces.py`: Haar-cascade face detection (image/webcam)
- `enroll.py`: builds a face-embedding database from labeled photos
- `faces.py`: picks the face to enroll, and matches a face to the database
- `recognize.py`: detects + identifies faces against the enrolled database
- `evaluate.py`: false accept and false reject rates, and a suggested tolerance
- `requirements.txt`: dependencies
