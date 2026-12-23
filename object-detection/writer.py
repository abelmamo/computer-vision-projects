from pathlib import Path

import cv2

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


class OutputWriter:
    """
    Saves annotated frames under out_dir: one image file per input image, and
    one .mp4 per input video, with that video's frame rate.
    """

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.videos = {}

    def write(self, source_path, frame) -> Path:
        source_path = Path(source_path)
        if source_path.suffix.lower() not in VIDEO_EXTENSIONS:
            out_path = self.out_dir / f"detected_{source_path.name}"
            cv2.imwrite(str(out_path), frame)
            return out_path

        out_path = self.out_dir / f"detected_{source_path.stem}.mp4"
        if source_path not in self.videos:
            capture = cv2.VideoCapture(str(source_path))
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            capture.release()
            height, width = frame.shape[:2]
            self.videos[source_path] = cv2.VideoWriter(
                str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        self.videos[source_path].write(frame)
        return out_path

    def close(self):
        for video in self.videos.values():
            video.release()
        self.videos.clear()
