import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from writer import OutputWriter


def run_source(model: YOLO, source: str, out_dir: Path, conf: float, labels: bool = True):
    """Image, video or directory. Frames are streamed, so long videos fit in memory."""
    writer = OutputWriter(out_dir)
    last_path = None
    for result in model.predict(source=source, conf=conf, save=False, verbose=False, stream=True):
        # BGR numpy array with boxes (and, unless hidden, class/confidence labels) drawn
        annotated = result.plot(labels=labels, conf=labels)
        out_path = writer.write(result.path, annotated)
        if out_path != last_path:
            print(f"Saving: {out_path}")
            last_path = out_path

        for box in result.boxes:
            cls_id = int(box.cls.item())
            label = model.names[cls_id]
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = [round(v, 1) for v in box.xyxy[0].tolist()]
            print(f"  {label:<15} conf={confidence:.2f} box=({x1}, {y1}, {x2}, {y2})")
    writer.close()


def run_webcam(model: YOLO, conf: float, labels: bool = True, cam_index: int = 0):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {cam_index}")

    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(source=frame, conf=conf, verbose=False)
        annotated = results[0].plot(labels=labels, conf=labels)
        cv2.imshow("Object Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Run YOLOv8 object detection")
    parser.add_argument("source", nargs="?", default=None,
                         help="Path to image/video/directory. Omit to use webcam.")
    parser.add_argument("--weights", default="yolov8n.pt",
                         help="Path to weights (pretrained COCO by default, or a fine-tuned .pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--out-dir", default="./outputs")
    parser.add_argument("--hide-labels", action="store_true",
                        help="Draw boxes only, without class names and confidences "
                             "(clearer when there are many small objects)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)

    if args.source is None:
        run_webcam(model, args.conf, labels=not args.hide_labels)
    else:
        run_source(model, args.source, out_dir, args.conf, labels=not args.hide_labels)


if __name__ == "__main__":
    main()
