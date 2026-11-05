"""
Nucleus segmentation from a (real or predicted) DNA stain image: smooth,
threshold, then split touching nuclei with a distance-transform watershed.
The same function is used on the real stain, on the virtual stain and on the
phase-based baseline, so the comparison is about the image, not the method.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.morphology import remove_small_objects
from skimage.segmentation import watershed


def segment_nuclei(image: np.ndarray, threshold: float, min_area: int = 12, min_distance: int = 4) -> np.ndarray:
    smooth = ndi.gaussian_filter(image.astype(np.float64), 1.0)
    mask = smooth > threshold
    mask = remove_small_objects(ndi.binary_fill_holes(mask), max_size=min_area)
    if not mask.any():
        return np.zeros(image.shape, dtype=np.int32)
    distance = ndi.distance_transform_edt(mask)
    distance = ndi.gaussian_filter(distance, 1.0)
    labels_cc, _ = ndi.label(mask)
    peaks = peak_local_max(distance, min_distance=min_distance, labels=labels_cc, exclude_border=False)
    markers = np.zeros(image.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return watershed(-distance, markers, mask=mask).astype(np.int32)


def match_instances(gt: np.ndarray, pred: np.ndarray, iou_threshold: float = 0.5):
    """(true positives, false positives, false negatives) at IoU > threshold."""
    n_gt, n_pred = int(gt.max()), int(pred.max())
    if n_gt == 0 or n_pred == 0:
        return 0, n_pred, n_gt
    pair = gt.ravel().astype(np.int64) * (n_pred + 1) + pred.ravel()
    inter = np.bincount(pair, minlength=(n_gt + 1) * (n_pred + 1)).reshape(n_gt + 1, n_pred + 1)[1:, 1:]
    area_gt = np.bincount(gt.ravel(), minlength=n_gt + 1)[1:]
    area_pred = np.bincount(pred.ravel(), minlength=n_pred + 1)[1:]
    iou = inter / np.maximum(area_gt[:, None] + area_pred[None, :] - inter, 1)
    tp = int((iou > iou_threshold).sum())
    return tp, n_pred - tp, n_gt - tp


def f1_score(gts, preds) -> dict:
    tp = fp = fn = 0
    for g, p in zip(gts, preds):
        a, b, c = match_instances(g, p)
        tp, fp, fn = tp + a, fp + b, fn + c
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4),
            "true_positives": tp, "false_positives": fp, "false_negatives": fn}
