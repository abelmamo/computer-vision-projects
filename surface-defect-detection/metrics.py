"""Image- and pixel-level metrics for anomaly detection. A higher score means more anomalous."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import DEFECT_TYPES, GOOD


def threshold_for_recall(scores: np.ndarray, labels: np.ndarray, target_recall: float = 0.95) -> float:
    """Highest threshold that flags at least `target_recall` of the defective images.

    An image is flagged as defective when its score is >= the threshold.
    """
    defect_scores = np.sort(scores[labels == 1])[::-1]
    k = int(np.ceil(target_recall * len(defect_scores)))
    return float(defect_scores[k - 1])


def operating_point(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    flagged = scores >= threshold
    tp = int((flagged & (labels == 1)).sum())
    fp = int((flagged & (labels == 0)).sum())
    fn = int((~flagged & (labels == 1)).sum())
    tn = int((~flagged & (labels == 0)).sum())
    return {
        "recall": tp / max(tp + fn, 1),
        "false_positive_rate": fp / max(fp + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def image_metrics(scores: np.ndarray, labels: np.ndarray, types: list[str]) -> dict:
    types = np.array(types)
    out = {
        "auroc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "auroc_by_type": {},
    }
    good = types == GOOD
    for defect_type in DEFECT_TYPES:
        sel = good | (types == defect_type)
        if (types == defect_type).any():
            out["auroc_by_type"][defect_type] = float(roc_auc_score(labels[sel], scores[sel]))
    return out


def recall_by_type(scores: np.ndarray, types: list[str], threshold: float) -> dict:
    types = np.array(types)
    return {t: float((scores[types == t] >= threshold).mean()) for t in DEFECT_TYPES if (types == t).any()}


def bootstrap_auroc(scores: dict, labels: np.ndarray, groups: np.ndarray, n_boot: int = 2000,
                    seed: int = 0, pairs: list[tuple[str, str]] = ()) -> dict:
    """95% confidence intervals for image AUROC, resampling whole tiles.

    `scores` maps a method name to its image scores, `groups` gives each
    image's tile id. Photos of one tile are not independent, so whole tiles
    are resampled with replacement, not single images. For each (a, b) in
    `pairs`, also the interval of AUROC(a) - AUROC(b) on the same resamples.
    """
    rng = np.random.RandomState(seed)
    unique = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in unique}
    draws = {m: [] for m in scores}
    diffs = {f"{a} - {b}": [] for a, b in pairs}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.choice(unique, len(unique), replace=True)])
        if labels[idx].min() == labels[idx].max():
            continue
        auc = {m: roc_auc_score(labels[idx], s[idx]) for m, s in scores.items()}
        for m in scores:
            draws[m].append(auc[m])
        for a, b in pairs:
            diffs[f"{a} - {b}"].append(auc[a] - auc[b])

    def summary(values):
        values = np.array(values)
        return {"low": float(np.percentile(values, 2.5)), "high": float(np.percentile(values, 97.5))}

    out = {"n_tiles": int(len(unique)), "n_resamples": int(len(next(iter(draws.values())))),
           "auroc_95ci": {m: summary(v) for m, v in draws.items()}}
    if pairs:
        out["difference_95ci"] = {k: {**summary(v), "share_above_zero": float(np.mean(np.array(v) > 0))}
                                  for k, v in diffs.items()}
    return out


def pixel_metrics(maps: np.ndarray, masks: np.ndarray, types: list[str] | None = None) -> dict:
    """AUROC and average precision over every pixel of every image.

    With `types`, also the pixel AUROC within the images of each defect type
    (defect pixels against the defect-free pixels of those same images).
    """
    y = masks.reshape(-1).astype(np.uint8)
    s = maps.reshape(-1)
    out = {
        "auroc": float(roc_auc_score(y, s)),
        "average_precision": float(average_precision_score(y, s)),
        "defect_pixel_fraction": float(y.mean()),
    }
    if types is not None:
        types = np.array(types)
        out["auroc_by_type"] = {}
        for defect_type in DEFECT_TYPES:
            sel = types == defect_type
            if masks[sel].any():
                out["auroc_by_type"][defect_type] = float(
                    roc_auc_score(masks[sel].reshape(-1), maps[sel].reshape(-1)))
    return out
