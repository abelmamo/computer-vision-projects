"""
Measures how well an enrolled database separates people, and which distance
threshold to use, from the photos already in it (at least two per person).

Every pair of photos is compared. Two photos of one person should be close
and photos of different people far apart, so at a given threshold there are
two kinds of error:

  false reject  same person, but the distance is above the threshold
  false accept  different people, but the distance is within the threshold
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def pair_distances(encodings, names):
    """Distances of all same-person pairs and of all different-person pairs."""
    encodings, names = np.asarray(encodings, dtype=float), np.asarray(names)
    i, j = np.triu_indices(len(names), k=1)
    distances = np.linalg.norm(encodings[i] - encodings[j], axis=1)
    same = names[i] == names[j]
    return distances[same], distances[~same]


def error_rates(same: np.ndarray, different: np.ndarray, threshold: float) -> dict:
    return {"threshold": round(float(threshold), 3),
            "false_reject_rate": float((same > threshold).mean()),
            "false_accept_rate": float((different <= threshold).mean())}


def threshold_for_far(same: np.ndarray, different: np.ndarray, max_far: float) -> dict:
    """The loosest threshold on a 0.001 grid whose false accept rate is at most max_far."""
    best = error_rates(same, different, 0.0)
    for threshold in np.arange(0.001, 1.5, 0.001):
        rates = error_rates(same, different, threshold)
        if rates["false_accept_rate"] > max_far:
            break
        best = rates
    return best


def main():
    parser = argparse.ArgumentParser(description="False accept and false reject rates of a face database")
    parser.add_argument("--db", default="known_faces.pkl", help="Database built by enroll.py")
    parser.add_argument("--max-far", type=float, default=0.01,
                        help="Highest acceptable false accept rate")
    parser.add_argument("--out", default="results/metrics.json")
    args = parser.parse_args()

    with open(args.db, "rb") as f:
        db = pickle.load(f)
    same, different = pair_distances(db["encodings"], db["names"])
    if len(same) == 0 or len(different) == 0:
        parser.error("need at least two people, and at least two photos of one of them")

    metrics = {
        "people": len(set(db["names"])),
        "photos": len(db["names"]),
        "same_person_pairs": len(same),
        "different_person_pairs": len(different),
        "default_tolerance": error_rates(same, different, 0.6),
        "suggested": threshold_for_far(same, different, args.max_far),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
