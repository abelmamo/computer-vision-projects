import csv

import numpy as np
import pytest

from test_models import load_module


def test_areas_are_converted_to_microns(tmp_path):
    segment = load_module("biomedical-cell-segmentation", "segment")
    labels = np.zeros((40, 40), dtype=int)
    labels[5:25, 5:25] = 1                         # 400 pixels
    image = np.ones((40, 40), dtype=float)

    segment.save_stats_csv(labels, image, str(tmp_path / "px.csv"))
    segment.save_stats_csv(labels, image, str(tmp_path / "um.csv"), pixel_size_um=0.5)
    plain = next(csv.DictReader(open(tmp_path / "px.csv")))
    scaled = next(csv.DictReader(open(tmp_path / "um.csv")))

    assert "area_um2" not in plain
    assert float(scaled["area_px"]) == 400
    assert float(scaled["area_um2"]) == 100        # 400 pixels x 0.25 square microns
    assert float(scaled["equivalent_diameter_um"]) == pytest.approx(11.284, abs=1e-3)
