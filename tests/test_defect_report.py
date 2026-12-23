import csv

from test_models import load_module


def test_folders_are_expanded_and_report_is_sorted(tmp_path):
    detect = load_module("surface-defect-detection", "detect")
    folder = tmp_path / "tiles"
    folder.mkdir()
    for name in ("b.jpg", "a.PNG", "notes.txt"):
        (folder / name).touch()
    single = tmp_path / "single.jpg"
    paths = detect.expand_inputs([str(single), str(folder)])
    assert [p.name for p in paths] == ["single.jpg", "a.PNG", "b.jpg"]

    detect.write_report([(paths[0], 1.0, 0.5, "ok"), (paths[1], 3.0, 1.5, "DEFECT")],
                        tmp_path / "report.csv")
    rows = list(csv.DictReader(open(tmp_path / "report.csv")))
    assert [r["verdict"] for r in rows] == ["DEFECT", "ok"]
    assert float(rows[0]["score_over_threshold"]) == 1.5
