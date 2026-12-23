"""
Fast checks that run on CPU in a few seconds, with synthetic data only.
They cover model output shapes, target derivation and the instance
matching used for evaluation, so a refactor that breaks any of them fails CI.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_module(project: str, name: str):
    """Imports <project>/<name>.py with that project folder on sys.path."""
    project_dir = str(ROOT / project)
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)
    for cached in ("dataset", "unet", "model", "segment", "train", "evaluate", "predict",
                   "patchcore", "metrics", "autoencoder", "faces", "writer", "losses", "detect",
                   "prepare_dsb2018"):
        sys.modules.pop(cached, None)
    spec = importlib.util.spec_from_file_location(f"{project}_{name}", ROOT / project / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.remove(project_dir)
    return module


def test_classifier_output_shape():
    model_mod = load_module("image-classifier", "model")
    model = model_mod.SimpleCNN(num_classes=10).eval()
    logits = model(torch.randn(4, 3, 32, 32))
    assert logits.shape == (4, 10)


@pytest.mark.parametrize("size", [64, 100])
def test_binary_unet_preserves_size(size):
    unet_mod = load_module("image-segmentation", "unet")
    model = unet_mod.UNet(in_channels=3, num_classes=1, base_channels=16).eval()
    out = model(torch.randn(1, 3, size, size))
    assert out.shape[-2:] == (size, size)


def test_nuclei_unet_has_two_output_channels():
    unet_mod = load_module("biomedical-cell-segmentation", "unet")
    model = unet_mod.NucleiUNet(in_channels=1).eval()
    out = model(torch.randn(2, 1, 64, 64))
    assert out.shape == (2, 2, 64, 64)


def test_nuclei_targets_from_label_map(tmp_path):
    import skimage.io

    dataset_mod = load_module("biomedical-cell-segmentation", "dataset")
    (tmp_path / "images").mkdir()
    (tmp_path / "masks").mkdir()

    image = np.zeros((40, 40), dtype=np.uint8)
    label = np.zeros((40, 40), dtype=np.uint16)
    label[5:15, 5:15] = 1
    label[15:25, 5:15] = 2  # touches nucleus 1
    image[label > 0] = 200
    skimage.io.imsave(tmp_path / "images" / "a.tif", image, check_contrast=False)
    skimage.io.imsave(tmp_path / "masks" / "a.tif", label, check_contrast=False)

    ds = dataset_mod.NucleiDataset(str(tmp_path), img_size=40)
    x, y = ds[0]
    assert x.shape == (1, 40, 40) and y.shape == (2, 40, 40)
    assert y[0].sum() == 200  # two 10x10 nuclei
    # The border between the two touching nuclei must be marked as boundary.
    assert y[1, 14:16, 8].sum() > 0


def test_instance_matching_counts():
    eval_mod = load_module("biomedical-cell-segmentation", "evaluate")
    gt = np.zeros((10, 10), dtype=int)
    gt[0:4, 0:4] = 1
    gt[6:9, 6:9] = 2
    pred = np.zeros((10, 10), dtype=int)
    pred[0:4, 0:3] = 1   # IoU 0.75 with gt 1 -> true positive
    pred[6:9, 6:7] = 2   # IoU 0.33 with gt 2 -> false positive, gt 2 missed
    pred[0:2, 8:10] = 3  # no overlap -> false positive
    assert eval_mod.match_instances(gt, pred) == (1, 2, 1)


def test_watershed_splits_touching_nuclei():
    segment_mod = load_module("biomedical-cell-segmentation", "segment")
    foreground = np.zeros((20, 30))
    foreground[5:15, 3:27] = 1.0      # one blob made of two nuclei
    boundary = np.zeros((20, 30))
    boundary[5:15, 14:16] = 1.0       # predicted border between them
    labels = segment_mod.instances_from_maps(foreground, boundary)
    assert labels.max() == 2


def test_small_seeds_are_dropped_but_nuclei_kept():
    segment_mod = load_module("biomedical-cell-segmentation", "segment")
    foreground = np.zeros((20, 40))
    foreground[5:15, 3:27] = 1.0      # two touching nuclei, as above
    foreground[5:8, 32:35] = 1.0      # a separate tiny nucleus
    boundary = np.zeros((20, 40))
    boundary[5:15, 14:16] = 1.0       # real border between the two nuclei
    boundary[5:15, 5:6] = 1.0         # spurious border: cuts off a 20-pixel sliver
    boundary[5:8, 32:35] = 1.0        # tiny nucleus fully covered by its boundary

    # Without a minimum seed size, the sliver becomes an extra nucleus.
    loose = segment_mod.instances_from_maps(foreground, boundary)
    assert loose.max() == 4
    # With one, the sliver is absorbed into its neighbor, and the tiny
    # nucleus that got no seed is still kept as its own instance.
    strict = segment_mod.instances_from_maps(foreground, boundary, min_seed_size=25)
    assert strict.max() == 3
    assert (strict[5:8, 32:35] > 0).all()


def test_patch_features_shape():
    patchcore_mod = load_module("surface-defect-detection", "patchcore")
    extractor = patchcore_mod.FeatureExtractor(weights_path=None, embed_dim=64)
    features = extractor(torch.rand(2, 1, 64, 64))
    assert features.shape == (2, 8, 8, 64)  # one feature per 8 x 8 pixel cell


def test_greedy_coreset_covers_a_rare_cluster():
    patchcore_mod = load_module("surface-defect-detection", "patchcore")
    gen = torch.Generator().manual_seed(0)
    common = torch.randn(500, 16, generator=gen) * 0.1
    other = torch.randn(500, 16, generator=gen) * 0.1 + 5.0
    rare = torch.randn(5, 16, generator=gen) * 0.1 - 5.0   # 0.5% of the points
    features = torch.cat([common, other, rare])
    idx = patchcore_mod.greedy_coreset(features, 3, proj_dim=16)
    # Greedy k-center picks the point farthest from everything chosen so far,
    # so three picks land in three different clusters, the rare one included.
    assert sorted((i // 500).item() for i in idx) == [0, 1, 2]


def test_nearest_distances_match_brute_force():
    patchcore_mod = load_module("surface-defect-detection", "patchcore")
    gen = torch.Generator().manual_seed(1)
    queries, bank = torch.randn(50, 32, generator=gen), torch.randn(300, 32, generator=gen)
    expected = torch.cdist(queries, bank).min(1).values
    got = patchcore_mod.nearest_distances(queries, bank, chunk=64)
    assert torch.allclose(got, expected, atol=1e-4)


def test_threshold_reaches_target_recall():
    metrics_mod = load_module("surface-defect-detection", "metrics")
    scores = np.array([0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    labels = np.array([0, 0, 1, 0, 1, 0, 1, 1, 1, 1])
    threshold = metrics_mod.threshold_for_recall(scores, labels, target_recall=0.8)
    op = metrics_mod.operating_point(scores, labels, threshold)
    assert threshold == 0.4          # the highest threshold that flags 5 of 6 defects
    assert op["recall"] >= 0.8 and op["fp"] == 1


def test_split_keeps_defects_out_of_training(tmp_path):
    from PIL import Image

    dataset_mod = load_module("surface-defect-detection", "dataset")
    folders = {"MT_Free": 20, **{f"MT_{t}": 3 for t in dataset_mod.DEFECT_TYPES}}
    for folder, n in folders.items():
        (tmp_path / folder / "Imgs").mkdir(parents=True)
        for i in range(n):
            Image.fromarray(np.zeros((8, 8), np.uint8)).save(tmp_path / folder / "Imgs" / f"{folder}_{i}.jpg")
    split = dataset_mod.split_samples(dataset_mod.find_samples(str(tmp_path)), n_val_good=4,
                                      n_test_good=6, n_calibration=2)
    assert len(split["train"]) == 8 and len(split["calibration"]) == 2
    assert not any(s.is_defect for s in split["train"] + split["calibration"])
    paths = [s.image_path for part in split.values() for s in part]
    assert len(paths) == len(set(paths)) == 35
    for part in ("val", "test"):
        assert {s.defect_type for s in split[part]} == {"good", *dataset_mod.DEFECT_TYPES}


def test_autoencoder_reconstructs_input_shape():
    ae_mod = load_module("surface-defect-detection", "autoencoder")
    model = ae_mod.ConvAutoencoder(latent_channels=8).eval()
    images = torch.rand(2, 1, 64, 64)
    scores, maps = ae_mod.reconstruction_scores(model, images)
    assert maps.shape == (2, 64, 64) and scores.shape == (2,)


def test_position_normalization_discounts_noisy_positions():
    patchcore_mod = load_module("surface-defect-detection", "patchcore")
    gen = torch.Generator().manual_seed(0)
    # Defect-free calibration tiles: the left column is naturally far noisier.
    noise = torch.ones(4, 4)
    noise[:, 0] = 5.0
    calib = 10 + torch.randn(200, 4, 4, generator=gen) * noise
    mean, std = patchcore_mod.calibrate(calib)
    test = torch.full((2, 4, 4), 10.0)
    test[0, 1, 0] = 18.0   # high, but within the normal spread of the noisy column
    test[1, 2, 2] = 16.0   # lower, but far outside the spread of a quiet position
    raw, _ = patchcore_mod.scores_and_maps(test, img_size=16)
    norm, _ = patchcore_mod.scores_and_maps(test, img_size=16, position_mean=mean, position_std=std)
    assert raw[0] > raw[1]     # raw distance ranks the noisy border first
    assert norm[1] > norm[0]   # the z-score ranks the real outlier first


def test_split_keeps_every_tile_in_one_split(tmp_path):
    from PIL import Image

    dataset_mod = load_module("surface-defect-detection", "dataset")
    # 12 defect-free tiles and one defective tile per type, each photographed
    # in 3 runs with consecutive frame numbers. Tile 0 also has a defect-free
    # crop taken from the same photos as the Crack tile.
    names = {"MT_Free": [], **{f"MT_{t}": [] for t in dataset_mod.DEFECT_TYPES}}
    frame = 0
    for tile in range(12 + len(dataset_mod.DEFECT_TYPES)):
        folder = "MT_Free" if tile < 12 else f"MT_{dataset_mod.DEFECT_TYPES[tile - 12]}"
        for run in (1, 2, 3):
            names[folder].append(f"exp{run}_num_{frame + 20 * run}")
        frame += 1000
    crack_frames = [int(n.split("_")[-1]) for n in names["MT_Crack"]]
    names["MT_Free"].append(f"exp1_num_{crack_frames[0] + 5}")
    for folder, stems in names.items():
        (tmp_path / folder / "Imgs").mkdir(parents=True)
        for stem in stems:
            Image.fromarray(np.zeros((8, 8), np.uint8)).save(tmp_path / folder / "Imgs" / f"{stem}.jpg")

    samples = dataset_mod.find_samples(str(tmp_path))
    groups = dataset_mod.tile_groups(samples)
    assert len(groups) == 17 and sorted(len(g) for g in groups)[-1] == 4
    split = dataset_mod.split_samples(samples, n_val_good=3, n_test_good=6, n_calibration=3)
    where = {s.image_path: part for part, members in split.items() for s in members}
    for group in groups:
        assert len({where[samples[i].image_path] for i in group}) == 1
    assert not any(s.is_defect for s in split["train"] + split["calibration"])


def test_bootstrap_resamples_whole_tiles():
    metrics_mod = load_module("surface-defect-detection", "metrics")
    # 10 tiles of 3 photos each: 5 defect-free tiles, 5 defective ones.
    groups = np.repeat(np.arange(10), 3)
    labels = (groups >= 5).astype(int)
    perfect = labels + 0.01 * np.arange(30)          # separates every resample
    reversed_ = -perfect                             # ranks every resample backwards
    out = metrics_mod.bootstrap_auroc({"a": perfect, "b": reversed_}, labels, groups,
                                      n_boot=200, pairs=[("a", "b")])
    assert out["n_tiles"] == 10
    assert out["auroc_95ci"]["a"]["low"] == pytest.approx(1.0)
    assert out["auroc_95ci"]["b"]["high"] == pytest.approx(0.0)
    assert out["difference_95ci"]["a - b"]["share_above_zero"] == 1.0
