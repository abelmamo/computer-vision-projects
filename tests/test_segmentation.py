"""Tests for the binary segmentation project, with synthetic data only."""
import numpy as np
import pytest
import torch

from test_models import load_module


def test_split_is_seeded_and_disjoint():
    train_mod = load_module("image-segmentation", "train")
    data = list(range(40))
    train_a, val_a = train_mod.split_dataset(data, 0.15, seed=0)
    train_mod.torch.rand(10)  # other random calls must not change the split
    _, val_b = train_mod.split_dataset(data, 0.15, seed=0)
    _, val_c = train_mod.split_dataset(data, 0.15, seed=1)
    assert val_a.indices == val_b.indices != val_c.indices
    assert len(val_a) == 6 and not set(train_a.indices) & set(val_a.indices)


def test_small_dataset_still_gets_a_validation_image():
    train_mod = load_module("image-segmentation", "train")
    train, val = train_mod.split_dataset(list(range(4)), 0.15, seed=0)
    assert len(train) == 3 and len(val) == 1


def test_iou_and_dice_on_a_known_overlap():
    eval_mod = load_module("image-segmentation", "evaluate")
    target = np.zeros((10, 10), dtype=bool)
    pred = np.zeros((10, 10), dtype=bool)
    target[0:4, 0:5] = True   # 20 pixels
    pred[2:6, 0:5] = True     # 20 pixels, 10 of them shared
    counts = eval_mod.confusion(pred, target)
    assert counts == (10, 10, 10)
    out = eval_mod.scores(*counts)
    assert out["iou"] == pytest.approx(1 / 3)
    assert out["dice"] == out["precision"] == out["recall"] == 0.5


def test_empty_masks_and_pooling():
    eval_mod = load_module("image-segmentation", "evaluate")
    assert eval_mod.scores(0, 0, 0)["iou"] == 1.0
    assert eval_mod.scores(0, 5, 0)["dice"] == 0.0
    # A perfect large image and a missed small one: equal weight in the mean,
    # almost no weight for the small one once pixels are pooled.
    out = eval_mod.summarize([(990, 0, 0), (0, 0, 10)])
    assert out["mean_over_images"]["iou"] == 0.5
    assert out["pooled_pixels"]["iou"] == 0.99


def test_augmentation_moves_image_and_mask_together():
    data_mod = load_module("image-segmentation", "dataset")
    torch.manual_seed(0)
    mask = (torch.rand(1, 16, 16) > 0.5).float()
    augmented = data_mod.Augmented([(mask.repeat(3, 1, 1), mask)])
    seen = set()
    for _ in range(100):
        image, new_mask = augmented[0]
        assert torch.equal(image[:1], new_mask)      # still aligned
        assert new_mask.sum() == mask.sum()          # nothing lost
        seen.add(tuple(new_mask.flatten().tolist()))
    assert len(seen) == 8                            # 4 rotations x optional flip


def test_dice_loss_penalizes_a_missed_small_object_more_than_bce():
    losses = load_module("image-segmentation", "losses")
    target = torch.zeros(1, 1, 32, 32)
    target[..., :4, :4] = 1.0                       # 1.6% of the pixels
    perfect = (target * 2 - 1) * 20
    missed = torch.full_like(target, -4.0)          # predicts background everywhere
    combined, bce = losses.BCEDiceLoss(), torch.nn.BCEWithLogitsLoss()
    assert combined(perfect, target) < 1e-3
    assert bce(missed, target) < 0.1                # cross-entropy barely notices
    assert combined(missed, target) > 0.8

    logits = torch.zeros_like(target, requires_grad=True)
    combined(logits, target).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


@pytest.mark.parametrize("plain", [False, True])
def test_checkpoint_rebuilds_the_trained_width(tmp_path, plain):
    unet = load_module("image-segmentation", "unet")
    predict = load_module("image-segmentation", "predict")
    width = 64 if plain else 8       # checkpoints without a width are 64 wide
    model = unet.UNet(num_classes=1, base_channels=width).eval()
    saved = model.state_dict() if plain else {"model_state": model.state_dict(), "base_channels": width}
    torch.save(saved, tmp_path / "unet.pt")
    loaded = predict.load_model(str(tmp_path / "unet.pt"), torch.device("cpu"))
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(loaded(x), model(x))


def test_label_maps_become_binary_masks(tmp_path):
    from PIL import Image

    prepare = load_module("image-segmentation", "prepare_dsb2018")
    for folder in ("images", "masks"):
        (tmp_path / "raw" / folder).mkdir(parents=True)
    labels = np.zeros((20, 20), np.uint16)
    labels[2:8, 2:8], labels[10:16, 10:16] = 1, 300     # ids above 255 must survive
    Image.fromarray(labels).save(tmp_path / "raw" / "masks" / "a.tif")
    Image.fromarray(labels * 10).save(tmp_path / "raw" / "images" / "a.tif")

    assert prepare.convert(tmp_path / "raw", tmp_path / "out") == 1
    mask = np.array(Image.open(tmp_path / "out" / "masks" / "a.png"))
    assert set(np.unique(mask)) == {0, 255} and (mask > 0).sum() == 72
