"""Tests for the binary segmentation project, with synthetic data only."""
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
