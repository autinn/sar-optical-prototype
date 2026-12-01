import json

import numpy as np
import pytest
import torch

from sar_optical_prototype.data.tiles import (OFFICIAL_SAR_MEAN, OFFICIAL_SAR_STD, FullTiles, HiddenClassMask, Tiles,
                                              TrainCrops, run_tiles)
from tests.conftest import PATCH, SIZE, cells

CFG = {"norm": "official", "z_clip": 10.0}


@pytest.mark.parametrize("crop", [32, 64, 128])
def test_crops_keep_sar_optical_and_mask_aligned(data_root, crop):
    tiles = Tiles(data_root, "train", norm="official", rgb_norm="imagenet")
    ds = TrainCrops(tiles, crop)
    torch.manual_seed(0)
    for i in range(20):
        b = ds[i]
        sar = b["sar"][0].numpy() * OFFICIAL_SAR_STD + OFFICIAL_SAR_MEAN - (b["row"] if b["row"] else 0)
        valid = ~b["blank"].numpy()
        cell = np.round(sar).astype(np.int64)
        m = b["mask"].numpy()
        labelled = (m != 255) & valid
        assert np.array_equal((cell % 8)[labelled], m[labelled])
        r = b["rgb"][0].numpy() * (0.229 * 255) + 0.485 * 255
        assert np.allclose(r[valid], (cell % 256)[valid], atol=1e-3)
        assert b["sar"].shape == (1, crop, crop) and b["rgb"].shape == (3, crop, crop)


def test_crop_must_fit_the_patch_grid(data_root):
    tiles = Tiles(data_root, "train")
    with pytest.raises(ValueError):
        TrainCrops(tiles, 40)
    with pytest.raises(ValueError):
        TrainCrops(tiles, SIZE + PATCH)


def test_official_and_pooled_normalisation(data_root):
    raw = np.array([[-1.0, 0.0, 255.0]], np.float16)
    off = Tiles(data_root, "train", norm="official").input(raw)[0]
    assert np.allclose(off, (raw.astype(np.float32) - OFFICIAL_SAR_MEAN) / OFFICIAL_SAR_STD)   # no-data kept, as official
    pooled = Tiles(data_root, "train", norm="pooled", z_clip=3.0).input(raw)[0]
    assert pooled[0, 0] == 0.0 and pooled[0, 2] == 3.0                                         # no-data -> 0, clipped
    with pytest.raises(ValueError):
        Tiles(data_root, "train", norm="tile")


def test_train_cities_and_limit(data_root):
    t = run_tiles(data_root, {**CFG, "train_cities": ["Nanjing"]}, "train")
    assert t.cities == ["Nanjing", "Nanjing"] and t.rows.tolist() == [0, 1]
    assert len(run_tiles(data_root, CFG, "heldout", limit=1)) == 1


def test_hidden_class_only_outside_kept_cities(data_root):
    t = run_tiles(data_root, {**CFG, "hide_class": "Road", "hide_keep_cities": ["Singapore"]}, "train")
    assert isinstance(t.mask, HiddenClassMask)
    road = 2
    for row, city in zip(t.rows, t.cities):
        has_road = (np.asarray(t.mask[row]) == road).any()
        assert has_road == (city == "Singapore")
    assert not (run_tiles(data_root, {**CFG, "hide_class": "Road", "hide_keep_cities": ["Singapore"]}, "test")
                .mask[0] == 255).all()


def test_rotterdam_raw_changes_only_rotterdam(data_root):
    a = Tiles(data_root, "train", rgb_norm="official", rotterdam_rgb="stretched")
    b = Tiles(data_root, "train", rgb_norm="official", rotterdam_rgb="raw")
    for row, city in zip(a.rows, a.cities):
        same = np.array_equal(a.rgb_input(a.rgb[row], row), b.rgb_input(b.rgb[row], row))
        assert same == (city != "Netherlands-Rotterdam")


def test_full_tiles_centre_crop_and_optical(data_root):
    t = Tiles(data_root, "val")
    b = FullTiles(t, optical=True, crop=64)[1]
    assert b["sar"].shape == (1, 64, 64) and b["rgb"].shape == (3, 64, 64) and b["row"] == 1
    assert "rgb" not in FullTiles(t)[0]


def test_soft_labels_follow_the_crop_and_augmentation(data_root, tmp_path):
    """A teacher 'probability' map equal to the mask (one-hot at 1/4 resolution) stays aligned with the mask."""
    import shutil
    root = tmp_path / "d"
    shutil.copytree(data_root, root)
    t = Tiles(root, "train")
    n, f = len(t.sar), 4
    soft = np.zeros((n, 8, SIZE // f, SIZE // f), np.uint8)
    m = (cells() % 8)[::f, ::f]
    for c in range(8):
        soft[:, c] = np.where(m == c, 255, 0)
    np.save(root / "soft.npy", soft)
    t = Tiles(root, "train", soft="soft.npy")
    torch.manual_seed(1)
    for i in range(10):
        b = TrainCrops(t, 64)[i]
        up = b["soft"].float().argmax(0).repeat_interleave(f, 0).repeat_interleave(f, 1)
        labelled = b["mask"] != 255
        assert torch.equal(up[labelled], b["mask"][labelled])


def test_index_and_stats_are_read(data_root):
    assert json.loads((data_root / "index.json").read_text())["train"][2][0] == "Netherlands-Rotterdam"
