"""A small synthetic dataset in the layout of data.earthmiss.convert, so the tests need no download.

Tiles are 128 px. SAR value = the index of its 16-px cell (row * 8 + col), the mask = that index mod 8 with the
first row of cells unlabelled, and the optical tile repeats the SAR value in its first band, so any misalignment
between SAR, optical and mask after cropping and augmentation is detectable.
"""

import json
import os

import numpy as np
import pytest
from numpy.lib.format import open_memmap

os.environ.setdefault("EO_DATASET", "earthmiss")

SIZE, PATCH = 128, 16
CITIES = {"train": ["Nanjing", "Nanjing", "Netherlands-Rotterdam", "Singapore"],
          "val": ["America-Pake", "Russian-Engels"], "test": ["America-NewYork", "Peru-Callao"]}


def cells():
    g = SIZE // PATCH
    rows, cols = np.meshgrid(np.arange(SIZE) // PATCH, np.arange(SIZE) // PATCH, indexing="ij")
    return rows * g + cols


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("earthmiss")
    cell = cells()
    mask = (cell % 8).astype(np.uint8)
    mask[:PATCH] = 255
    index, stats = {}, {"tiles": {}}
    for split, cities in CITIES.items():
        n = len(cities)
        sar = open_memmap(root / f"{split}_sar.npy", "w+", np.float16, (n, SIZE, SIZE))
        msk = open_memmap(root / f"{split}_mask.npy", "w+", np.uint8, (n, SIZE, SIZE))
        rgb = open_memmap(root / f"{split}_rgb.npy", "w+", np.uint8, (n, SIZE, SIZE, 3))
        for i in range(n):
            sar[i] = cell + i
            msk[i] = mask
            rgb[i] = np.stack([cell, cell // 2, np.full_like(cell, 7 * i)], -1).astype(np.uint8)
        sar[0, -PATCH:, -PATCH:] = -1                                   # a no-data corner
        for a in (sar, msk, rgb):
            a.flush()
        index[split] = [[c, f"{split}_{i}.tif"] for i, c in enumerate(cities)]
        stats["tiles"][split] = [{"city": c, "mean": 30.0, "std": 18.0} for c in cities]
    stats["pooled_train"] = {"mean": 31.5, "std": 18.5}
    stats["optical_stretch"] = {"Netherlands-Rotterdam": {"low": [10.0, 20.0, 30.0], "high": [500.0, 600.0, 700.0]}}
    (root / "index.json").write_text(json.dumps(index))
    (root / "sar_stats.json").write_text(json.dumps(stats))
    return root


def tiny(cfg, data_root, **extra):
    """A config made CPU-sized: tiny ViT stand-in, no pretrained weights, 64-px crops, 3 steps."""
    return {**cfg, "data_root": str(data_root), "pretrained": False, "vit_model": "tiny", "crop": 64, "mask_crop": 64,
            "batch_size": 2, "workers": 0, "eval_batch_size": 1, "steps": 3, "eval_every": 3, "ckpt_every": 3,
            "log_every": 1, "meta_start_step": 1, "mask_tiles": 2, "compile": False, "channels_last": False, **extra}
