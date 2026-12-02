"""Tiles, crops and whole-tile datasets over the arrays written by data.earthmiss / data.whu.

Arrays are memory-mapped. SAR is standardised with the official EarthMiss constants (`norm: official`, applied to
every pixel as the official loader does) or with the training split's pooled statistics (`norm: pooled`, WHU;
pixels without data become 0 and values are clipped at z_clip). The optical tiles are standardised with the ImageNet
statistics (`rgb_norm: imagenet`), the SAT-493M statistics DINOv3-sat expects (`sat`) or the official EarthMiss
constants (`official`, used only by the equivalence check). Training crops start on multiples of 16 px (the ViT
patch), and flips and 90-degree rotations are applied identically to SAR, optical, mask and soft labels.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from sar_optical_prototype.data.classes import CLASSES

PATCH = 16
IGNORE = 255
STD_FLOOR = 1.0    # in SAR units (0-255)
# configs/metadata/EarthMiss.py in the official repository (0-255 scale)
OFFICIAL_SAR_MEAN, OFFICIAL_SAR_STD = 63.30051921735858, 68.20405016
OFFICIAL_RGB_MEAN = [111.97261949846957, 118.42392668739762, 115.031314378774]
OFFICIAL_RGB_STD = [72.97088063, 72.98526569, 81.91774359]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SAT_MEAN, SAT_STD = [0.430, 0.411, 0.296], [0.213, 0.156, 0.143]   # DINOv3 SAT-493M


class Tiles:
    """One split's SAR, mask and (when {split}_rgb.npy exists) optical tiles, plus optional teacher soft labels.

    cities: keep only these cities (WHU: scenes). soft: a .npy of per-pixel teacher probabilities
    ((T, C, H/f, W/f) uint8 x 255, distill.generate), indexed by tile row like the other arrays.
    rotterdam_rgb: "raw" undoes the conversion's stretch of Rotterdam's optical (as the official loader reads it).
    """

    def __init__(self, root, split, norm="official", z_clip=10.0, limit=None, cities=None, rgb_norm="imagenet",
                 rotterdam_rgb="stretched", soft=None):
        root = Path(root)
        self.sar = np.load(root / f"{split}_sar.npy", mmap_mode="r")
        self.mask = np.load(root / f"{split}_mask.npy", mmap_mode="r")
        index = [tuple(t) for t in json.loads((root / "index.json").read_text())[split]]
        keep = [i for i, (city, _) in enumerate(index) if cities is None or city in set(cities)]
        if limit:
            keep = keep[:limit]
        self.rows = np.array(keep, dtype=np.int64)
        self.cities = [index[i][0] for i in keep]
        self.size = self.sar.shape[-1]
        self.channels = 1
        self.z_clip = z_clip
        # float64 scalars, so (float32 SAR - mean) / std is computed in float64 before the cast, as it always was
        if norm == "official":
            self.sar_mean, self.sar_std, self.official = np.float64(OFFICIAL_SAR_MEAN), np.float64(OFFICIAL_SAR_STD), True
        elif norm == "pooled":
            p = json.loads((root / "sar_stats.json").read_text())["pooled_train"]
            self.sar_mean, self.sar_std = np.float64(p["mean"]), np.float64(max(p["std"], STD_FLOOR))
            self.official = False
        else:
            raise ValueError(f"unknown norm {norm!r}; use official or pooled")

        self.soft, self.soft_factor = None, None
        if soft:
            self.soft = np.load(root / soft, mmap_mode="r")
            if len(self.soft) != len(self.sar) or self.size % self.soft.shape[-1]:
                raise ValueError(f"{soft}: shape {self.soft.shape} does not match {len(self.sar)} tiles of {self.size} px")
            self.soft_factor = self.size // self.soft.shape[-1]

        if rotterdam_rgb not in ("stretched", "raw"):
            raise ValueError(f"unknown rotterdam_rgb {rotterdam_rgb!r}; use stretched or raw")
        self.unstretch = {}
        if rotterdam_rgb == "raw":
            stretch = json.loads((root / "sar_stats.json").read_text()).get("optical_stretch", {})
            by_city = {c: (np.asarray(v["low"], np.float32), np.asarray(v["high"], np.float32))
                       for c, v in stretch.items() if v}
            self.unstretch = {int(r): by_city[c] for r, c in zip(self.rows, self.cities) if c in by_city}
        self.rgb = None
        if (root / f"{split}_rgb.npy").exists():
            self.rgb = np.load(root / f"{split}_rgb.npy", mmap_mode="r")
            if len(self.rgb) != len(self.sar):
                raise ValueError(f"{split}_rgb.npy has {len(self.rgb)} tiles but {split}_sar.npy has {len(self.sar)}")
            mean, std = {"imagenet": (np.array(IMAGENET_MEAN) * 255, np.array(IMAGENET_STD) * 255),
                         "sat": (np.array(SAT_MEAN) * 255, np.array(SAT_STD) * 255),
                         "official": (np.array(OFFICIAL_RGB_MEAN), np.array(OFFICIAL_RGB_STD))}[rgb_norm]
            self.rgb_mean, self.rgb_std = mean, std

    def __len__(self):
        return len(self.rows)

    def input(self, sar, row=None):
        """(H, W) SAR -> (1, H, W) float32 model input."""
        sar = np.asarray(sar).astype(np.float32)
        z = (sar - self.sar_mean) / self.sar_std
        if not self.official:
            nodata = sar < 0
            if self.z_clip:
                z = np.clip(z, -self.z_clip, self.z_clip)
            z[nodata] = 0.0
        return z.astype(np.float32)[None]

    def rgb_input(self, rgb, row=None):
        """(H, W, 3) uint8 -> (3, H, W) float32 standardised (tile `row` unstretched first if requested)."""
        rgb = np.asarray(rgb, dtype=np.float32)
        if row is not None and int(row) in self.unstretch:
            low, high = self.unstretch[int(row)]
            rgb = low + rgb / 255.0 * (high - low)
        return ((rgb - self.rgb_mean) / self.rgb_std).astype(np.float32).transpose(2, 0, 1)


class HiddenClassMask:
    """A mask array whose `cls` pixels read as unlabelled (255) in the tiles of `rows` (global row indices)."""

    def __init__(self, mask, cls, rows):
        self.mask, self.cls, self.rows = mask, int(cls), frozenset(int(r) for r in rows)
        self.shape = mask.shape

    def __len__(self):
        return len(self.mask)

    def __getitem__(self, key):
        row = key[0] if isinstance(key, tuple) else key
        m = np.asarray(self.mask[key])
        if int(row) in self.rows:
            m = np.where(m == self.cls, np.uint8(255), m).astype(m.dtype)
        return m


def hide_class_labels(tiles, cfg, strict=True):
    """Config `hide_class` + `hide_keep_cities`: that class's labels are hidden in every training tile outside
    those cities (the Water-made-rare setting). Images are untouched."""
    name = cfg.get("hide_class")
    if not name:
        return tiles
    if name not in CLASSES:
        raise ValueError(f"hide_class {name!r} is not one of {CLASSES}")
    keep = set(cfg.get("hide_keep_cities") or ())
    if strict and keep - set(tiles.cities):
        raise ValueError(f"hide_keep_cities not in the training tiles: {sorted(keep - set(tiles.cities))}")
    rows = [r for r, c in zip(tiles.rows, tiles.cities) if c not in keep]
    tiles.mask = HiddenClassMask(tiles.mask, CLASSES.index(name), rows)
    return tiles


def run_tiles(root, cfg, role, limit=None):
    """Tiles of a run for role "train" (with train_cities, hide_class and soft labels applied), "heldout"
    (validation split) or "test"."""
    common = dict(norm=cfg["norm"], z_clip=cfg["z_clip"], limit=limit, rgb_norm=cfg.get("rgb_norm", "imagenet"),
                  rotterdam_rgb=cfg.get("rotterdam_rgb", "stretched"))
    if role == "train":
        tiles = Tiles(root, "train", cities=cfg.get("train_cities") or None,
                      soft=cfg.get("kd_path") if cfg.get("kd_weight") else None, **common)
        return hide_class_labels(tiles, cfg, strict=limit is None)
    if role not in ("heldout", "test"):
        raise ValueError(f"unknown role {role!r}; use train, heldout or test")
    return Tiles(root, "val" if role == "heldout" else "test", **common)


def input_channels(cfg):
    """Channels of the model input: 1 for SAR (deployment), 3 for the optical-input reference (input: rgb)."""
    mode = cfg.get("input", "sar")
    if mode not in ("sar", "rgb"):
        raise ValueError(f"unknown input {mode!r}; use sar or rgb")
    return 3 if mode == "rgb" else 1


def model_input(batch, mode="sar"):
    return batch["rgb"] if mode == "rgb" else batch["sar"]


def blank_pixels(raw):
    """(H, W) bool: SAR pixels without signal (exact 0 or the -1 no-data value; Rotterdam's no-data regions)."""
    return np.asarray(raw) <= 0


def augment(a, k, flip):
    """Rotate by k quarter turns and optionally mirror, over the first two (spatial) axes."""
    a = np.rot90(a, k, axes=(0, 1))
    return np.flip(a, axis=1) if flip else a


class TrainCrops(Dataset):
    """Random 16-px-aligned crops of SAR, optical, mask and soft labels with one shared flip/rotation.
    One epoch visits each tile `crops_per_tile` times; positions and augmentations come from torch's RNG."""

    def __init__(self, tiles, crop=512, crops_per_tile=4, augment=True):
        if crop % PATCH or crop > tiles.size:
            raise ValueError(f"crop must be a multiple of {PATCH} and at most {tiles.size}")
        self.tiles, self.crop, self.crops_per_tile, self.augment = tiles, crop, crops_per_tile, augment

    def __len__(self):
        return len(self.tiles) * self.crops_per_tile

    def __getitem__(self, i):
        t = self.tiles
        row = int(t.rows[i % len(t)])
        cells = (t.size - self.crop) // PATCH + 1
        gy, gx = (int(v) for v in torch.randint(cells, (2,)))
        y, x, c = gy * PATCH, gx * PATCH, self.crop
        raw = np.asarray(t.sar[row, y:y + c, x:x + c])
        arrays = {"sar": t.input(raw, row).transpose(1, 2, 0), "mask": np.asarray(t.mask[row, y:y + c, x:x + c]),
                  "blank": blank_pixels(raw)}
        if t.rgb is not None:
            arrays["rgb"] = t.rgb_input(t.rgb[row, y:y + c, x:x + c], row).transpose(1, 2, 0)
        if t.soft is not None:   # teacher probabilities at 1/f resolution (crops are 16-px aligned)
            f = t.soft_factor
            arrays["soft"] = np.asarray(t.soft[row, :, y // f:(y + c) // f, x // f:(x + c) // f]).transpose(1, 2, 0)
        if self.augment:
            k, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))
            arrays = {key: augment(a, k, flip) for key, a in arrays.items()}
        out = {"sar": torch.from_numpy(np.array(arrays["sar"].transpose(2, 0, 1))),
               "mask": torch.from_numpy(np.array(arrays["mask"])).long(),
               "blank": torch.from_numpy(np.array(arrays["blank"])), "row": row}
        for key in ("rgb", "soft"):
            if key in arrays:
                out[key] = torch.from_numpy(np.array(arrays[key].transpose(2, 0, 1)))
        return out


class FullTiles(Dataset):
    """Whole tiles (or their central `crop` pixels) in order: SAR, mask, blank pixels and, with `optical`, the
    optical tile. Evaluation reads SAR only; the covariance-mask pass and the prototypes read both."""

    def __init__(self, tiles, optical=False, crop=None):
        if optical and tiles.rgb is None:
            raise ValueError("optical=True but the split has no optical array")
        self.tiles, self.optical, self.crop = tiles, optical, crop

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, i):
        t = self.tiles
        row = int(t.rows[i])
        y0 = (t.size - self.crop) // 2 if self.crop else 0
        y1 = y0 + (self.crop or t.size)
        raw = np.asarray(t.sar[row, y0:y1, y0:y1])
        out = {"sar": torch.from_numpy(t.input(raw, row)),
               "mask": torch.from_numpy(np.array(t.mask[row, y0:y1, y0:y1])).long(),
               "blank": torch.from_numpy(blank_pixels(raw)), "row": row}
        if self.optical:
            out["rgb"] = torch.from_numpy(t.rgb_input(t.rgb[row, y0:y1, y0:y1], row))
        return out


class Subset(Dataset):
    """A seeded random subset of a dataset (the tiles the covariance mask is computed on)."""

    def __init__(self, dataset, n, seed=0):
        self.dataset = dataset
        g = torch.Generator().manual_seed(seed)
        self.idx = (torch.randperm(len(dataset), generator=g)[:n].tolist() if n and n < len(dataset)
                    else list(range(len(dataset))))

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.dataset[self.idx[i]]
