"""EarthMiss (Zhou et al., 2026): download, and conversion into the arrays every script reads.

    python -m sar_optical_prototype.data.earthmiss download --out data/raw              # 20.4 GB zip from Zenodo
    python -m sar_optical_prototype.data.earthmiss convert --source data/raw/EarthMiss.zip --out data/earthmiss
    python -m sar_optical_prototype.data.earthmiss fetch-processed --out data/earthmiss  # or: the converted arrays

`convert` reads tiles straight out of the zip (nothing is unzipped) and writes, per split:

  {split}_sar.npy   (N, 1024, 1024) float16  SAR as distributed (0-255); -1 where there is no data
  {split}_mask.npy  (N, 1024, 1024) uint8    class 0..7, 255 for unlabelled pixels
  {split}_rgb.npy   (N, 1024, 1024, 3) uint8 optical

plus index.json (tile order per split) and sar_stats.json (SAR statistics and the optical rescaling per city).
Rotterdam's optical tiles hold raw WorldView-2 values (about 1-1700) while the other cities are 8-bit; any city
whose optical exceeds 255 is mapped to 0-255 with per-band 1st/99th percentiles measured on a sample of its tiles.
The split holds out whole cities, as the official configs/metadata/EarthMiss.py.
"""

import argparse
import hashlib
import io
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile
from numpy.lib.format import open_memmap

ZIP_URL = "https://zenodo.org/api/records/17231107/files/EarthMiss.zip/content"
ZIP_MD5 = "452d5718aac85f4aecef5a07d427e74c"
ZIP_BYTES = 20_380_897_412
PROCESSED_REPO = "autinnn/earthmiss-processed-public"   # the arrays below, on the Hugging Face Hub (CC BY 4.0)

TRAIN = ["America-Eugene", "America-Louisville", "French-Paris", "Morocco-Casablanca",
         "Nanjing", "Netherlands-Rotterdam", "Singapore"]
VAL = ["Australia-PortHedland", "America-Pake", "Russian-Engels"]
TEST = ["America-NewYork", "Japan-Hakodate", "Peru-Callao"]
CITY_SPLIT = {**{c: "train" for c in TRAIN}, **{c: "val" for c in VAL}, **{c: "test" for c in TEST}}
ROTTERDAM = "Netherlands-Rotterdam"

SPLITS = ("train", "val", "test")
SIZE = 1024
IGNORE = 255
NODATA = -1.0        # SAR value where the sensor has no data; always unlabelled in the masks
STRETCH_TILES = 40   # tiles sampled to measure a raw-valued city's optical percentiles
STRETCH_PCT = (1, 99)


# ---------------------------------------------------------------- download
def md5sum(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url, dest, expected_bytes=None, tries=20):
    """Stream to dest + '.part', resuming after any failure, then rename."""
    import requests
    dest = Path(dest)
    part = Path(str(dest) + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if expected_bytes and have == expected_bytes:
            break
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, headers=headers, stream=True, timeout=(15, 120)) as r:
                if r.status_code == 429:
                    time.sleep(int(r.headers.get("Retry-After", 30)))
                    continue
                if have and r.status_code != 206:
                    raise RuntimeError(f"server ignored the resume request (HTTP {r.status_code})")
                r.raise_for_status()
                with part.open("ab") as f:
                    for block in r.iter_content(1 << 23):
                        f.write(block)
            if not expected_bytes:
                break
        except Exception as e:  # network errors: wait and resume from what is on disk
            print(f"  download interrupted ({type(e).__name__}: {e}); resuming", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    else:
        raise RuntimeError(f"download failed after {tries} attempts")
    if expected_bytes and part.stat().st_size != expected_bytes:
        raise RuntimeError(f"size {part.stat().st_size} != expected {expected_bytes}")
    part.rename(dest)
    return dest


def download_zip(out_dir):
    """The EarthMiss zip, md5-checked; skipped if a verified copy is already there."""
    dest = Path(out_dir) / "EarthMiss.zip"
    marker = Path(str(dest) + ".md5ok")
    if dest.exists() and marker.exists() and marker.read_text().strip() == ZIP_MD5:
        return dest
    if not dest.exists():
        download(ZIP_URL, dest, ZIP_BYTES)
    got = md5sum(dest)
    if got != ZIP_MD5:
        dest.unlink()
        raise RuntimeError(f"md5 mismatch: got {got}, expected {ZIP_MD5}; re-run to download again")
    marker.write_text(ZIP_MD5)
    return dest


def fetch_processed(out_dir, with_rgb=True):
    """The converted arrays from the Hugging Face Hub instead of converting the zip."""
    from huggingface_hub import snapshot_download
    patterns = ["*_sar.npy", "*_mask.npy", "*.json"] + (["*_rgb.npy"] if with_rgb else [])
    snapshot_download(PROCESSED_REPO, repo_type="dataset", local_dir=str(out_dir), allow_patterns=patterns)


# ---------------------------------------------------------------- conversion
class Source:
    """Tiles from either the original zip or a folder holding its extracted contents."""

    def __init__(self, path):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path) if self.path.suffix == ".zip" else None

    def names(self):
        if self.zip:
            return [n for n in self.zip.namelist() if n.endswith(".tif")]
        return [p.relative_to(self.path).as_posix() for p in self.path.rglob("*.tif")]

    def read(self, name):
        if self.zip:
            return tifffile.imread(io.BytesIO(self.zip.read(name)))
        return tifffile.imread(self.path / name)


def member(city, kind, tile):
    return f"EarthMiss/{city}/{kind}/{tile}"


def build_index(names):
    """Tiles that have SAR, optical and a mask, grouped by the official city split."""
    found = defaultdict(set)
    for name in names:
        parts = name.split("/")
        if len(parts) < 4 or parts[0] != "EarthMiss":
            continue
        found[(parts[1], "/".join(parts[2:-1]))].add(parts[-1])
    index = {s: [] for s in SPLITS}
    for city, split in CITY_SPLIT.items():
        tiles = found[(city, "images/SAR")] & found[(city, "images/RGB")] & found[(city, "masks")]
        index[split] += [[city, t] for t in sorted(tiles)]
    return index


class RunningStats:
    """Mean and std over many arrays without holding them in memory."""

    def __init__(self):
        self.n, self.total, self.sq = 0, 0.0, 0.0

    def add(self, values):
        v = values.astype(np.float64)
        self.n += v.size
        self.total += v.sum()
        self.sq += np.square(v).sum()

    def result(self):
        if self.n == 0:
            return {"mean": 0.0, "std": 1.0, "pixels": 0}
        mean = self.total / self.n
        return {"mean": mean, "std": float(np.sqrt(max(self.sq / self.n - mean ** 2, 0.0))), "pixels": self.n}


def optical_stretch(src, index, seed=0):
    """Per-band (low, high) for each city whose optical is not 8-bit; None for 8-bit cities."""
    rng = np.random.default_rng(seed)
    by_city = defaultdict(list)
    for tiles in index.values():
        for city, tile in tiles:
            by_city[city].append(tile)
    stretch = {}
    for city, tiles in by_city.items():
        if src.read(member(city, "images/RGB", tiles[0])).max() <= 255:
            stretch[city] = None
            continue
        pick = rng.choice(len(tiles), min(STRETCH_TILES, len(tiles)), replace=False)
        px = np.concatenate([src.read(member(city, "images/RGB", tiles[i]))[::4, ::4].reshape(-1, 3) for i in pick])
        lo, hi = np.percentile(px, STRETCH_PCT, axis=0)
        stretch[city] = {"low": lo.tolist(), "high": hi.tolist(), "tiles_sampled": len(pick),
                         "percentiles": list(STRETCH_PCT)}
    return stretch


def convert_tile(src, city, tile, stretch=None):
    sar = src.read(member(city, "images/SAR", tile)).astype(np.float32)
    rgb = src.read(member(city, "images/RGB", tile))
    if stretch is not None:
        lo, hi = np.asarray(stretch["low"]), np.asarray(stretch["high"])
        rgb = np.round(np.clip((rgb - lo) / (hi - lo), 0, 1) * 255)
    raw = src.read(member(city, "masks", tile))
    if sar.shape != (SIZE, SIZE) or rgb.shape != (SIZE, SIZE, 3) or raw.shape != (SIZE, SIZE):
        raise ValueError(f"{city}/{tile}: unexpected shapes {sar.shape}, {rgb.shape}, {raw.shape}")
    if raw.min() < 0 or raw.max() > 8:
        raise ValueError(f"{city}/{tile}: mask values outside 0..8")
    if not np.array_equal(rgb, np.round(rgb)) or rgb.min() < 0 or rgb.max() > 255:
        raise ValueError(f"{city}/{tile}: optical is not whole numbers in 0..255, uint8 would lose data")
    nodata = sar < 0
    if not np.all(sar[nodata] == NODATA):
        raise ValueError(f"{city}/{tile}: negative SAR values other than {NODATA}")
    if (sar > 255).any():
        raise ValueError(f"{city}/{tile}: SAR above 255")
    mask = np.where(raw == 0, IGNORE, raw.astype(np.int16) - 1).astype(np.uint8)
    return sar, rgb.astype(np.uint8), mask, ~nodata


def convert(source, out, limit=None):
    src = Source(source)
    index = build_index(src.names())
    if limit:
        index = {s: t[:limit] for s, t in index.items()}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    print({s: len(t) for s, t in index.items()}, "tiles with SAR, optical and mask", flush=True)
    stretch = optical_stretch(src, index)
    tile_stats = {s: [] for s in SPLITS}
    city_stats = defaultdict(RunningStats)
    pooled, pooled_no_rotterdam = RunningStats(), RunningStats()
    for split, tiles in index.items():
        n = len(tiles)
        if n == 0:
            continue
        sar_out = open_memmap(out / f"{split}_sar.npy", "w+", np.float16, (n, SIZE, SIZE))
        rgb_out = open_memmap(out / f"{split}_rgb.npy", "w+", np.uint8, (n, SIZE, SIZE, 3))
        mask_out = open_memmap(out / f"{split}_mask.npy", "w+", np.uint8, (n, SIZE, SIZE))
        for i, (city, tile) in enumerate(tiles):
            sar, rgb, mask, valid = convert_tile(src, city, tile, stretch[city])
            sar_out[i], rgb_out[i], mask_out[i] = sar, rgb, mask
            values = sar[valid]
            one = RunningStats()
            one.add(values)
            r = one.result()
            tile_stats[split].append({"city": city, "tile": tile, "mean": r["mean"], "std": r["std"],
                                      "valid_frac": float(valid.mean()),
                                      "zero_frac": float((values == 0).mean()) if values.size else 1.0})
            city_stats[city].add(values)
            if split == "train":
                pooled.add(values)
                if city != ROTTERDAM:
                    pooled_no_rotterdam.add(values)
            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f"  {split}: {i + 1}/{n}", flush=True)
        for arr in (sar_out, rgb_out, mask_out):
            arr.flush()
        del sar_out, rgb_out, mask_out
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "sar_stats.json").write_text(json.dumps({
        "tiles": tile_stats,
        "cities": {c: s.result() for c, s in city_stats.items()},
        "pooled_train": pooled.result(),
        "pooled_train_no_rotterdam": pooled_no_rotterdam.result(),
        "optical_stretch": stretch,
    }, indent=1))
    return {s: len(t) for s, t in index.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["download", "convert", "fetch-processed"])
    ap.add_argument("--source", help="convert: EarthMiss.zip or a folder containing EarthMiss/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="convert: at most this many tiles per split")
    args = ap.parse_args(argv)
    if args.action == "download":
        print(download_zip(args.out))
    elif args.action == "convert":
        print(convert(args.source, args.out, args.limit))
    else:
        fetch_processed(args.out)


if __name__ == "__main__":
    main()
