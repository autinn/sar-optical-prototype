"""WHU-OPT-SAR (Li et al., 2022; GF-3 SAR + GF-1 optical, Hubei): download, scene split, conversion, and the
scene choices behind the two label-scarcity settings of the paper.

    python -m sar_optical_prototype.data.whu download --raw data/whu_raw         # HF mirror of the official release
    python -m sar_optical_prototype.data.whu convert  --raw data/whu_raw --out data/whu
    python -m sar_optical_prototype.data.whu scenes   --out data/whu             # 10% subset + Water-rare scenes

The split holds out whole scenes (70 / 10 / 20 of 100, seed 0), so no scene feeds both training and test.
Published WHU-OPT-SAR numbers split random patches of the same scenes and are not comparable. Scenes are padded
with no-data (SAR -1, label 255) to whole 1024-px tiles; SAR keeps its distributed uint8 values (as EarthMiss),
labels 10..70 -> 0..6, 0 -> 255. The output has the EarthMiss layout (the scene stands in for the city).
The mirror's labels are byte-identical to the official Google Drive release.
"""

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

MIRROR = "125oii/whu_opt_sar"
SIZE = 1024
SPLIT_SEED, N_VAL, N_TEST = 0, 10, 20
RGB_BANDS = (2, 1, 0)   # GF-1 stores blue, green, red, NIR
N_CLASSES = 7
WATER = 3


def download(raw, parts=("sar", "lbl", "optical")):
    from huggingface_hub import hf_hub_download
    raw = Path(raw)
    for part in parts:
        z = hf_hub_download(MIRROR, f"{part}.zip", repo_type="dataset", local_dir=str(raw / "zips"))
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw, members=[n for n in zf.namelist() if n.endswith(".tif")])
        Path(z).unlink()


def scene_names(raw):
    """Scene file names; the mirror also holds byte-identical '(1)' duplicates, which are skipped."""
    return sorted(p.name for p in Path(raw).rglob("*.tif") if p.parent.name == "lbl" and "(" not in p.name)


def part_path(raw, part, scene):
    return next(Path(raw).rglob(f"{part}/{scene}"))


def scene_split(names):
    order = np.random.default_rng(SPLIT_SEED).permutation(len(names))
    test, val = order[:N_TEST], order[N_TEST:N_TEST + N_VAL]
    return {"train": sorted(names[i] for i in order[N_TEST + N_VAL:]),
            "val": sorted(names[i] for i in val), "test": sorted(names[i] for i in test)}


def pad(a, fill):
    h, w = a.shape[:2]
    out = np.full((-(-h // SIZE) * SIZE, -(-w // SIZE) * SIZE, *a.shape[2:]), fill, a.dtype)
    out[:h, :w] = a
    return out


def tiles_of(a):
    """(name, tile) row-major over a padded scene."""
    for y in range(0, a.shape[0], SIZE):
        for x in range(0, a.shape[1], SIZE):
            yield f"{y // SIZE}_{x // SIZE}", a[y:y + SIZE, x:x + SIZE]


def convert(raw, out):
    """{split}_sar.npy, {split}_mask.npy, {split}_rgb.npy, index.json and sar_stats.json (pooled = training split)."""
    import tifffile
    from numpy.lib.format import open_memmap
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = scene_names(raw)
    splits = scene_split(names)
    index, tile_stats, scene_stats, counts = {}, {}, {}, {}
    pooled = [0.0, 0.0, 0]                                      # sum, sum of squares, pixels (train only)
    for split, scenes in splits.items():
        per = 4 * 6                                             # 3704 x 5556 -> 4 x 6 tiles of 1024
        n = len(scenes) * per
        sar_out = open_memmap(out / f"{split}_sar.npy", "w+", np.float16, (n, SIZE, SIZE))
        mask_out = open_memmap(out / f"{split}_mask.npy", "w+", np.uint8, (n, SIZE, SIZE))
        rgb_out = open_memmap(out / f"{split}_rgb.npy", "w+", np.uint8, (n, SIZE, SIZE, 3))
        index[split], tile_stats[split] = [], []
        i = 0
        for scene in scenes:
            sar = tifffile.imread(part_path(raw, "sar", scene))
            lbl = tifffile.imread(part_path(raw, "lbl", scene))
            opt = tifffile.imread(part_path(raw, "optical", scene))[..., list(RGB_BANDS)]
            assert sar.shape == lbl.shape == opt.shape[:2] and sar.ndim == 2, scene
            assert set(np.unique(lbl).tolist()) <= {0, 10, 20, 30, 40, 50, 60, 70}, scene
            v = sar.astype(np.float64)
            stem = scene.removesuffix(".tif")
            scene_stats[stem] = {"mean": float(v.mean()), "std": float(v.std()), "pixels": int(v.size)}
            if split == "train":
                pooled[0] += v.sum()
                pooled[1] += (v ** 2).sum()
                pooled[2] += v.size
            s_pad = pad(sar.astype(np.float16), np.float16(-1))
            m_pad = pad(np.where(lbl == 0, 255, lbl // 10 - 1).astype(np.uint8), np.uint8(255))
            o_pad = pad(opt.astype(np.uint8), np.uint8(0))
            for (name, s), (_, m), (_, o) in zip(tiles_of(s_pad), tiles_of(m_pad), tiles_of(o_pad)):
                sar_out[i], mask_out[i], rgb_out[i] = s, m, o
                valid = s >= 0
                vals = s[valid].astype(np.float64)
                index[split].append([stem, f"{stem}_{name}"])
                tile_stats[split].append({"city": stem, "tile": f"{stem}_{name}",
                                          "mean": float(vals.mean()) if vals.size else 0.0,
                                          "std": float(vals.std()) if vals.size else 1.0,
                                          "valid_frac": float(valid.mean()),
                                          "zero_frac": float((vals == 0).mean()) if vals.size else 1.0})
                i += 1
        assert i == n, (split, i)
        for a in (sar_out, mask_out, rgb_out):
            a.flush()
        del sar_out, mask_out, rgb_out
        counts[split] = {"scenes": len(scenes), "tiles": i}
        print(split, counts[split], flush=True)
    mean = pooled[0] / pooled[2]
    std = (pooled[1] / pooled[2] - mean ** 2) ** 0.5
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "sar_stats.json").write_text(json.dumps({
        "tiles": tile_stats, "cities": scene_stats,
        "pooled_train": {"mean": mean, "std": std, "pixels": pooled[2]},
        "optical_stretch": {}, "split": splits, "split_seed": SPLIT_SEED}, indent=1))
    return counts


def scene_counts(out):
    """Labelled pixels per class for each training scene."""
    out = Path(out)
    index = json.loads((out / "index.json").read_text())["train"]
    masks = np.load(out / "train_mask.npy", mmap_mode="r")
    counts = {}
    for row, (scene, _) in enumerate(index):
        m = np.asarray(masks[row])
        counts[scene] = counts.get(scene, 0) + np.bincount(m[m != 255].ravel(), minlength=N_CLASSES)[:N_CLASSES]
    return counts


def scene_subset(counts, fraction=0.1, draws=20000, seed=0):
    """round(fraction x 70) training scenes whose pooled class shares are closest (L1) to the full split's among
    `draws` seeded draws, every class keeping >= 25% of its proportional share: less labelled SAR, same class mix
    (the `train_cities` of configs/prototypes/whu_scenes10_*.yaml)."""
    scenes = sorted(counts)
    C = np.stack([counts[c] for c in scenes])
    full = C.sum(0) / C.sum()
    rng = np.random.default_rng(seed)
    k = max(1, round(fraction * len(scenes)))
    best = None
    for _ in range(draws):
        pick = rng.choice(len(scenes), k, replace=False)
        tot = C[pick].sum(0)
        if (tot < 0.25 * fraction * C.sum(0)).any():
            continue
        d = float(np.abs(tot / tot.sum() - full).sum())
        if best is None or d < best[0]:
            best = (d, sorted(pick.tolist()))
    return [scenes[i] for i in best[1]]


def rare_class_scenes(counts, cls=WATER, target_share=0.007, draws=20000, seed=0):
    """Scenes that keep `cls` labels so that it makes up `target_share` of labelled training pixels (0.7%, the share
    of Agricultural in EarthMiss); its labels are hidden in every other scene. Among seeded draws of 3-15 scenes,
    keep picks within 2% of the target with no scene above 35% of the kept pixels, and prefer more scenes
    (the `hide_keep_cities` of configs/prototypes/whu_waterrare_*.yaml)."""
    scenes = sorted(counts)
    C = np.array([counts[s] for s in scenes])
    W, tot = C[:, cls], C.sum()
    kept_target = target_share * (tot - W.sum()) / (1 - target_share)
    rng, best = np.random.default_rng(seed), None
    cand = np.where(W > 0)[0]
    for k in range(3, 16):
        for _ in range(draws):
            p = rng.choice(cand, k, replace=False)
            kept = W[p].sum()
            if abs(kept - kept_target) / kept_target > 0.02 or W[p].max() > 0.35 * kept:
                continue
            key = (-k, W[p].max() / kept)
            if best is None or key < best[0]:
                best = (key, sorted(p.tolist()))
    return [scenes[i] for i in best[1]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["download", "convert", "scenes"])
    ap.add_argument("--raw", default="data/whu_raw")
    ap.add_argument("--out", default="data/whu")
    args = ap.parse_args(argv)
    if args.action == "download":
        download(args.raw)
    elif args.action == "convert":
        print(convert(args.raw, args.out))
    else:
        counts = scene_counts(args.out)
        print(json.dumps({"scenes10": scene_subset(counts, 0.1), "water_rare_keep": rare_class_scenes(counts)},
                         indent=1))


if __name__ == "__main__":
    main()
