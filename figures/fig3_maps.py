"""Fig. 3: two EarthMiss test tiles (512-px crops with the most farmland): SAR, ground truth and three models' maps,
with each model's Agricultural IoU over the whole tile in the corner. The tiles are the two largest prototype gains
among the test tiles that are at least 15% farmland (sar_optical_prototype.analysis; seed 0 of both models).

    python figures/fig3_maps.py --data data/earthmiss --analysis results/farmland/analysis.json \
        --resnet runs/metars_r1_baseline/seed1 --plain runs/metars_r1_vit_web/seed0 \
        --proto runs/metars_r1_vit_web_proto_nce/seed0 --out figures/fig3_maps.pdf

Each run directory must hold test_preds.npy (python -m sar_optical_prototype.evaluate --split test --final --save-preds).
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sar_optical_prototype.analysis import AGRI, CLASSES, tile_iou  # noqa: E402

PAL = [[128, 128, 128], [220, 20, 60], [255, 215, 0], [30, 144, 255], [160, 82, 45], [34, 139, 34],
       [154, 205, 50], [255, 105, 180]]


def colour(a):
    a = np.asarray(a).astype(np.int64)
    img = np.array(PAL, np.uint8)[np.clip(a, 0, 7)]
    img[a == 255] = 255
    return img


def crop_box(m):
    """The 512 x 512 window (stride 128) with the most farmland."""
    best, box = -1, (0, 0)
    for r in range(0, m.shape[0] - 511, 128):
        for c in range(0, m.shape[1] - 511, 128):
            v = (m[r:r + 512, c:c + 512] == AGRI).sum()
            if v > best:
                best, box = v, (r, c)
    return box


def draw(sar, mask, preds, tiles, out):
    """sar, mask: the test arrays; preds: {label: (T, H, W) predictions}; tiles: test tile indices (rows)."""
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 6.5})
    cols = ["SAR", "Ground truth", *preds]
    fig, axes = plt.subplots(len(tiles), len(cols), figsize=(3.45, 0.78 * len(tiles) + 0.45))
    for i, t in enumerate(tiles):
        m = np.asarray(mask[t])
        y, x = crop_box(m)
        s = np.log1p(np.asarray(sar[t], np.float32)[y:y + 512, x:x + 512])
        lo, hi = np.percentile(s, 2), np.percentile(s, 99)
        panels = [np.clip((s - lo) / (hi - lo + 1e-6), 0, 1), colour(m[y:y + 512, x:x + 512])]
        panels += [colour(np.asarray(p[t])[y:y + 512, x:x + 512]) for p in preds.values()]
        for j, (ax, img) in enumerate(zip(axes[i], panels)):
            ax.imshow(img, cmap="gray" if j == 0 else None, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.3)
            if i == 0:
                ax.set_title(cols[j], fontsize=6, pad=2)
            if j >= 2:
                iou = tile_iou(np.asarray(list(preds.values())[j - 2][t]), m)
                ax.text(0.03, 0.04, f"{100 * iou:.0f}", transform=ax.transAxes, fontsize=5.5, color="black",
                        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    fig.legend(handles=[Patch(fc=np.array(c) / 255, ec="none", label=n) for c, n in zip(PAL, CLASSES)],
               loc="lower center", ncol=4, frameon=False, fontsize=5.5, handlelength=0.9, columnspacing=0.8,
               bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.2, wspace=0.04, hspace=0.06)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--analysis", required=True, help="the JSON of python -m sar_optical_prototype.analysis")
    ap.add_argument("--resnet", required=True)
    ap.add_argument("--plain", required=True)
    ap.add_argument("--proto", required=True)
    ap.add_argument("--out", default="figures/fig3_maps.pdf")
    args = ap.parse_args(argv)
    load = lambda d: np.load(Path(d) / "test_preds.npy", mmap_mode="r")
    tiles = [g["tile"] for g in json.loads(Path(args.analysis).read_text())["largest_gains"]]
    draw(np.load(Path(args.data) / "test_sar.npy", mmap_mode="r"), np.load(Path(args.data) / "test_mask.npy", mmap_mode="r"),
         {"ResNet-50": load(args.resnet), "DINOv3 + LoRA": load(args.plain), "+ prototypes": load(args.proto)},
         tiles, args.out)
    print("wrote", args.out, "tiles", tiles)


if __name__ == "__main__":
    main()
