"""Farmland analyses of Sec. 3.2, from saved test predictions (evaluate --save-preds) of EarthMiss runs:

- where Agricultural pixels go: the Agricultural row of the pooled test confusion matrix (share predicted as each
  class), averaged over seeds; the paper's "74% of Agricultural pixels are assigned to Barren" is the plain model's;
- per-tile gains: Agricultural IoU of each test tile that is at least 15% farmland, with and without prototypes;
  the paper counts the tiles where prototypes raise it (19 of 36) and Fig. 3 shows the two largest gains.

    python -m sar_optical_prototype.analysis --data data/earthmiss --plain runs/metars_r1_vit_web/seed{0,1,2} \
        --proto runs/metars_r1_vit_web_proto_nce/seed{0,1,2} --out results/farmland.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from sar_optical_prototype.data.earthmiss import IGNORE

CLASSES = ["Background", "Building", "Road", "Water", "Barren", "Forest", "Agricultural", "Playground"]
AGRI = CLASSES.index("Agricultural")
MIN_SHARE = 0.15


def class_row(preds, masks, cls=AGRI):
    """Share (%) of the labelled pixels of `cls` predicted as each class, pooled over all tiles."""
    counts = np.zeros(len(CLASSES), np.int64)
    for t in range(len(masks)):
        m = np.asarray(masks[t])
        sel = m == cls
        counts += np.bincount(np.asarray(preds[t])[sel].ravel(), minlength=len(CLASSES))[:len(CLASSES)]
    return dict(zip(CLASSES, (100 * counts / max(counts.sum(), 1)).round(2).tolist()))


def tile_iou(pred, mask, cls=AGRI):
    valid = mask != IGNORE
    p, g = pred == cls, mask == cls
    union = ((p | g) & valid).sum()
    return float((p & g & valid).sum() / union) if union else 0.0


def tile_gains(plain, proto, masks, min_share=MIN_SHARE):
    """[{tile, agri_share, plain, proto, gain}] over test tiles with >= min_share farmland (share of all pixels)."""
    rows = []
    for t in range(len(masks)):
        m = np.asarray(masks[t])
        share = float((m == AGRI).mean())
        if share < min_share:
            continue
        a, b = tile_iou(np.asarray(plain[t]), m), tile_iou(np.asarray(proto[t]), m)
        rows.append({"tile": t, "agri_share": share, "plain": a, "proto": b, "gain": b - a})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the EarthMiss arrays (test_mask.npy)")
    ap.add_argument("--plain", nargs="+", required=True, help="run directories holding test_preds.npy, seed order")
    ap.add_argument("--proto", nargs="+", required=True, help="the same for the prototype runs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    masks = np.load(Path(args.data) / "test_mask.npy", mmap_mode="r")
    load = lambda d: np.load(Path(d) / "test_preds.npy", mmap_mode="r")
    rows = {"plain": [class_row(load(d), masks) for d in args.plain],
            "proto": [class_row(load(d), masks) for d in args.proto]}
    mean = {k: {c: round(float(np.mean([r[c] for r in v])), 2) for c in CLASSES} for k, v in rows.items()}
    gains = tile_gains(load(args.plain[0]), load(args.proto[0]), masks)
    out = {"agricultural_row_pct": {"per_seed": rows, "mean": mean},
           "tiles_ge_15pct_farmland": len(gains), "tiles_gain_positive": sum(g["gain"] > 0 for g in gains),
           "largest_gains": sorted(gains, key=lambda g: -g["gain"])[:2], "per_tile_seed0": gains}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"Agricultural -> Barren: plain {mean['plain']['Barren']}%, prototypes {mean['proto']['Barren']}%; "
          f"prototypes raise farmland IoU in {out['tiles_gain_positive']} of {len(gains)} tiles")


if __name__ == "__main__":
    main()
