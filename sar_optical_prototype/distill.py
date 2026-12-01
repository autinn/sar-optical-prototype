"""Pixel distillation, the paired comparison of Table 1 ("+ pixel distillation"): the SAR model also matches the
per-pixel class probabilities of the same architecture trained on the co-registered optical images.

    python -m sar_optical_prototype.distill --ckpt runs/metars_r1_vit_web_optical/seed0/final.pt \
        --data data/earthmiss --out data/earthmiss/train_soft_optical.npy

`generate` writes the teacher's sliding-window probabilities on every training tile's optical image, average-pooled
by `factor` and stored as uint8 (x 255) in a (T, C, H/f, W/f) .npy indexed by tile row; the training config points
`kd_path` at it. data.tiles.TrainCrops crops and augments them with the SAR, and `soft_label_loss` adds
KL(teacher || student) on labelled pixels with SAR signal (temperature 1).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from sar_optical_prototype.checkpoint import load_model
from sar_optical_prototype.data.classes import CLASSES
from sar_optical_prototype.data.tiles import FullTiles, input_channels, run_tiles
from sar_optical_prototype.inference import slide_logits
from sar_optical_prototype.models.segmenter import SAROnly
from sar_optical_prototype.utils import pick_device

IGNORE = 255


def soft_label_loss(logits, soft, mask, blank):
    """KL(teacher || student) per pixel, averaged over labelled pixels with SAR signal. soft (B, C, h, w): the
    teacher's probabilities (uint8 x 255 or float) at lower resolution, renormalised and upsampled bilinearly."""
    valid = (mask != IGNORE) & ~blank
    if not valid.any():
        return logits.sum() * 0
    t = soft.float()
    t = t / t.sum(1, keepdim=True).clamp_min(1e-6)
    t = F.interpolate(t, size=logits.shape[-2:], mode="bilinear", align_corners=False)
    log_q = F.log_softmax(logits.float(), 1)
    kl = (t * (t.clamp_min(1e-8).log() - log_q)).sum(1)                              # (B, H, W)
    return kl[valid].mean()


@torch.no_grad()
def generate(data, ckpt, out, factor=4, limit=None, device="auto", batch_size=2, workers=2):
    device = pick_device(device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    if cfg.get("input", "sar") != "rgb":
        raise ValueError(f"{ckpt}: input {cfg.get('input', 'sar')!r}; the teacher must be trained on optical input (rgb)")
    tiles = run_tiles(Path(data), cfg, "train", limit=limit)
    if tiles.size % factor:
        raise ValueError(f"tile size {tiles.size} is not a multiple of factor {factor}")
    model = SAROnly(load_model(ck, input_channels(cfg), device).eval())
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(CLASSES)
    arr = np.lib.format.open_memmap(out, "w+", np.uint8, (len(tiles.sar), n, tiles.size // factor, tiles.size // factor))
    done = 0
    for batch in DataLoader(FullTiles(tiles, optical=True), batch_size=batch_size, num_workers=workers):
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = slide_logits(model, batch["rgb"].to(device))
        p = F.avg_pool2d(logits.float().softmax(1), factor)
        q = (p * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
        for b, row in enumerate(batch["row"].tolist()):
            arr[int(row)] = q[b]
        done += len(q)
    arr.flush()
    meta = {"teacher": str(ckpt), "teacher_run": cfg["name"], "factor": factor, "tiles_written": done,
            "shape": list(arr.shape), "classes": CLASSES}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True, help="an optical-input (input: rgb) checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--factor", type=int, default=4, help="resolution reduction of the stored probabilities")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args(argv)
    print(generate(args.data, args.ckpt, args.out, args.factor, args.limit, args.device, args.batch_size))


if __name__ == "__main__":
    main()
