"""Post-hoc logit adjustment (Menon et al., 2021) on a trained SAR-only checkpoint (paper Sec. 2.4).

    python -m sar_optical_prototype.logit_adjust --ckpt runs/metars_r1_vit_web/seed0/final.pt --out la_s0.json

The features and logits stay fixed; only the decision rule changes, argmax(logits - tau * log prior), with the prior
the training pixel share of each class (from the labels the run trained on, so a hidden class keeps its reduced
share). tau is chosen on validation mIoU from 0, 0.1, ..., 2 and scored once on test. If the adjustment recovers a
weak class, its features are already separable and the error lies in the decision rule; otherwise it lies in the
features. Logits come from the official sliding window over whole validation and test tiles and are kept on the
device (fp16), so every tau gives an exact full-split mIoU. Rule "none" must reproduce evaluate's test mIoU.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from sar_optical_prototype.checkpoint import load_model
from sar_optical_prototype.data.classes import CLASSES
from sar_optical_prototype.data.tiles import FullTiles, input_channels, run_tiles
from sar_optical_prototype.inference import slide_logits
from sar_optical_prototype.metrics import IGNORE, scores
from sar_optical_prototype.models.segmenter import SAROnly
from sar_optical_prototype.utils import pick_device, resolve

N = len(CLASSES)
TAUS = torch.arange(0.0, 2.01, 0.1)


@torch.no_grad()
def split_logits(model, tiles, device, batch_size=4, workers=4):
    """(T, C, H, W) fp16 logits and (T, H, W) uint8 masks of a whole split, on `device`."""
    sar_only, logits, masks = SAROnly(model), [], []
    for batch in DataLoader(FullTiles(tiles), batch_size=batch_size, num_workers=workers):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits.append(slide_logits(sar_only, batch["sar"].to(device)).half())
        masks.append(batch["mask"].to(device).to(torch.uint8))
    return torch.cat(logits), torch.cat(masks)


@torch.no_grad()
def confusion_with(logits, masks, bias, chunk=16):
    conf = torch.zeros(N * N, dtype=torch.long, device=logits.device)
    b = bias.to(logits.device, torch.float32)[None, :, None, None]
    for i in range(0, len(logits), chunk):
        pred = (logits[i:i + chunk].float() + b).argmax(1)
        m = masks[i:i + chunk].long()
        valid = m != IGNORE
        conf += torch.bincount(m[valid] * N + pred[valid], minlength=N * N)
    return conf.view(N, N).cpu()


def train_prior(tiles):
    counts = np.zeros(N, dtype=np.int64)
    for row in tiles.rows:
        m = np.asarray(tiles.mask[int(row)]).ravel()
        counts += np.bincount(m[m != IGNORE], minlength=N)[:N]
    return torch.as_tensor(counts / counts.sum(), dtype=torch.float32)


def run(ckpt, out, data_root=None, device="auto", limit=None):
    device = pick_device(device)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    root = resolve(data_root or cfg["data_root"])
    tiles = {s: run_tiles(root, cfg, s, limit=limit) for s in ("train", "heldout", "test")}
    model = load_model(ck, input_channels(cfg), device).eval()
    prior = train_prior(tiles["train"])
    val, test = split_logits(model, tiles["heldout"], device), split_logits(model, tiles["test"], device)
    del model

    taus = [(float(t), scores(confusion_with(*val, -t * prior.clamp_min(1e-8).log()), CLASSES)["miou"]) for t in TAUS]
    tau = max(taus, key=lambda x: x[1])[0]
    rules = {"none": torch.zeros(N), "logit_adjust": -tau * prior.clamp_min(1e-8).log()}
    report = {"ckpt": str(ckpt), "run": cfg["name"], "step": ck.get("step"), "classes": CLASSES,
              "train_prior": prior.tolist(), "tau": tau, "tau_val_curve": taus}
    for name, b in rules.items():
        conf = {s: confusion_with(*d, b) for s, d in (("val", val), ("test", test))}
        report[name] = {"bias": [round(float(x), 2) for x in b],
                        **{s: {**scores(c, CLASSES), "confusion": c.tolist()} for s, c in conf.items()}}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    r = run(args.ckpt, args.out, args.data_root, args.device, args.limit)
    for name in ("none", "logit_adjust"):
        t = r[name]["test"]
        print(f"{name:13} tau {r['tau'] if name != 'none' else 0:.1f} test mIoU {t['miou']:.2f}  "
              + " ".join(f"{c[:5]} {t['iou'][c] if t['iou'][c] is not None else float('nan'):.1f}" for c in CLASSES))


if __name__ == "__main__":
    main()
