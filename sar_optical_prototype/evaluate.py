"""Score a run on validation or, once all selection is done, on test; SAR only, as at deployment.

    python -m sar_optical_prototype.evaluate --run runs/metars_r1_vit_web/seed0 --ckpt final.pt --split val
    python -m sar_optical_prototype.evaluate --run runs/metars_r1_vit_web/seed0 --ckpt final.pt --split test --final

Uses the official sliding-window protocol and the run's own data settings, and writes <split>_metrics.json (and,
with --save-preds, <split>_preds.npy) into the run directory. --final is the deliberate, logged step that a test
evaluation requires. The paper reports final.pt on test.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numpy.lib.format import open_memmap
from torch.utils.data import DataLoader

from sar_optical_prototype.checkpoint import load_model
from sar_optical_prototype.data.classes import CLASSES, DATASET
from sar_optical_prototype.data.tiles import FullTiles, input_channels, model_input, run_tiles
from sar_optical_prototype.inference import slide_logits
from sar_optical_prototype.metrics import confusion, scores
from sar_optical_prototype.models.segmenter import SAROnly
from sar_optical_prototype.utils import pick_device, resolve


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory holding the checkpoint")
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-root", default=None, help="override the data_root stored in the checkpoint")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("test is evaluated once, after all selection on validation; pass --final to confirm")

    run = Path(args.run)
    device = pick_device(args.device)
    ck = torch.load(run / args.ckpt, map_location=device, weights_only=False)
    cfg = ck["config"]
    if cfg.get("dataset", "earthmiss") != DATASET:
        raise SystemExit(f"run dataset {cfg.get('dataset', 'earthmiss')!r} but EO_DATASET={DATASET!r}")
    root = resolve(args.data_root or cfg["data_root"])
    mode = cfg.get("input", "sar")
    tiles = run_tiles(root, cfg, "heldout" if args.split == "val" else "test", limit=args.limit)
    model = load_model(ck, input_channels(cfg), device)
    sar_only = SAROnly(model)
    loader = DataLoader(FullTiles(tiles, optical=mode == "rgb"), batch_size=cfg["eval_batch_size"],
                        num_workers=min(cfg["workers"], 4))
    preds = None
    if args.save_preds:
        preds = open_memmap(run / f"{args.split}_preds.npy", "w+", np.uint8, (len(tiles), tiles.size, tiles.size))

    conf = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    done = 0
    for batch in loader:
        pred = slide_logits(sar_only, model_input(batch, mode).to(device)).argmax(1)
        conf += confusion(pred, batch["mask"].to(device), len(CLASSES))
        if preds is not None:
            preds[done:done + len(pred)] = pred.cpu().numpy().astype(np.uint8)
        done += len(pred)

    result = {"split": args.split, "ckpt": args.ckpt, "step": ck["step"], "tiles": done,
              **scores(conf, CLASSES), "confusion": conf.tolist()}
    (run / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=1))
    if args.split == "test":
        with (run / "test_evaluations.log").open("a") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {args.ckpt} step {ck['step']} mIoU {result['miou']:.2f}\n")
    print(f"{args.split} mIoU {result['miou']:.2f}  mF1 {result['mf1']:.2f}")
    for c, v in result["iou"].items():
        print(f"  {c:<13} {'-' if v is None else f'{v:.2f}'}")
    return result


if __name__ == "__main__":
    main()
