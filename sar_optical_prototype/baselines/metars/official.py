"""The authors' released MetaRS checkpoint (`Best2.pth`, linked from github.com/Yi-Heng/EarthMiss) loaded into our
model and scored SAR-only with our evaluation path. Without any training, this checks that our model code, SAR
normalisation and sliding-window inference reproduce the published number (31.6 here vs 31.77 published), so the gap
of our retrained MetaRS comes from training. The same `remap` scores checkpoints of the official train.py
(scripts/official_checkpoint.py).

    python -m sar_optical_prototype.baselines.metars.official --ckpt Best2.pth --data-root data/earthmiss --split test

Scoring someone else's checkpoint on test is not a test evaluation of our models, so --final is not required.
"""

import argparse
import json
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sar_optical_prototype.data.classes import CLASSES
from sar_optical_prototype.data.tiles import FullTiles, run_tiles
from sar_optical_prototype.inference import slide_logits
from sar_optical_prototype.metrics import confusion, scores
from sar_optical_prototype.models.segmenter import SAROnly, build_model
from sar_optical_prototype.utils import ROOT, load_config, pick_device, resolve


def _fusion(rest, dst):
    """fuse_module_list.i.{scse_1,scse_2,convblk.{conv,bn},scse}.X -> {pre_a,pre_b,conv.i.{0,1},post}.i.X"""
    m = re.match(r"fuse_module_list\.(\d+)\.(scse_1|scse_2|scse|convblk\.conv|convblk\.bn)\.(.*)", rest)
    i, part, x = m.groups()
    x = x.replace("cSE.", "cse.").replace("sSE.", "sse.")
    if part.startswith("convblk"):
        return f"{dst}.conv.{i}.{0 if part.endswith('conv') else 1}.{x}"
    return f"{dst}.{ {'scse_1': 'pre_a', 'scse_2': 'pre_b', 'scse': 'post'}[part] }.{i}.{x}"


def _decoder(rest, dst):
    """Sequential(FPN, AssymetricDecoder, Conv1x1) -> SemanticFPN(fpn, decoder, classifier)."""
    m = re.match(r"0\.fpn_(inner|layer)(\d)\.0\.(.*)", rest)
    if m:
        return f"{dst}.fpn.{m[1]}.{int(m[2]) - 1}.{m[3]}"
    m = re.match(r"1\.blocks\.(\d+)\.(\d+)\.([01])\.(.*)", rest)     # block i, conv-bn-relu j, conv/bn
    if m:
        return f"{dst}.decoder.blocks.{m[1]}.{4 * int(m[2]) + int(m[3])}.{m[4]}"
    m = re.match(r"2\.(weight|bias)", rest)
    return f"{dst}.classifier.{m[1]}"


def remap(official):
    """Official state-dict keys -> ours."""
    out = {}
    for k, v in official.items():
        k = k.removeprefix("module.")
        if k == "global_step":                     # step counter buffer of checkpoints from the official train.py
            continue
        head, _, rest = k.partition(".")
        if head in ("en_sar", "en_rgb"):
            new = f"enc.{head[3:]}.{rest.removeprefix('resnet.')}"
        elif head == "en_content":
            new = f"meta_enc.{rest.removeprefix('resnet.')}"
        elif head == "rgb_conv1":
            new = f"meta_conv1.rgb.{rest}"
        elif head == "Project":
            new = _fusion(rest, "fusion")
        elif head == "Fuse":
            new = _fusion(rest, "reg_fusion")
        elif head in ("decoder_sar", "decoder_rgb"):
            new = _decoder(rest, f"decoders.{head[8:]}")
        elif head == "decoder":
            new = _decoder(rest, "reg_decoder_head")
        else:
            raise KeyError(k)
        out[new] = v
    return out


def load_official(ckpt, config=ROOT / "configs/baselines/em_metars.yaml"):
    """Our MetaRS model holding an official checkpoint's weights (strict: every key must map)."""
    cfg = load_config([config])
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model({**cfg, "pretrained": False}, 1)
    missing, unexpected = model.load_state_dict(remap(ck["model"]), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"key mismatch\nmissing {missing[:20]}\nunexpected {unexpected[:20]}")
    return model, cfg, ck.get("global_step")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="write the metrics JSON here")
    args = ap.parse_args(argv)

    model, cfg, global_step = load_official(args.ckpt)
    device = pick_device(args.device)
    model.to(device).eval()
    tiles = run_tiles(resolve(args.data_root), cfg, "heldout" if args.split == "val" else "test", limit=args.limit)
    sar_only = SAROnly(model)
    conf = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    with torch.inference_mode():
        for batch in DataLoader(FullTiles(tiles), batch_size=1, num_workers=2):
            conf += confusion(slide_logits(sar_only, batch["sar"].to(device)).argmax(1), batch["mask"].to(device),
                              len(CLASSES))
    result = {"source": str(args.ckpt), "global_step": global_step, "split": args.split, "tiles": len(tiles),
              **scores(conf.cpu(), CLASSES), "confusion": conf.cpu().tolist()}
    print(f"{args.split} mIoU {result['miou']:.2f}")
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    main()
