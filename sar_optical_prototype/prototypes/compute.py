"""Class prototypes from a frozen DINOv3, and their geometry (paper Sec. 2.3-2.4; no training).

    python -m sar_optical_prototype.prototypes.compute --data data/earthmiss --out data/earthmiss/prototypes_web_l23.pt
    EO_DATASET=whu python -m sar_optical_prototype.prototypes.compute --data data/whu --norm pooled \
        --out data/whu/prototypes_web_l23.pt
    python -m sar_optical_prototype.prototypes.compute --data data/earthmiss --ckpt runs/.../final.pt --out trained.json

Frozen mode: block-23 patch tokens of the web DINOv3 ViT-L/16 are L2-normalised and averaged over every training
token of each class (a token's class covers >= `purity` of its 16 x 16 pixels), then normalised: optical prototypes
from the optical tiles (ImageNet normalisation), SAR prototypes from the SAR tiles through the 1 -> 3 adapter as it is
at training step 0 (each channel = the SAR input), skipping tokens that are mostly blank SAR. The .pt file holds both
(the `optical` and `sar` rows a run's `proto_source` reads). The JSON report next to it holds the angle between every
pair of prototypes per modality and, on the validation tokens, the confusion of each token's class against its nearest
prototype (optical -> optical, SAR -> SAR, SAR -> optical); prototypes.criteria reads it.

Trained mode (--ckpt): the SAR prototypes of a fine-tuned SAR-only ViT (its trained adapter and LoRA, last tap) and
their angles, e.g. the minimum angle between SAR class prototypes with and without prototype alignment.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from sar_optical_prototype.data.classes import CLASSES
from sar_optical_prototype.data.tiles import FullTiles, run_tiles
from sar_optical_prototype.models.dinov3_lora import DINOv3Encoder
from sar_optical_prototype.prototypes.loss import patch_labels
from sar_optical_prototype.utils import load_config, pick_device

WEB = "facebook/dinov3-vitl16-pretrain-lvd1689m"
TAP = 23


def sar_adapter(channels):
    """The SAR entry of the ViT at initialisation (models.segmenter): a 1x1 conv of ones."""
    conv = nn.Conv2d(channels, 3, 1)
    nn.init.ones_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


@torch.no_grad()
def token_batches(encoder, loader, modality, device, amp_dtype, purity, max_blank, adapter=None):
    """Yield (unit-norm tokens (N, D), labels (N,)) per batch for one modality."""
    for batch in loader:
        x = batch[modality].to(device)
        if adapter is not None:
            x = adapter(x)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            tokens = encoder.tap_maps(x)[-1]
        blank = batch["blank"].to(device) if modality == "sar" else None
        labels = patch_labels(batch["mask"].to(device), len(CLASSES), encoder.patch, purity, blank, max_blank)
        valid = labels >= 0
        yield F.normalize(tokens.float().permute(0, 2, 3, 1)[valid], dim=-1), labels[valid]


def prototypes(batches, n_classes):
    """Masked average pooling: (C, D) unit-norm class means of the unit-norm tokens, and the token counts."""
    sums, counts = None, torch.zeros(n_classes, dtype=torch.long)
    for z, y in batches:
        if sums is None:
            sums = torch.zeros(n_classes, z.shape[1], dtype=torch.float64, device=z.device)
        sums.index_add_(0, y, z.double())
        counts += torch.bincount(y, minlength=n_classes).cpu()
    return F.normalize(sums, dim=1).float().cpu(), counts


def nearest_confusion(batches, protos, n_classes):
    """(C, C) confusion of each token's true class (rows) vs its nearest prototype by cosine (columns)."""
    conf = torch.zeros(n_classes, n_classes, dtype=torch.long)
    for z, y in batches:
        pred = (z @ protos.to(z.device).T).argmax(1)
        conf += torch.bincount(y * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes).cpu()
    return conf


def angles(protos):
    """(C, C) pairwise angles in degrees."""
    return torch.rad2deg(torch.arccos((protos @ protos.T).clamp(-1, 1)))


def recall(conf):
    rows = conf.sum(1)
    return [round(100 * float(conf[c, c]) / int(rows[c]), 2) if rows[c] else None for c in range(len(conf))]


def run(data, out, model=WEB, tap=TAP, purity=0.5, max_blank=0.5, limit=None, device="auto", batch_size=2, workers=2,
        norm="official", hide=None):
    """Frozen optical and SAR prototypes (.pt) and their report (.json next to it). `hide`: hide_class +
    hide_keep_cities of a run config, so the prototypes come only from the labels that run trains on."""
    device = pick_device(device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    cfg = {"norm": norm, "z_clip": 10.0, "rgb_norm": "imagenet", "rotterdam_rgb": "stretched", **(hide or {})}
    encoder = DINOv3Encoder(lora_rank=0, model=model, taps=(tap,) * 4 if model != "tiny" else None).to(device).eval()
    tiles = {s: run_tiles(Path(data), cfg, s, limit=limit) for s in ("train", "heldout")}
    adapter = sar_adapter(tiles["train"].channels).to(device)
    loaders = {s: DataLoader(FullTiles(t, optical=True), batch_size=batch_size, num_workers=workers)
               for s, t in tiles.items()}
    n = len(CLASSES)

    def batches(split, modality):
        return token_batches(encoder, loaders[split], modality, device, amp_dtype, purity, max_blank,
                             adapter if modality == "sar" else None)

    protos, counts = {}, {}
    for m in ("rgb", "sar"):
        protos[m], counts[m] = prototypes(batches("train", m), n)
    conf = {"optical_to_optical": nearest_confusion(batches("heldout", "rgb"), protos["rgb"], n),
            "sar_to_sar": nearest_confusion(batches("heldout", "sar"), protos["sar"], n),
            "sar_to_optical": nearest_confusion(batches("heldout", "sar"), protos["rgb"], n)}
    report = {"model": model, "tap": encoder.taps[-1], "purity": purity, "max_blank": max_blank, "classes": CLASSES,
              "train_tiles": len(tiles["train"]), "val_tiles": len(tiles["heldout"]),
              "train_tokens": {"optical": counts["rgb"].tolist(), "sar": counts["sar"].tolist()},
              "val_tokens": conf["optical_to_optical"].sum(1).tolist(),
              "angles": {"optical": angles(protos["rgb"]).round(decimals=2).tolist(),
                         "sar": angles(protos["sar"]).round(decimals=2).tolist()},
              "recall": {k: recall(v) for k, v in conf.items()},
              "confusion": {k: v.tolist() for k, v in conf.items()}}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"optical": protos["rgb"], "sar": protos["sar"], "counts_optical": counts["rgb"],
                "counts_sar": counts["sar"], "model": model, "tap": encoder.taps[-1], "classes": CLASSES,
                "purity": purity, "max_blank": max_blank}, out)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    return report


def run_trained(data, ckpt, out, purity=0.5, max_blank=0.5, limit=None, device="auto", batch_size=2, workers=2):
    """SAR prototypes of a fine-tuned SAR-only ViT checkpoint from the training tiles, and their angles (JSON)."""
    from sar_optical_prototype.checkpoint import load_model
    device = pick_device(device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    tiles = run_tiles(Path(data), cfg, "train", limit=limit)
    model = load_model(ck, tiles.channels, device).eval()
    encoder, adapter = model.meta_enc, model._conv1("sar")
    if not isinstance(encoder, DINOv3Encoder):
        raise ValueError(f"{ckpt}: not a ViT model")
    loader = DataLoader(FullTiles(tiles), batch_size=batch_size, num_workers=workers)
    protos, counts = prototypes(token_batches(encoder, loader, "sar", device, amp_dtype, purity, max_blank, adapter),
                                len(CLASSES))
    a = angles(protos)
    off = a[~torch.eye(len(CLASSES), dtype=torch.bool)]
    report = {"ckpt": str(ckpt), "run": cfg["name"], "step": ck.get("step"), "tap": encoder.taps[-1],
              "purity": purity, "max_blank": max_blank, "classes": CLASSES, "train_tokens": counts.tolist(),
              "angles": {"sar": a.round(decimals=2).tolist()}, "min_angle_sar": round(float(off.min()), 2)}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=WEB, help="HF id of the frozen DINOv3 (tiny = random stand-in for tests)")
    ap.add_argument("--norm", default="official", help="SAR normalisation of the runs that use the file (WHU: pooled)")
    ap.add_argument("--hide-config", default=None, help="a run config whose hide_class / hide_keep_cities apply")
    ap.add_argument("--ckpt", default=None, help="trained mode: a fine-tuned SAR-only ViT checkpoint (out = JSON)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args(argv)
    if args.ckpt:
        r = run_trained(args.data, args.ckpt, args.out, limit=args.limit, device=args.device, batch_size=args.batch_size)
        print(f"{r['run']}: minimum angle between SAR class prototypes {r['min_angle_sar']} degrees")
        return
    hide = None
    if args.hide_config:
        c = load_config([args.hide_config])
        hide = {k: c[k] for k in ("hide_class", "hide_keep_cities")}
    r = run(args.data, args.out, args.model, purity=0.5, max_blank=0.5, limit=args.limit, device=args.device,
            batch_size=args.batch_size, norm=args.norm, hide=hide)
    print(f"prototypes of {r['model']} block {r['tap']} from {r['train_tiles']} tiles -> {args.out}")


if __name__ == "__main__":
    main()
