"""Class-prototype alignment (paper Sec. 2.3): token labels, the prototype loss (eq. 1) and the anchors it reads.

Each 16 x 16-pixel token of the last tapped ViT block (block 23) takes the class covering at least half of its pixels;
tokens that are mostly blank SAR (no signal) are skipped. The loss pulls each SAR token towards the prototype of its
class and away from the others: cross-entropy over cos(token, prototype_k) / tau (`proto_loss: infonce`, the paper's
loss). `proto_loss: cos` is the attraction-only variant, mean 1 - cos(token, own prototype) (Hirsch et al., 2026),
which collapses all classes onto one direction because the optical prototypes lie within 5-13 degrees of their mean.

Anchors (`proto_source`): `optical` prototypes from frozen DINOv3 on optical images (the method), `sar` prototypes from
frozen SAR features of the same images (control: does the gain need optical information?), or `random` orthonormal
directions (control: is class separation alone enough?).
"""

import torch
from torch.nn import functional as F

from sar_optical_prototype.data.classes import CLASSES
from sar_optical_prototype.utils import resolve

IGNORE = 255


def patch_labels(mask, n_classes, patch=16, purity=0.5, blank=None, max_blank=0.5):
    """(B, H, W) pixel labels -> (B, H/patch, W/patch) token labels; -1 = skip.

    A token takes its majority class if that class covers at least `purity` of its pixels (unlabelled pixels count
    against it); tokens whose fraction of blank SAR pixels exceeds `max_blank` are skipped too.
    """
    n = n_classes
    m = torch.where(mask == IGNORE, torch.full_like(mask, n), mask)
    frac = F.avg_pool2d(F.one_hot(m, n + 1).permute(0, 3, 1, 2).float(), patch)       # (B, n + 1, h, w)
    share, labels = frac[:, :n].max(1)
    labels = torch.where(share >= purity, labels, torch.full_like(labels, -1))
    if blank is not None:
        empty = F.avg_pool2d(blank.float().unsqueeze(1), patch)[:, 0]
        labels = torch.where(empty > max_blank, torch.full_like(labels, -1), labels)
    return labels


def proto_loss(tokens, labels, prototypes, kind="infonce", tau=0.03):
    """tokens (B, D, h, w); labels (B, h, w) with -1 = skip; prototypes (C, D), unit norm.

    infonce: cross-entropy of the token's class over cos(token, every prototype) / tau (eq. 1). tau must be small:
    the optical prototypes are 9-17 degrees apart, so their cosines to a token differ by only ~0.02-0.05.
    cos: mean 1 - cos(token, prototype of its class) (attraction only)."""
    valid = labels >= 0
    if not valid.any():
        return tokens.sum() * 0
    z = F.normalize(tokens.float().permute(0, 2, 3, 1)[valid], dim=-1)               # (N, D)
    protos = prototypes.to(z.device, torch.float32)
    y = labels[valid]
    if kind == "cos":
        return (1 - (z * protos[y]).sum(-1)).mean()
    if kind == "infonce":
        return F.cross_entropy(z @ protos.T / tau, y)
    raise ValueError(f"unknown proto_loss {kind!r}; use infonce or cos")


def load_anchors(cfg, data_root, device, model):
    """(C, D) anchors for the run's last ViT tap: row `proto_source` of the prototypes.compute file `proto_path`
    (relative to the data root), or `random` orthonormal anchors drawn once with `proto_random_seed`."""
    if cfg.get("shared_encoder") != "dinov3_lora" or cfg.get("specific") or cfg.get("optical"):
        raise ValueError("the prototype loss is wired for the SAR-only ViT runs: shared_encoder dinov3_lora, "
                         "specific false, optical false")
    tap = model.meta_enc.taps[-1]
    source = cfg["proto_source"]
    if source == "random":
        dim = model.meta_enc.vit.config.hidden_size
        gen = torch.Generator().manual_seed(int(cfg.get("proto_random_seed", 0)))
        q, _ = torch.linalg.qr(torch.randn(dim, len(CLASSES), generator=gen))
        return q.T.contiguous().to(device)                                    # (C, D), unit norm, 90 degrees apart
    if source not in ("optical", "sar"):
        raise ValueError(f"unknown proto_source {source!r}; use optical, sar or random")
    path = resolve(cfg["proto_path"], data_root)
    p = torch.load(path, map_location="cpu", weights_only=False)
    if p["model"] != cfg["vit_model"] or p["tap"] != tap or list(p["classes"]) != list(CLASSES):
        raise ValueError(f"{path} holds prototypes of {p['model']} block {p['tap']} over {p['classes']}; the run "
                         f"uses {cfg['vit_model']} block {tap} over {CLASSES}")
    if p.get(source) is None:
        raise ValueError(f"{path} holds no {source} prototypes")
    return p[source].to(device)
