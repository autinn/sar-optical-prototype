"""Whole-tile prediction with the official EarthMiss sliding-window protocol.

The official eval.py (github.com/Yi-Heng/EarthMiss) scores 1024-px tiles by averaging the logits of
overlapping 512-px windows at stride 341 (a 3 x 3 grid). Every number in the paper uses this protocol.
"""

import torch

WINDOW = 512
STRIDE = 341


def window_starts(size, window=WINDOW, stride=STRIDE):
    if size <= window:
        return [0]
    n = (size - window + stride - 1) // stride + 1
    return [min(i * stride, size - window) for i in range(n)]


@torch.no_grad()
def slide_logits(model, x, window=WINDOW, stride=STRIDE):
    """x (B, C, H, W) -> mean logits over overlapping windows, (B, classes, H, W).
    `model(window)` returns a tuple whose first entry is the logits (see models.segmenter.SAROnly)."""
    b, _, h, w = x.shape
    out, count = None, x.new_zeros((b, 1, h, w))
    for y in window_starts(h, window, stride):
        for x0 in window_starts(w, window, stride):
            logits = model(x[:, :, y:y + window, x0:x0 + window])[0].float()
            if out is None:
                out = x.new_zeros((b, logits.shape[1], h, w), dtype=torch.float32)
            out[:, :, y:y + window, x0:x0 + window] += logits
            count[:, :, y:y + window, x0:x0 + window] += 1
    return out / count
