"""The task loss shared by every model: cross-entropy over labelled pixels (the official MetaRS loss)."""

from torch.nn import functional as F

IGNORE = 255


def ce_loss(logits, mask):
    return F.cross_entropy(logits, mask, ignore_index=IGNORE)
