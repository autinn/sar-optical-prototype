"""Confusion-matrix metrics: per-class IoU and F1, and their means over the classes present."""

import numpy as np
import torch

IGNORE = 255


def confusion(pred, mask, n_classes):
    """(n_classes, n_classes) counts, rows = true class, columns = predicted; unlabelled pixels ignored."""
    valid = mask != IGNORE
    idx = mask[valid] * n_classes + pred[valid]
    return torch.bincount(idx, minlength=n_classes ** 2).view(n_classes, n_classes).cpu()


def scores(conf, class_names):
    """mIoU and mean F1 over the classes that occur in the ground truth.

    EarthMiss's validation cities contain no Playground, so the mean is over 7 classes there and 8 on test.
    """
    conf = np.asarray(conf, dtype=np.float64)
    tp = np.diag(conf)
    gt, pr = conf.sum(1), conf.sum(0)
    iou = tp / np.maximum(gt + pr - tp, 1)
    f1 = 2 * tp / np.maximum(gt + pr, 1)
    present = gt > 0
    return {
        "miou": 100 * float(iou[present].mean()),
        "mf1": 100 * float(f1[present].mean()),
        "pixel_acc": 100 * float(tp.sum() / max(conf.sum(), 1)),
        "classes_present": [c for c, p in zip(class_names, present) if p],
        "iou": {c: 100 * float(v) if p else None for c, v, p in zip(class_names, iou, present)},
        "f1": {c: 100 * float(v) if p else None for c, v, p in zip(class_names, f1, present)},
    }
