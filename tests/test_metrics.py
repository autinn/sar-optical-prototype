import numpy as np
import pytest
import torch

from sar_optical_prototype.inference import slide_logits, window_starts
from sar_optical_prototype.metrics import IGNORE, confusion, scores


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_iou_and_f1_match_torchmetrics(seed):
    tm = pytest.importorskip("torchmetrics")
    g = torch.Generator().manual_seed(seed)
    pred = torch.randint(0, 8, (2, 64, 64), generator=g)
    mask = torch.randint(0, 8, (2, 64, 64), generator=g)
    mask[:, :8] = IGNORE
    s = scores(confusion(pred, mask, 8), [str(i) for i in range(8)])
    valid = mask != IGNORE
    ref_iou = tm.functional.jaccard_index(pred[valid], mask[valid], task="multiclass", num_classes=8, average="macro")
    ref_f1 = tm.functional.f1_score(pred[valid], mask[valid], task="multiclass", num_classes=8, average="macro")
    assert abs(s["miou"] - 100 * float(ref_iou)) < 1e-3 and abs(s["mf1"] - 100 * float(ref_f1)) < 1e-3


def test_absent_classes_are_left_out_of_the_mean():
    mask = torch.tensor([[0, 0, 1, 1]])
    s = scores(confusion(torch.tensor([[0, 0, 1, 0]]), mask, 3), ["a", "b", "c"])
    assert s["iou"]["c"] is None and abs(s["miou"] - 100 * np.mean([2 / 3, 1 / 2])) < 1e-9


def test_sliding_window_is_the_official_3x3_grid():
    assert window_starts(1024) == [0, 341, 512] and window_starts(512) == [0] and window_starts(128) == [0]

    class Const(torch.nn.Module):
        def forward(self, x):
            return x.mean(1, keepdim=True).repeat(1, 2, 1, 1), None

    x = torch.randn(1, 1, 1024, 1024)
    assert torch.allclose(slide_logits(Const(), x), x.repeat(1, 2, 1, 1), atol=1e-6)   # averaging is exact
