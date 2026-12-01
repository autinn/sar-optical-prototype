import json
import math

import pytest
import torch
from torch.nn import functional as F

from sar_optical_prototype.data.classes import CLASSES
from sar_optical_prototype.models.segmenter import build_model
from sar_optical_prototype.prototypes import compute
from sar_optical_prototype.prototypes.criteria import criteria
from sar_optical_prototype.prototypes.loss import load_anchors, patch_labels, proto_loss
from sar_optical_prototype.utils import ROOT, load_config


def test_patch_labels_majority_purity_unlabelled_and_blank():
    mask = torch.zeros(1, 32, 32, dtype=torch.long)
    mask[0, :16, 16:] = 3                                               # token (0, 1): class 3
    mask[0, 16:, :16] = 255                                             # token (1, 0): unlabelled
    mask[0, 16:, 16:28] = 5                                             # token (1, 1): 3/4 class 5, 1/4 class 0
    blank = torch.zeros(1, 32, 32, dtype=torch.bool)
    blank[0, :16, :16] = True                                           # token (0, 0): no SAR signal
    labels = patch_labels(mask, 8, 16, 0.5, blank, 0.5)
    assert labels.tolist() == [[[-1, 3], [-1, 5]]]
    assert patch_labels(mask, 8, 16, 0.8).tolist() == [[[0, 3], [-1, -1]]]


def test_infonce_values_and_gradient():
    protos = torch.eye(4)
    tokens = torch.eye(4)[[0, 1, 2, 3]].T.reshape(1, 4, 2, 2).clone().requires_grad_(True)
    labels = torch.tensor([[[0, 1], [2, -1]]])
    loss = proto_loss(tokens, labels, protos, "infonce", tau=0.1)
    expected = -math.log(math.exp(10) / (math.exp(10) + 3))             # each token on its own prototype
    assert abs(float(loss) - expected) < 1e-5
    loss.backward()
    assert tokens.grad[..., 1, 1].abs().sum() == 0                      # the skipped token gets no gradient
    assert float(proto_loss(tokens, torch.full_like(labels, -1), protos)) == 0.0


def test_infonce_blocks_the_centroid_shortcut_that_cos_allows():
    """With prototypes close together, the mean direction nearly satisfies the attraction-only loss but not eq. 1."""
    base = F.normalize(torch.ones(1, 16), dim=1)
    protos = F.normalize(base + 0.02 * torch.randn(4, 16, generator=torch.Generator().manual_seed(0)), dim=1)
    tokens = base.T.reshape(1, 16, 1, 1).repeat(1, 1, 1, 4)
    labels = torch.tensor([[[0, 1, 2, 3]]])
    assert float(proto_loss(tokens, labels, protos, "cos")) < 0.01
    assert float(proto_loss(tokens, labels, protos, "infonce", 0.03)) > 1.0
    with pytest.raises(ValueError):
        proto_loss(tokens, labels, protos, "l2")


def tiny_cfg(path):
    return {**load_config([ROOT / path]), "pretrained": False, "vit_model": "tiny"}


def test_random_anchors_orthonormal_and_fixed():
    cfg = tiny_cfg("configs/prototypes/em_random.yaml")
    model = build_model(cfg)
    a = load_anchors(cfg, ".", "cpu", model)
    assert a.shape == (len(CLASSES), model.meta_enc.vit.config.hidden_size)
    assert torch.allclose(a @ a.T, torch.eye(len(CLASSES)), atol=1e-5)
    assert torch.equal(a, load_anchors(cfg, ".", "cpu", model))


def test_anchors_must_match_the_run(tmp_path):
    cfg = tiny_cfg("configs/prototypes/em_optical.yaml")
    model = build_model(cfg)
    tap = model.meta_enc.taps[-1]
    torch.save({"optical": torch.eye(len(CLASSES), 64), "sar": None, "model": "tiny", "tap": tap,
                "classes": CLASSES}, tmp_path / "prototypes_web_l23.pt")
    assert load_anchors(cfg, tmp_path, "cpu", model).shape == (len(CLASSES), 64)
    with pytest.raises(ValueError):
        load_anchors({**cfg, "proto_source": "sar"}, tmp_path, "cpu", model)        # no SAR row in the file
    with pytest.raises(ValueError):
        load_anchors({**cfg, "vit_model": "facebook/other"}, tmp_path, "cpu", model)
    with pytest.raises(ValueError):
        load_anchors({**cfg, "optical": True}, tmp_path, "cpu", model)               # SAR-only ViT runs only


def test_frozen_prototypes_file_and_report(data_root, tmp_path):
    out = tmp_path / "p.pt"
    report = compute.run(data_root, out, model="tiny", device="cpu", batch_size=1, workers=0)
    p = torch.load(out, weights_only=False)
    assert p["optical"].shape == p["sar"].shape == (len(CLASSES), 64) and p["model"] == "tiny"
    present = p["counts_optical"] > 0
    assert torch.allclose(p["optical"][present].norm(dim=1), torch.ones(int(present.sum())), atol=1e-5)
    saved = json.loads(out.with_suffix(".json").read_text())
    assert saved["confusion"]["sar_to_optical"] == report["confusion"]["sar_to_optical"]
    c = criteria(saved, "Agricultural", "Barren")
    assert set(c) >= {"separation_ratio", "reachability", "precision"}


def test_criteria_on_a_known_report():
    report = {"classes": ["A", "B", "C"],
              "angles": {"optical": [[0, 12, 20], [12, 0, 20], [20, 20, 0]], "sar": [[0, 4, 20], [4, 0, 20], [20, 20, 0]]},
              "confusion": {"sar_to_optical": [[7, 3, 0], [1, 9, 0], [2, 0, 8]]}}
    c = criteria(report, "A", "B")
    assert c["separation_ratio"] == 3.0 and c["reachability"] == 70.0 and c["precision"] == 70.0
