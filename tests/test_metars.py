"""MetaRS baseline: covariance mask, alignment losses, fusion, and the official checkpoint key mapping."""

import importlib.util
import sys

import numpy as np
import pytest
import torch

from sar_optical_prototype.baselines.metars.covariance import (compute_masks, kmeans_1d, kmeans_1d_best,
                                                               mask_from_variance, official_mask)
from sar_optical_prototype.baselines.metars.losses import mmr_loss, mmr_losses, mse_loss
from sar_optical_prototype.baselines.metars.official import remap
from sar_optical_prototype.models.segmenter import SAROnly, Segmenter


def test_kmeans_and_mask_fraction():
    rng = np.random.default_rng(0)
    c = 32
    n = c * (c - 1) // 2
    var = np.zeros((c, c))
    iu = np.triu_indices(c, 1)
    values = rng.uniform(0, 1, n)
    values[rng.choice(n, n // 10, replace=False)] += 100              # a tenth of the entries are far more variable
    var[iu] = values
    labels, centroids = kmeans_1d(values, 2)
    assert np.all(np.diff(centroids) > 0) and (labels == 1).sum() == n // 10
    for rule in ("highest", "all_but_lowest"):
        mask = mask_from_variance(var, k=2, rule=rule)
        assert torch.equal(mask, mask.T) and mask.diagonal().sum() == 0 and int(mask[iu].sum()) == n // 10


def test_official_mask_rule_matches_the_official_computation():
    """Port of the official CovMatrix_mmr.set_mask_matrix: k-means over the whole C x C matrix (zeros included),
    num_sensitive = C^2 - |cluster 0|, the top num_sensitive values kept."""
    rng = np.random.default_rng(1)
    c = 48
    a = rng.gamma(0.5, 1.0, (c, c))
    var = (a + a.T) / 2
    mask, _ = official_mask(var, k=10)
    iu = np.triu_indices(c, 1)
    full = np.zeros((c, c))
    full[iu] = var[iu]
    labels, _ = kmeans_1d_best(full.ravel(), 10)
    flat = torch.flatten(torch.as_tensor(var, dtype=torch.float64) * torch.ones(c, c).triu(1))
    _, idx = torch.topk(flat, k=flat.numel() - int((torch.as_tensor(labels) == 0).sum()))
    ref = torch.zeros(c * c)
    ref[idx] = 1
    assert torch.equal(mask, ref.view(c, c))
    assert mask[iu].sum() > mask_from_variance(var, k=10)[iu].sum()     # the zeros make the official rule keep more


def test_upper_triangular_and_symmetric_masks_give_the_same_loss():
    torch.manual_seed(0)
    w = torch.randn(2, 16, 8, 8)
    upper = (torch.rand(16, 16) > 0.5).float().triu(1)
    assert torch.allclose(mmr_loss(w, upper), mmr_loss(w, upper + upper.T))


def test_kmeans_best_handles_a_spike_of_zeros():
    x = np.concatenate([np.zeros(5000), np.random.default_rng(2).uniform(1, 2, 3000), [50.0] * 10])
    labels, _ = kmeans_1d_best(x, 3)
    assert (labels[:5000] == 0).all() and (labels[5000:8000] == 1).all() and (labels[8000:] == 2).all()


@pytest.mark.skipif(importlib.util.find_spec("kmeans1d") is None, reason="kmeans1d not installed")
def test_lloyd_fallback_agrees_with_exact_kmeans1d():
    import kmeans1d
    rng = np.random.default_rng(3)
    c = 64
    a = rng.gamma(0.5, 1.0, (c, c))
    full = np.zeros((c, c))
    iu = np.triu_indices(c, 1)
    full[iu] = ((a + a.T) / 2)[iu]
    exact = np.asarray(kmeans1d.cluster(full.ravel(), 10)[0])
    real = sys.modules.pop("kmeans1d")
    sys.modules["kmeans1d"] = None                                     # force the Lloyd fallback
    try:
        lloyd, method = kmeans_1d_best(full.ravel(), 10)
    finally:
        sys.modules["kmeans1d"] = real
    assert method == "lloyd" and abs(int((lloyd == 0).sum()) - int((exact == 0).sum())) <= 0.01 * full.size


class _Pairs(torch.utils.data.Dataset):
    def __init__(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        self.sar, self.rgb = torch.randn(n, 1, 64, 64, generator=g), torch.randn(n, 3, 64, 64, generator=g)

    def __len__(self):
        return len(self.sar)

    def __getitem__(self, i):
        return {"sar": self.sar[i], "rgb": self.rgb[i]}


def test_covariance_mask_no_grad_symmetric_reproducible():
    torch.manual_seed(0)
    model = Segmenter(pretrained=False, specific=False, reg_decoder=False)
    loader = torch.utils.data.DataLoader(_Pairs(4, 0), batch_size=2)
    a = compute_masks(model, loader, torch.device("cpu"), clusters=3)
    b = compute_masks(model, loader, torch.device("cpu"), clusters=3)
    assert model.training
    for m, v, m2 in zip(a["masks"], a["variance"], b["masks"]):
        assert not m.requires_grad and not v.requires_grad
        assert torch.equal(m, m.T) and torch.equal(m, m2) and set(m.unique().tolist()) <= {0.0, 1.0}
    assert [m.shape[0] for m in a["masks"]] == [64, 256, 512]


def test_alignment_losses():
    torch.manual_seed(0)
    f = [torch.randn(2, c, 8, 8) for c in (256, 512, 1024, 2048)]
    assert float(mse_loss(f, [t.clone() for t in f])) == 0.0
    w = [torch.nn.functional.instance_norm(torch.randn(2, c, 16, 16)) for c in (64, 256, 512)]
    masks = [torch.ones(c, c) - torch.eye(c) for c in (64, 256, 512)]
    assert mmr_losses(w, [t.clone() for t in w], masks) > 0
    assert float(mmr_loss(w[0], torch.zeros(64, 64))) == 0.0


def test_fusion_modality_bn_keeps_sar_inference_independent_of_optical_stats():
    torch.manual_seed(0)
    model = Segmenter(pretrained=False, fusion_modality_bn=True)
    sar, rgb = torch.randn(2, 1, 64, 64), torch.randn(2, 3, 64, 64) * 5 + 3
    model.train()
    model(sar, rgb)
    model.eval()
    before = SAROnly(model)(sar)[0]
    for bn in model.fusion.bn["rgb"]:
        bn.running_mean.fill_(100.0)
        bn.running_var.fill_(1e-3)
    assert torch.equal(before, SAROnly(model)(sar)[0])


def test_official_keys_map_onto_every_parameter():
    """remap of the official names (reconstructed from ours) covers the whole MetaRS state dict."""
    ours = Segmenter(pretrained=False).state_dict()
    inverse = {}
    for k in ours:
        head, _, rest = k.partition(".")
        if head == "enc":
            m, _, r = rest.partition(".")
            inverse[f"en_{m}.resnet.{r}"] = k
        elif head == "meta_enc":
            inverse[f"en_content.resnet.{rest}"] = k
        elif head == "meta_conv1":
            inverse[f"rgb_conv1.{rest.removeprefix('rgb.')}"] = k
    mapped = remap({off: ours[k] for off, k in inverse.items()})
    assert all(mapped[inverse[off]] is ours[inverse[off]] for off in inverse)
    with pytest.raises(KeyError):
        remap({"unknown.weight": torch.zeros(1)})
