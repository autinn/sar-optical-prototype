"""MetaRS alignment losses: the masked covariance loss (L_mmr) and the meta-feature MSE (L_mse).

Paper equations (Zhou et al., 2026): instance-normalised feature maps (eq. 1-3), their covariance (eq. 4), the masked
L1 penalty averaged over the batch (eq. 10) and the SAR/optical MSE (eq. 11). Normalisations follow the official code
(module/baseline/base_metars/mmr.py): covariance divided by HW - 1 with eps on the diagonal, the L1 sum divided by the
number of masked entries, and the MSE averaged over the stages it is applied to.
"""

import torch
from torch.nn import functional as F

EPS = 1e-5


def covariance(w):
    """(B, C, H, W) instance-normalised features -> (B, C, C) covariance in float32 (eq. 4)."""
    b, c = w.shape[:2]
    f = w.float().reshape(b, c, -1)
    hw = f.shape[-1]
    return torch.bmm(f, f.transpose(1, 2)) / max(hw - 1, 1) + EPS * torch.eye(c, device=f.device)


def mmr_loss(w, mask):
    """||Sigma (.) mask||_1 / |mask| for one feature map, averaged over the batch (eq. 10); 0 for an empty mask."""
    n = mask.sum()
    if n == 0:
        return w.sum() * 0
    cov = covariance(w) * mask.to(w.device)
    return (cov.abs().sum((1, 2)) / n).mean()


def mmr_losses(w_sar, w_rgb, masks):
    """Mean of L_mmr over the whitened layers and both modalities (official mmr_Loss)."""
    total = 0.0
    for ws, wo, m in zip(w_sar, w_rgb, masks):
        total = total + mmr_loss(ws, m) + mmr_loss(wo, m)
    return total / (2 * len(masks))


def mse_loss(feats_sar, feats_rgb, stages=(3, 4)):
    """MSE between the two modalities' features, averaged over `stages` (1-based encoder stages)."""
    return sum(F.mse_loss(feats_sar[s - 1].float(), feats_rgb[s - 1].float()) for s in stages) / len(stages)
