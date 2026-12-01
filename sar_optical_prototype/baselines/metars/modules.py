"""MetaRS building blocks (Zhou et al., 2026): SCSE attention, the fusion module F(C_i, X_i) and the recovery of a
missing modality's meta feature. Used by models.segmenter when its MetaRS flags are on."""

import torch
from torch import nn


class SCSE(nn.Module):
    """Concurrent spatial and channel squeeze-excitation (Roy et al., 2018), as segmentation_models_pytorch."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.cse = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels // reduction, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(channels // reduction, channels, 1), nn.Sigmoid())
        self.sse = nn.Sequential(nn.Conv2d(channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cse(x) + x * self.sse(x)


class Fusion(nn.Module):
    """F(a, b) per stage: SCSE(a), SCSE(b) -> concat -> 1x1 conv-BN-ReLU back to C -> SCSE [+ a] (official
    Fusespfnv2_res).

    modalities: if given, the BatchNorm of each stage is kept per modality (weights stay shared). The official
    block is shared by the SAR and optical passes, so its BN running statistics pool both; with a ViT shared
    encoder the pooled statistics miscalibrate SAR-only inference, so that variant keeps them apart.
    """

    def __init__(self, channels_list, residual, modalities=None):
        super().__init__()
        self.residual = residual
        self.modal_bn = modalities is not None
        self.pre_a = nn.ModuleList(SCSE(c) for c in channels_list)
        self.pre_b = nn.ModuleList(SCSE(c) for c in channels_list)
        if self.modal_bn:
            self.conv = nn.ModuleList(nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False)) for c in channels_list)
            self.bn = nn.ModuleDict({m: nn.ModuleList(nn.BatchNorm2d(c) for c in channels_list) for m in modalities})
        else:
            self.conv = nn.ModuleList(nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
                                      for c in channels_list)
        self.post = nn.ModuleList(SCSE(c) for c in channels_list)
        for block in self.conv:
            nn.init.kaiming_normal_(block[0].weight, a=1)       # official ConvBNReLU.init_weight

    def forward(self, feats_a, feats_b, modality=None):
        if self.modal_bn and modality is None:
            raise ValueError("this fusion keeps BN statistics per modality; pass modality")
        out = []
        for i, (a, b) in enumerate(zip(feats_a, feats_b)):
            z = self.conv[i](torch.cat([self.pre_a[i](a), self.pre_b[i](b)], 1))
            if self.modal_bn:
                z = torch.relu(self.bn[modality][i](z))
            z = self.post[i](z)
            out.append(z + a if self.residual else z)
        return out


def recover(available):
    """Meta feature for a missing modality: the mean of the available modalities' (eq. 13-14)."""
    return [torch.stack(fs).mean(0) for fs in zip(*available)]
