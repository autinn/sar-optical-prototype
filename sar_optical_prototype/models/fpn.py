"""Semantic FPN head (Kirillov et al., 2019) as built in the official MetaRS code.

ever.module.FPN (the maskrcnn-benchmark FPN: 1x1 lateral + 3x3 output convolutions, no norm) feeds the
FarSeg "asymmetric decoder": every pyramid level goes through conv-BN-ReLU-upsample blocks until it is
at stride 4, the four maps are averaged, a 1x1 convolution classifies and a x4 bilinear upsampling
(align_corners=True, as nn.UpsamplingBilinear2d) brings the logits to the input resolution.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _conv(cin, cout, k):
    conv = nn.Conv2d(cin, cout, k, padding=k // 2)
    nn.init.kaiming_uniform_(conv.weight, a=1)
    nn.init.zeros_(conv.bias)
    return conv


class FPN(nn.Module):
    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        self.inner = nn.ModuleList(_conv(c, out_channels, 1) for c in in_channels_list)
        self.layer = nn.ModuleList(_conv(out_channels, out_channels, 3) for _ in in_channels_list)

    def forward(self, feats):
        """Coarse-to-fine top-down path; returns the levels in the input (fine-to-coarse) order."""
        last = self.inner[-1](feats[-1])
        out = [self.layer[-1](last)]
        for feat, inner, layer in zip(feats[-2::-1], self.inner[-2::-1], self.layer[-2::-1]):
            last = inner(feat) + F.interpolate(last, scale_factor=2, mode="nearest")
            out.insert(0, layer(last))
        return out


class AsymmetricDecoder(nn.Module):
    def __init__(self, in_channels=256, out_channels=128, strides=(4, 8, 16, 32), out_stride=4):
        super().__init__()
        self.blocks = nn.ModuleList()
        for s in strides:
            n_up = int(math.log2(s)) - int(math.log2(out_stride))
            layers = []
            for i in range(max(n_up, 1)):
                layers += [nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, padding=1, bias=False),
                           nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
                if n_up:
                    layers.append(nn.UpsamplingBilinear2d(scale_factor=2))
            self.blocks.append(nn.Sequential(*layers))

    def forward(self, feats):
        return sum(block(f) for block, f in zip(self.blocks, feats)) / len(self.blocks)


class SemanticFPN(nn.Module):
    """Stage features (strides 4-32) -> class logits at input resolution."""

    def __init__(self, in_channels_list, n_classes=8, fpn_channels=256, decoder_channels=128):
        super().__init__()
        self.fpn = FPN(in_channels_list, fpn_channels)
        self.decoder = AsymmetricDecoder(fpn_channels, decoder_channels)
        self.classifier = nn.Conv2d(decoder_channels, n_classes, 1)

    def forward(self, feats):
        x = self.classifier(self.decoder(self.fpn(feats)))
        return F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=True)
