"""ResNet-50 encoder returning the four stage outputs, optionally in the IBN-Net style of MetaRS.

With `ibn`, the stem's BatchNorm becomes an InstanceNorm and an extra InstanceNorm is inserted after
the residual addition of the last block of stages 1 and 2, before the ReLU (official MetaRS code,
module/baseline/base_resnet/_resnets.py, wt_layer=[0,0,2,2,2,0,0]). Those three instance-normalised
maps are the "whitened" features on which the meta-modal covariance loss is computed, so the
encoder returns them alongside the stage outputs. Without `ibn` the module is a plain torchvision
ResNet-50 (minus avgpool/fc) with the same state-dict keys; with it, the only difference in the keys
is the stem's BatchNorm (gone), since the inserted InstanceNorms have no parameters.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

STAGE_CHANNELS = (256, 512, 1024, 2048)        # strides 4, 8, 16, 32
WHITEN_CHANNELS = (64, 256, 512)               # stem, stage 1, stage 2 (when ibn)
WEIGHTS = {"v1": ResNet50_Weights.IMAGENET1K_V1,  # resnet50-19c8e357.pth, the checkpoint the official code loads
           "v2": ResNet50_Weights.IMAGENET1K_V2}


def adapt_conv1(conv, in_channels):
    """First convolution for `in_channels` inputs. One channel sums the pretrained RGB filters (the
    official patch_first_conv), three keeps them, anything else tiles them and rescales."""
    if in_channels == conv.in_channels:
        return conv
    new = nn.Conv2d(in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
    with torch.no_grad():
        w = conv.weight
        if in_channels == 1:
            new.weight.copy_(w.sum(1, keepdim=True))
        else:
            idx = torch.arange(in_channels) % w.shape[1]
            new.weight.copy_(w[:, idx] * (w.shape[1] / in_channels))
    return new


class INBottleneck(nn.Module):
    """A torchvision Bottleneck whose output is instance-normalised after the residual addition.

    Returns (relu(out), out) so the pre-activation whitened map can be used by the covariance loss.
    The block's layers are re-attached under their original names, so the keys stay torchvision's.
    """

    def __init__(self, block):
        super().__init__()
        for name in ("conv1", "bn1", "conv2", "bn2", "conv3", "bn3", "downsample"):
            setattr(self, name, getattr(block, name))
        self.norm = nn.InstanceNorm2d(block.bn3.num_features, affine=False)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        identity = x if self.downsample is None else self.downsample(x)
        w = self.norm(out + identity)
        return F.relu(w), w                      # not in place: w is kept for the loss


class ResNetEncoder(nn.Module):
    def __init__(self, in_channels=3, ibn=False, pretrained="v1"):
        super().__init__()
        r = resnet50(weights=WEIGHTS[pretrained] if pretrained else None)
        self.ibn = ibn
        self.conv1 = adapt_conv1(r.conv1, in_channels)
        self.bn1 = nn.InstanceNorm2d(64, affine=False) if ibn else r.bn1
        self.maxpool = r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        if ibn:
            self.layer1[-1] = INBottleneck(self.layer1[-1])
            self.layer2[-1] = INBottleneck(self.layer2[-1])

    @staticmethod
    def _stage(layer, x):
        w = None
        for block in layer:
            x = block(x)
            if isinstance(x, tuple):
                x, w = x
        return x, w

    def forward(self, x, conv1=None):
        """Returns ([c2, c3, c4, c5], [w_stem, w1, w2]); the second list is empty without ibn.

        `conv1` lets a weight-shared encoder use a different first convolution per modality.
        """
        x = self.bn1((conv1 or self.conv1)(x))
        whitened = [x] if self.ibn else []
        x = self.maxpool(F.relu(x))
        c2, w1 = self._stage(self.layer1, x)
        c3, w2 = self._stage(self.layer2, c2)
        c4, _ = self._stage(self.layer3, c3)
        c5, _ = self._stage(self.layer4, c4)
        if self.ibn:
            whitened += [w1, w2]
        return [c2, c3, c4, c5], whitened
