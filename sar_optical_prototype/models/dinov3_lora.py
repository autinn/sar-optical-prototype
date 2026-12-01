"""DINOv3 ViT-L/16 encoder: frozen weights, LoRA on the attention projections, four intermediate blocks
reassembled DPT-style into the four ResNet stage shapes, so the same Semantic-FPN decoder reads it.

The backbone is facebook/dinov3-vitl16-pretrain-lvd1689m (web) or -sat493m (satellite), loaded with
transformers.AutoModel (gated: HF_TOKEN) and frozen. LoRA (Hu et al., 2022; hand-rolled, no peft) wraps
`q_proj`, `k_proj`, `v_proj` and `o_proj` of every `model.layer.N.attention`. The
blocks in `taps` (default 4, 11, 17, 23, the DINOv3 depth-head convention for ViT-L) give patch
tokens that, after the CLS and register tokens are dropped, are reshaped to (B, 1024, H/16, W/16)
and reassembled (Ranftl et al., 2021): a 1x1 projection to the stage's channels, then x4
(transposed conv 4/4), x2 (transposed conv 2/2), identity and 1/2 (average pool), each followed by
GroupNorm(32) + ReLU so the maps have the range of the ResNet's post-ReLU stage outputs. GroupNorm
rather than BatchNorm: the backbone is frozen and the fallback batch is 4, so no batch statistics
are relied on. A ViT has no instance norm, so by default the whitened-map list is empty; as the MetaRS
shared encoder (`whiten=True`) the instance-normalised token maps of the first two taps stand in for
the ResNet's IN outputs so the covariance loss has something to read. `vit_model: tiny` builds a random
2-block, 64-dim stand-in with the same interface for CPU tests.
"""

import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from sar_optical_prototype.models.resnet import STAGE_CHANNELS

MODEL = "facebook/dinov3-vitl16-pretrain-sat493m"
TAPS = (4, 11, 17, 23)
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")
# the checkpoint's config.json, so the architecture builds offline (pretrained: false, evaluate.py)
VITL16_SAT = dict(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096,
                  num_register_tokens=4, patch_size=16, image_size=224, rope_theta=100.0, pos_embed_rescale=2.0,
                  layerscale_value=1.0, key_bias=False, query_bias=True, value_bias=True, proj_bias=True,
                  mlp_bias=True, use_gated_mlp=False, hidden_act="gelu", layer_norm_eps=1e-5)
TINY = dict(VITL16_SAT, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)
TINY_TAPS = (0, 0, 1, 1)


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) B A dropout(x); A kaiming-uniform, B zero so the start equals the frozen layer."""

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b) * self.scaling


def apply_lora(vit, r, alpha, dropout, targets=LORA_TARGETS):
    """Wrap the attention projections of every block in place; returns the wrapped module names."""
    names = []
    for layer in vit.model.layer:
        for name in targets:
            setattr(layer.attention, name, LoRALinear(getattr(layer.attention, name), r, alpha, dropout))
            names.append(name)
    return names


def _hidden_states(vit, x):
    """[embeddings, block 0, ..., block L-1], each (B, 1 + registers + HW, dim)."""
    return vit(pixel_values=x, output_hidden_states=True).hidden_states


# torch.compile of the training forward leaves the HF backbone eager unless compile_vit (graph breaks inside)
_hidden_states_eager = torch.compiler.disable(_hidden_states)


def _resample(channels, factor):
    if factor == 4:
        return nn.ConvTranspose2d(channels, channels, 4, stride=4)
    if factor == 2:
        return nn.ConvTranspose2d(channels, channels, 2, stride=2)
    if factor == 1:
        return nn.Identity()
    return nn.AvgPool2d(2)                                   # 1/2: parameter-free, 2048 channels


class DINOv3Encoder(nn.Module):
    def __init__(self, lora_rank=8, lora_alpha=16, lora_dropout=0.05, taps=TAPS, pretrained=True,
                 model=MODEL, compile_vit=False, whiten=False):
        super().__init__()
        self.whiten = whiten
        from transformers import AutoModel, DINOv3ViTConfig   # here, so ResNet-only code runs without it
        self.tiny = model == "tiny"
        if self.tiny:
            self.vit = AutoModel.from_config(DINOv3ViTConfig(**TINY))
            taps = TINY_TAPS
        elif pretrained:
            self.vit = AutoModel.from_pretrained(model, token=os.environ.get("HF_TOKEN"))
        else:
            self.vit = AutoModel.from_config(DINOv3ViTConfig(**VITL16_SAT))
        if len(taps) != 4 or max(taps) >= self.vit.config.num_hidden_layers:
            raise ValueError(f"vit_taps {taps} must name four blocks of {self.vit.config.num_hidden_layers}")
        self.taps = tuple(taps)
        self.skip = 1 + self.vit.config.num_register_tokens  # CLS + registers come first in the token sequence
        self.patch = self.vit.config.patch_size
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.lora_rank = lora_rank
        if lora_rank:
            apply_lora(self.vit, lora_rank, lora_alpha, lora_dropout)
        dim = self.vit.config.hidden_size
        self.reassemble = nn.ModuleList(
            nn.Sequential(nn.Conv2d(dim, c, 1), _resample(c, f), nn.GroupNorm(32, c), nn.ReLU(inplace=True))
            for c, f in zip(STAGE_CHANNELS, (4, 2, 1, 0.5)))
        self.compile_vit = compile_vit

    def tap_maps(self, x):
        """Patch tokens of the tapped blocks as (B, dim, H/16, W/16) maps, CLS and registers dropped."""
        if x.shape[-2] % self.patch or x.shape[-1] % self.patch:
            raise ValueError(f"input {tuple(x.shape[-2:])} is not a multiple of the patch size {self.patch}")
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        hidden = (_hidden_states if self.compile_vit else _hidden_states_eager)(self.vit, x)
        maps = []
        for t in self.taps:
            tokens = hidden[t + 1][:, self.skip:]
            if tokens.shape[1] != h * w:
                raise RuntimeError(f"expected {h * w} patch tokens, got {tokens.shape[1]}")
            maps.append(tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w))
        return maps

    def forward(self, x, conv1=None, with_tokens=False):
        """Returns ([c2, c3, c4, c5] at strides 4-32, whitened): the ResNetEncoder interface. `conv1` is an
        input adapter applied before the patch embedding (a weight-shared encoder's per-modality entry,
        e.g. 1 -> 3 channels for SAR); whitened = instance-normalised first two taps when `whiten`, else [].
        with_tokens: also return the patch-token maps (B, dim, H/16, W/16) of every tap, for the prototype loss."""
        maps = self.tap_maps(conv1(x) if conv1 is not None else x)
        whitened = [F.instance_norm(m) for m in maps[:2]] if self.whiten else []
        stages = [block(m) for block, m in zip(self.reassemble, maps)]
        return (stages, whitened, maps) if with_tokens else (stages, whitened)

    @property
    def whiten_channels(self):
        return (self.vit.config.hidden_size,) * 2 if self.whiten else ()

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
