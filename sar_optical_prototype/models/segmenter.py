"""The one configurable segmentation model behind every row of the paper's tables.

Flags select the design. Our model (`shared_encoder: dinov3_lora`, everything else off) is a single DINOv3 + LoRA
encoder that reads SAR through a 1x1 convolution (1 -> 3 channels) and feeds a Semantic-FPN decoder; the ResNet-50
SAR-only baseline is the same path with a ResNet `specific` encoder. MetaRS co-training (Zhou et al., 2026) turns on
the optical modality and its parts (baselines/metars):

- `specific`: one encoder per modality f_s^i; `meta`: the weight-shared encoder f_c (ResNet-50, or DINOv3 + LoRA
  with `shared_encoder: dinov3_lora`), one first convolution per modality as in the official rgb_conv1;
- the fusion module F(C_i, X_i) gives Z_i, and the decoder D_i reads [Z_i, R_i], with R_i the recovered meta slot
  (the mean of the available modalities' meta features; R_sar = C_sar at test time and, as in the official code,
  during training);
- `reg_decoder`: the training-only regularisation decoder D_c on the fused meta features;
- `mmr` / `mse`: the covariance and MSE alignment losses (baselines/metars/losses.py) on the meta features.

Only the SAR path runs at test time (SAROnly). Attribute names match the checkpoints the paper's runs saved
(`meta_enc`, `meta_conv1`, `decoders`, ...), so they load unchanged.
"""

import torch
from torch import nn

from sar_optical_prototype.baselines.metars.modules import Fusion, recover
from sar_optical_prototype.data.classes import CLASSES
from sar_optical_prototype.models.dinov3_lora import MODEL as VIT_MODEL
from sar_optical_prototype.models.dinov3_lora import TAPS, DINOv3Encoder
from sar_optical_prototype.models.fpn import SemanticFPN
from sar_optical_prototype.models.resnet import STAGE_CHANNELS, WHITEN_CHANNELS, ResNetEncoder, adapt_conv1

N_CLASSES = len(CLASSES)
MODALITIES = ("sar", "rgb")


class Segmenter(nn.Module):
    def __init__(self, n_classes=N_CLASSES, sar_channels=1, optical=True, specific=True, meta=True,
                 ibn_specific=False, ibn_meta=True, mmr=True, mse=True, reg_decoder=True, pretrained="v1",
                 shared_encoder="resnet", lora_rank=8, lora_alpha=16, lora_dropout=0.05,
                 vit_taps=TAPS, vit_model=VIT_MODEL, compile_vit=False, fusion_modality_bn=False):
        super().__init__()
        if shared_encoder not in ("resnet", "dinov3_lora"):
            raise ValueError(f"shared_encoder {shared_encoder!r}; use resnet or dinov3_lora")
        vit = dict(lora_rank=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout, taps=vit_taps,
                   pretrained=bool(pretrained), model=vit_model, compile_vit=compile_vit)
        if not (specific or meta):
            raise ValueError("at least one of specific / meta encoders is needed")
        if mmr and not (meta and ibn_meta):
            raise ValueError("the covariance loss needs the meta encoder with ibn_meta")
        if (mmr or mse or reg_decoder) and not optical:
            raise ValueError("mmr, mse and reg_decoder need the optical modality")
        self.modalities = MODALITIES if optical else ("sar",)
        self.specific, self.meta, self.mmr, self.mse, self.reg_decoder = specific, meta, mmr, mse, reg_decoder
        in_ch = {"sar": sar_channels, "rgb": 3}
        if specific:
            self.enc = nn.ModuleDict({m: ResNetEncoder(in_ch[m], ibn_specific, pretrained) for m in self.modalities})
        if meta and shared_encoder == "dinov3_lora":
            # the ViT reads the optical input directly; SAR enters through a 1x1 adapter that starts as a grey
            # image (ones), so the pretrained patch embedding sees its three channels equally at step 0
            self.meta_enc = DINOv3Encoder(**vit, whiten=ibn_meta)
            self.meta_conv1 = nn.ModuleDict({"sar": nn.Conv2d(in_ch["sar"], 3, 1)})
            nn.init.ones_(self.meta_conv1["sar"].weight)
            nn.init.zeros_(self.meta_conv1["sar"].bias)
        elif meta:
            # the trunk's own conv1 reads SAR; the optical input gets its own first convolution (official
            # rgb_conv1, which is randomly initialised there and starts from the pretrained filters here)
            self.meta_enc = ResNetEncoder(in_ch["sar"], ibn_meta, pretrained)
            self.meta_conv1 = nn.ModuleDict()
            if optical:
                self.meta_conv1["rgb"] = adapt_conv1(ResNetEncoder(3, False, pretrained).conv1, 3)
        if specific and meta:
            self.fusion = Fusion(STAGE_CHANNELS, residual=True, modalities=self.modalities if fusion_modality_bn else None)
        dec_channels = [2 * c if specific and meta else c for c in STAGE_CHANNELS]
        self.decoders = nn.ModuleDict({m: SemanticFPN(dec_channels, n_classes) for m in self.modalities})
        if reg_decoder:
            self.reg_fusion = Fusion(STAGE_CHANNELS, residual=False)
            self.reg_decoder_head = SemanticFPN(list(STAGE_CHANNELS), n_classes)
        self.whiten_channels = (self.meta_enc.whiten_channels if shared_encoder == "dinov3_lora" else WHITEN_CHANNELS) if mmr else ()

    def encode(self, m, x):
        """Specific stage features, meta stage features, whitened meta maps and, for a ViT meta encoder, the
        patch tokens of every tap (None otherwise) of modality m."""
        spec = self.enc[m](x)[0] if self.specific else None
        if not self.meta:
            return spec, None, [], None
        if isinstance(self.meta_enc, DINOv3Encoder):
            meta, white, tokens = self.meta_enc(x, self._conv1(m), with_tokens=True)
            return spec, meta, white, tokens
        meta, white = self.meta_enc(x, self._conv1(m))
        return spec, meta, white, None

    def _conv1(self, m):
        return self.meta_conv1[m] if m in self.meta_conv1 else None

    def branch(self, spec, meta, recovered, modality=None):
        """Decoder input of one modality: [F(C, X), R], or whichever encoder exists alone."""
        if self.specific and self.meta:
            return [torch.cat([z, r], 1) for z, r in zip(self.fusion(spec, meta, modality), recovered)]
        return spec if self.specific else meta

    def forward(self, sar, rgb=None):
        """Logits per present modality ("sar", "rgb"), "fuse" from the regularisation decoder when optical is
        present, plus the features the alignment and prototype losses read ("meta", "specific", "whitened",
        "tokens": the ViT's last-tap patch tokens, "taps": those of every tap; None for a ResNet)."""
        inputs = {"sar": sar}
        if rgb is not None and "rgb" in self.modalities:
            inputs["rgb"] = rgb
        out = {"meta": {}, "specific": {}, "whitened": {}, "tokens": {}, "taps": {}}
        for m, x in inputs.items():
            spec, meta, white, taps = self.encode(m, x)
            out["specific"][m], out["meta"][m], out["whitened"][m] = spec, meta, white
            out["taps"][m], out["tokens"][m] = taps, taps[-1] if taps is not None else None
            out[m] = self.decoders[m](self.branch(spec, meta, recover([meta]) if meta is not None else None, m))
        if self.reg_decoder and len(inputs) == len(MODALITIES):
            out["fuse"] = self.reg_decoder_head(self.reg_fusion(out["meta"]["sar"], out["meta"]["rgb"]))
        return out

    def whitened(self, sar, rgb):
        """Instance-normalised meta maps of both modalities, for the covariance mask pass."""
        return self.meta_enc(sar, self._conv1("sar"))[1], self.meta_enc(rgb, self._conv1("rgb"))[1]

    def vit_parameters(self):
        """The trainable parameters of the ViT encoder (LoRA + reassembly), for their own LR group."""
        if self.meta and isinstance(self.meta_enc, DINOv3Encoder):
            return self.meta_enc.trainable_parameters()
        return []

    def transfer_features(self, out):
        """The per-modality stage features the MSE is applied to: meta if there is a meta encoder."""
        return out["meta"] if self.meta else out["specific"]


class SAROnly(nn.Module):
    """The deployment path: only the SAR branch runs; returns (logits, None) for inference.slide_logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, sar):
        return self.model(sar)["sar"], None


MODEL_KEYS = ("optical", "specific", "meta", "ibn_specific", "ibn_meta", "mmr", "mse", "reg_decoder", "pretrained")
OPTIONAL_KEYS = ("shared_encoder", "lora_rank", "lora_alpha", "lora_dropout", "vit_taps", "vit_model", "compile_vit",
                 "fusion_modality_bn")


def build_model(cfg, sar_channels=1):
    """The model of a run config (the flags above; everything else in the config is ignored)."""
    if cfg.get("optical_encoder", "resnet") != "resnet":
        raise ValueError("optical_encoder dinov3_lora is not part of this release")
    model = Segmenter(sar_channels=sar_channels, **{k: cfg[k] for k in MODEL_KEYS},
                      **{k: cfg[k] for k in OPTIONAL_KEYS if k in cfg})
    if cfg.get("input", "sar") == "rgb":   # optical-input reference: the 1x1 adapter starts as the identity on RGB
        if cfg.get("optical") or cfg.get("shared_encoder") != "dinov3_lora" or cfg.get("specific"):
            raise ValueError("input rgb is wired for the single-path ViT runs")
        conv = model.meta_conv1["sar"]
        with torch.no_grad():
            conv.weight.zero_()
            conv.bias.zero_()
            for i in range(3):
                conv.weight[i, conv.in_channels - 3 + i] = 1.0
    return model
