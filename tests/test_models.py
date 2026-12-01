import pytest
import torch
from torchvision.models import resnet50

from sar_optical_prototype.models.dinov3_lora import LORA_TARGETS, DINOv3Encoder, LoRALinear
from sar_optical_prototype.models.fpn import SemanticFPN
from sar_optical_prototype.models.resnet import ResNetEncoder
from sar_optical_prototype.models.segmenter import SAROnly, Segmenter, build_model
from sar_optical_prototype.utils import ROOT, load_config

CONFIGS = sorted((ROOT / "configs").glob("*/*.yaml"))


def small(cfg):
    return {**cfg, "pretrained": False, "vit_model": "tiny"}


@pytest.mark.parametrize("path", CONFIGS, ids=[f"{p.parent.name}/{p.stem}" for p in CONFIGS])
def test_every_config_builds_and_predicts(path):
    cfg = small(load_config([path]))
    model = build_model(cfg, 3 if cfg["input"] == "rgb" else 1).eval()
    x = torch.randn(2, 3 if cfg["input"] == "rgb" else 1, 64, 64)
    with torch.no_grad():
        out = model(x, torch.randn(2, 3, 64, 64))
    assert out["sar"].shape[:1] + out["sar"].shape[2:] == (2, 64, 64)
    assert ("rgb" in out) == cfg["optical"] and ("fuse" in out) == cfg["reg_decoder"]
    assert (out["tokens"]["sar"] is not None) == (cfg["shared_encoder"] == "dinov3_lora")


def test_resnet_without_ibn_is_torchvision_resnet50():
    torch.manual_seed(0)
    ref = resnet50().eval()
    enc = ResNetEncoder(3, ibn=False, pretrained=False).eval()
    enc.load_state_dict({k: v for k, v in ref.state_dict().items() if not k.startswith("fc.")})
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        feats, whitened = enc(x)
        c5 = ref.layer4(ref.layer3(ref.layer2(ref.layer1(ref.maxpool(ref.relu(ref.bn1(ref.conv1(x))))))))
    assert whitened == [] and torch.allclose(feats[-1], c5)
    ibn = ResNetEncoder(1, ibn=True, pretrained=False).eval()
    with torch.no_grad():
        _, whitened = ibn(torch.randn(1, 1, 64, 64))
    assert [w.shape[1] for w in whitened] == [64, 256, 512]


def test_fpn_output_resolution():
    head = SemanticFPN([256, 512, 1024, 2048], n_classes=8)
    feats = [torch.randn(1, c, 64 // s, 64 // s) for c, s in zip((256, 512, 1024, 2048), (4, 8, 16, 32))]
    assert head(feats).shape == (1, 8, 64, 64)


def test_vit_backbone_frozen_lora_trainable_and_zero_init():
    torch.manual_seed(0)
    enc = DINOv3Encoder(model="tiny", lora_rank=4)
    trainable = {n for n, p in enc.named_parameters() if p.requires_grad}
    assert all("lora_" in n or n.startswith("reassemble") for n in trainable)
    assert sum(isinstance(m, LoRALinear) for m in enc.modules()) == len(LORA_TARGETS) * 2
    torch.manual_seed(0)
    frozen = DINOv3Encoder(model="tiny", lora_rank=0)
    frozen.load_state_dict({k.replace(".base.", "."): v for k, v in enc.state_dict().items() if "lora_" not in k})
    x = torch.randn(1, 3, 64, 64)
    enc.eval()
    frozen.eval()
    with torch.no_grad():
        assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(enc(x)[0], frozen(x)[0]))   # B = 0 at start


def test_vit_stage_shapes_and_tokens():
    enc = DINOv3Encoder(model="tiny").eval()
    with torch.no_grad():
        stages, whitened, tokens = enc(torch.randn(1, 3, 128, 128), with_tokens=True)
    assert [s.shape[-1] for s in stages] == [32, 16, 8, 4] and whitened == []
    assert tokens[-1].shape[-2:] == (8, 8)


def test_sar_only_path_equals_full_forward():
    torch.manual_seed(0)
    model = Segmenter(pretrained=False).eval()
    sar = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        assert torch.equal(SAROnly(model)(sar)[0], model(sar, torch.randn(1, 3, 64, 64))["sar"])


def test_checkpoint_roundtrip_keeps_predictions(tmp_path):
    cfg = small(load_config([ROOT / "configs/prototypes/em_optical.yaml"]))
    torch.manual_seed(0)
    a = build_model(cfg).eval()
    torch.save({"model": a.state_dict()}, tmp_path / "ck.pt")
    torch.manual_seed(1)
    b = build_model(cfg).eval()
    b.load_state_dict(torch.load(tmp_path / "ck.pt", weights_only=True)["model"])
    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad():
        assert torch.equal(a(x)["sar"], b(x)["sar"])


def test_optical_input_adapter_starts_as_identity():
    cfg = small(load_config([ROOT / "configs/finetune/em_web_optical.yaml"]))
    w = build_model(cfg, 3).meta_conv1["sar"].weight[:, :, 0, 0]
    assert torch.equal(w, torch.eye(3))


def test_sar_adapter_starts_as_grey_image():
    cfg = small(load_config([ROOT / "configs/finetune/em_web_lora.yaml"]))
    conv = build_model(cfg).meta_conv1["sar"]
    assert torch.equal(conv.weight, torch.ones_like(conv.weight)) and torch.equal(conv.bias, torch.zeros(3))


def test_parameter_names_match_the_released_runs():
    """The SAR-only ViT keeps the attribute names its checkpoints were saved with."""
    cfg = small(load_config([ROOT / "configs/finetune/em_web_lora.yaml"]))
    keys = set(build_model(cfg).state_dict())
    assert any(k.startswith("meta_enc.vit.") for k in keys) and "meta_conv1.sar.weight" in keys
    assert any(k.startswith("decoders.sar.") for k in keys)
