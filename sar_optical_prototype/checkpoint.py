"""Slim checkpoints: drop the frozen DINOv3 backbone weights, restore them from the HF model on load.

A ViT run's checkpoint stores ~1.2 GB of DINOv3 weights that never change during training (only LoRA and
the reassembly train). `slim` removes every key under a `.vit.` module that is not a LoRA factor and records
a fingerprint of the removed weights; `load_model` rebuilds the model with the pretrained backbone
(`AutoModel.from_pretrained`, gated: HF_TOKEN), loads the slim state on top, and checks that only frozen keys
were missing and that the backbone matches the fingerprint, so a changed upstream model cannot pass silently.
Full checkpoints (no `vit_stripped` entry) load as before, without any download.

    python -m sar_optical_prototype.checkpoint slim runs/metars_r1_vit_web/seed0/final.pt /tmp/final_slim.pt
    python -m sar_optical_prototype.checkpoint check runs/metars_r1_vit_web/seed0/final.pt /tmp/final_slim.pt   # same logits
"""

import argparse
import re
from pathlib import Path

import torch

from sar_optical_prototype.models.segmenter import build_model

_FROZEN = re.compile(r"(^|\.)vit\.")


def frozen_vit_keys(keys):
    """State-dict keys of the frozen DINOv3 backbone weights: under a `.vit.` module, not a LoRA factor."""
    return [k for k in keys if _FROZEN.search(k) and "lora_" not in k]


def fingerprint(state, keys):
    """Per-encoder float64 sums of a few backbone tensors (patch embedding, first and last block, final norm)."""
    out = {}
    for k in keys:
        if re.search(r"(patch_embeddings\.weight|layer\.0\.mlp\.up_proj\.weight|layer\.23\.attention\.v_proj\.(base\.)?weight|vit\.norm\.weight)$", k):
            out[k] = float(state[k].double().sum())
    return out


def is_slim(ck):
    return "vit_stripped" in ck


def slim(ck):
    """A copy of checkpoint dict `ck` without the frozen ViT weights (no-op for a model without a ViT)."""
    if is_slim(ck):
        return ck
    state = ck["model"]
    drop = frozen_vit_keys(state.keys())
    if not drop:
        return ck
    keep = {k: v for k, v in state.items() if k not in set(drop)}
    return {**ck, "model": keep,
            "vit_stripped": {"keys": len(drop), "fingerprint": fingerprint(state, drop),
                             "vit_model": ck["config"].get("vit_model")}}


def load_model(ck, sar_channels, device="cpu"):
    """Build the run's model and load checkpoint dict `ck` into it (full or slim). Returns the model in eval mode."""
    cfg = ck["config"]
    if not is_slim(ck):
        model = build_model({**cfg, "pretrained": False}, sar_channels)
        model.load_state_dict(ck["model"])
        return model.to(device).eval()
    # the backbone comes from the pretrained HF model; the ResNets are overwritten by the state below anyway
    model = build_model({**cfg, "pretrained": cfg.get("pretrained") or "v1"}, sar_channels)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    frozen = set(frozen_vit_keys(model.state_dict().keys()))
    if unexpected or set(missing) - frozen:
        raise RuntimeError(f"slim checkpoint does not fit the model: unexpected {unexpected[:5]}, "
                           f"missing non-backbone {sorted(set(missing) - frozen)[:5]}")
    if len(missing) != ck["vit_stripped"]["keys"]:
        raise RuntimeError(f"{len(missing)} backbone keys restored, checkpoint stripped {ck['vit_stripped']['keys']}")
    now = fingerprint(model.state_dict(), sorted(frozen))
    for k, v in ck["vit_stripped"]["fingerprint"].items():
        if k not in now or abs(now[k] - v) > 1e-6 * max(1.0, abs(v)):
            raise RuntimeError(f"pretrained backbone differs from the one this run trained with ({k}: {now.get(k)} vs {v})")
    return model.to(device).eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["slim", "check"])
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args(argv)
    if args.action == "slim":
        ck = torch.load(args.src, map_location="cpu", weights_only=False)
        out = slim(ck)
        tmp = Path(str(args.dst) + ".tmp")
        torch.save(out, tmp)
        tmp.replace(args.dst)
        print(f"{args.src} ({Path(args.src).stat().st_size / 1e9:.2f} GB) -> {args.dst} "
              f"({Path(args.dst).stat().st_size / 1e9:.2f} GB), stripped {out.get('vit_stripped', {}).get('keys', 0)} keys")
        return
    full = torch.load(args.src, map_location="cpu", weights_only=False)
    small = torch.load(args.dst, map_location="cpu", weights_only=False)
    a, b = load_model(full, 1), load_model(small, 1)
    x = torch.randn(1, 1, 512, 512, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        la, lb = a(x)["sar"], b(x)["sar"]
    diff = float((la - lb).abs().max())
    print(f"max |logit difference| {diff:.3e}; argmax agreement {float((la.argmax(1) == lb.argmax(1)).float().mean()):.6f}")
    if diff > 1e-4:
        raise SystemExit("slim checkpoint does not reproduce the full one")


if __name__ == "__main__":
    main()
