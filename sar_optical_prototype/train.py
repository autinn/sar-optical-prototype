"""Train one config: SAR-only fine-tuning, MetaRS co-training, prototype alignment or pixel distillation.

    python -m sar_optical_prototype.train --config configs/finetune/em_web_lora.yaml --seed 0
    python -m sar_optical_prototype.train --config configs/prototypes/em_optical.yaml --seed 0 --set steps=100

Config files merge left to right (a `base:` key pulls in another file first), then --set overrides. A run writes
runs/<name>/seed<seed>/: config.json, log.jsonl, val.jsonl, last.pt (resume), best.pt (highest validation mIoU) and
final.pt (the checkpoint the paper reports). Restarting the same command resumes from last.pt. Validation reads SAR
only, as at deployment. For MetaRS, the covariance mask is computed at `meta_start_step` (official begin_mmr_iter
1600) from `mask_tiles` training tiles, and L_mmr and L_mse apply from then on.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sar_optical_prototype.baselines.metars.covariance import compute_masks
from sar_optical_prototype.baselines.metars.losses import mmr_losses, mse_loss
from sar_optical_prototype.data.classes import CLASSES, DATASET
from sar_optical_prototype.data.tiles import FullTiles, Subset, TrainCrops, input_channels, model_input, run_tiles
from sar_optical_prototype.distill import soft_label_loss
from sar_optical_prototype.inference import slide_logits
from sar_optical_prototype.losses import ce_loss
from sar_optical_prototype.metrics import confusion, scores
from sar_optical_prototype.models.segmenter import SAROnly, build_model
from sar_optical_prototype.prototypes.loss import load_anchors, patch_labels, proto_loss
from sar_optical_prototype.utils import ROOT, forever, git_commit, load_config, pick_device, resolve, seed_everything


def lr_factor_poly(step, total, power=0.9, warmup=0):
    """base_lr * (1 - step / max_iters) ^ power (the official schedule), with an optional linear warm-up."""
    warm = (step + 1) / warmup if step < warmup else 1.0
    return warm * max(1 - step / max(total, 1), 0.0) ** power


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype, mode="sar"):
    """Confusion matrix of the SAR-only path with the official sliding-window protocol."""
    model.eval()
    sar_only = SAROnly(model)
    conf = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    for batch in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = slide_logits(sar_only, model_input(batch, mode).to(device, non_blocking=True))
        conf += confusion(logits.argmax(1), batch["mask"].to(device), len(CLASSES))
    return conf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    if cfg.get("dataset", "earthmiss") != DATASET:
        raise SystemExit(f"config dataset {cfg.get('dataset', 'earthmiss')!r} but EO_DATASET={DATASET!r}")
    run_dir = Path(args.out) / cfg["name"] / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    seed_everything(args.seed)
    amp_dtype = None
    if cfg["amp"] and device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    root = resolve(cfg["data_root"])
    mode = cfg.get("input", "sar")             # sar; rgb for the optical-input reference
    train_tiles = run_tiles(root, cfg, "train", limit=cfg["train_limit"])
    if cfg.get("kd_weight") and train_tiles.soft is None:
        raise ValueError("kd_weight > 0 needs kd_path: the teacher's soft labels (python -m sar_optical_prototype.distill)")
    val_tiles = run_tiles(root, cfg, "heldout", limit=cfg["val_limit"])
    loader_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(TrainCrops(train_tiles, cfg["crop"], augment=cfg["augment"]), batch_size=cfg["batch_size"],
                              shuffle=True, drop_last=True, num_workers=cfg["workers"], generator=loader_gen,
                              pin_memory=device.type == "cuda", persistent_workers=cfg["workers"] > 0)
    val_loader = DataLoader(FullTiles(val_tiles, optical=mode == "rgb"), batch_size=cfg["eval_batch_size"],
                            num_workers=cfg["workers"], pin_memory=device.type == "cuda")

    model = build_model(cfg, input_channels(cfg)).to(device)
    memory_format = torch.channels_last if cfg.get("channels_last") else torch.contiguous_format
    model = model.to(memory_format=memory_format)
    forward = torch.compile(model) if cfg.get("compile") else model
    # frozen weights (the DINOv3 backbone) stay out of the optimiser; LoRA + reassembly may take their own LR
    vit_params = model.vit_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    vit_ids = {id(p) for p in vit_params}
    groups = [{"params": [p for p in params if id(p) not in vit_ids]}]
    if vit_params:
        groups.append({"params": vit_params, "lr": cfg.get("lr_vit") or cfg["lr"]})
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor_poly(s, cfg["steps"], cfg["poly_power"], cfg["warmup"]))
    meta_losses = model.mmr or model.mse
    anchors = load_anchors(cfg, root, device, model) if cfg.get("proto_weight") else None
    masks = None                                   # covariance masks per whitened layer, once computed

    step, best = 0, -1.0
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        step, best, masks = ck["step"], ck["best"], ck.get("masks")
        print(f"resumed from step {step}")
    else:
        (run_dir / "config.json").write_text(json.dumps(
            {**cfg, "seed": args.seed, "device": str(device), "amp_dtype": str(amp_dtype), "git_commit": git_commit(),
             "train_tiles": len(train_tiles), "val_tiles": len(val_tiles),
             "train_cities": sorted(set(train_tiles.cities)), "val_cities": sorted(set(val_tiles.cities)),
             "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
             "trainable_params_m": round(sum(p.numel() for p in params) / 1e6, 2)}, indent=1))

    def checkpoint(path, resumable=False):
        state = {"model": model.state_dict(), "masks": masks, "step": step, "best": best, "config": cfg, "seed": args.seed}
        if resumable:
            state.update(opt=opt.state_dict(), sched=sched.state_dict(), scaler=scaler.state_dict())
        tmp = Path(str(path) + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)                      # atomic: a copy never sees a half-written file

    def update_masks():
        """Variance pass over a seeded subset of training tiles, clustered into the masks."""
        nonlocal masks
        loader = DataLoader(Subset(FullTiles(train_tiles, optical=True, crop=cfg["mask_crop"]), cfg["mask_tiles"], args.seed),
                            batch_size=cfg["eval_batch_size"], num_workers=cfg["workers"])
        t0 = time.time()
        result = compute_masks(model, loader, device, cfg["mask_clusters"], cfg["mask_rule"], amp_dtype)
        masks = [m.to(device) for m in result["masks"]]
        torch.save({**result, "step": step, "tiles": len(loader.dataset)}, run_dir / "masks.pt")
        print(f"step {step}: covariance masks from {len(loader.dataset)} tiles in {time.time() - t0:.0f}s, "
              f"sensitive fraction {[round(f, 3) for f in result['fraction']]}")

    print(f"{cfg['name']} seed {args.seed} on {device} ({amp_dtype}): {len(train_tiles)} train tiles, "
          f"{len(val_tiles)} val tiles, {cfg['steps']} steps, modalities {model.modalities}, "
          f"{sum(p.numel() for p in params) / 1e6:.2f}M trainable of {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")
    model.train()
    batches = forever(train_loader)
    log = (run_dir / "log.jsonl").open("a")
    t0, seen = time.time(), 0
    start = cfg["meta_start_step"]
    while step < cfg["steps"]:
        if model.mmr and step >= start and masks is None:
            update_masks()
            model.train()
        batch = next(batches)
        sar = model_input(batch, mode).to(device, non_blocking=True).contiguous(memory_format=memory_format)
        rgb = batch["rgb"].to(device, non_blocking=True).contiguous(memory_format=memory_format) if "rgb" in model.modalities else None
        mask = batch["mask"].to(device, non_blocking=True)
        zero = torch.zeros((), device=device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            out = forward(sar, rgb)
            l_sar = ce_loss(out["sar"], mask)
            l_rgb = ce_loss(out["rgb"], mask) if "rgb" in out else zero
            l_fuse = ce_loss(out["fuse"], mask) if "fuse" in out else zero
            active = meta_losses and step >= start
            l_mmr = mmr_losses(out["whitened"]["sar"], out["whitened"]["rgb"], masks) if model.mmr and active else zero
            feats = model.transfer_features(out)
            l_mse = mse_loss(feats["sar"], feats["rgb"], cfg["mse_stages"]) if model.mse and active else zero
            l_proto = zero
            if anchors is not None:
                labels = patch_labels(mask, len(CLASSES), model.meta_enc.patch, cfg["proto_purity"],
                                      batch["blank"].to(device, non_blocking=True), cfg["proto_max_blank"])
                l_proto = proto_loss(out["tokens"]["sar"], labels, anchors, cfg["proto_loss"], cfg["proto_tau"])
            l_kd = (soft_label_loss(out["sar"], batch["soft"].to(device, non_blocking=True), mask,
                                    batch["blank"].to(device, non_blocking=True)) if cfg.get("kd_weight") else zero)
        loss = (l_sar + l_rgb + l_fuse + l_mmr + cfg["alpha"] * l_mse + cfg["proto_weight"] * l_proto
                + cfg["kd_weight"] * l_kd)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: sar {l_sar.item()} rgb {l_rgb.item()} "
                                     f"fuse {l_fuse.item()} mmr {l_mmr.item()} mse {l_mse.item()} "
                                     f"proto {l_proto.item()} kd {l_kd.item()}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg["clip"] or float("inf"))
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        seen += 1

        if step % cfg["log_every"] == 0 or step == cfg["steps"]:
            rate = seen / (time.time() - t0)
            row = {"step": step, "loss": loss.item(), "seg": l_sar.item(), "rgb": l_rgb.item(), "fuse": l_fuse.item(),
                   "mmr": l_mmr.item(), "mse": l_mse.item(), "proto": l_proto.item(), "kd": l_kd.item(),
                   "grad_norm": float(grad_norm), "lr": sched.get_last_lr()[0], "steps_per_s": rate,
                   "eta_h": (cfg["steps"] - step) / rate / 3600}
            if device.type == "cuda":
                row["gpu_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
            t0, seen = time.time(), 0

        if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
            t_eval = time.time()
            s = scores(evaluate(model, val_loader, device, amp_dtype, mode), CLASSES)
            s["eval_s"] = time.time() - t_eval
            model.train()
            if s["miou"] > best:
                best = s["miou"]
                checkpoint(run_dir / "best.pt")
            with (run_dir / "val.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, **s}) + "\n")
            print(f"val step {step}: mIoU {s['miou']:.2f} (best {best:.2f}) mF1 {s['mf1']:.2f}")
            t0, seen = time.time(), 0

        if step % cfg["ckpt_every"] == 0 or step == cfg["steps"]:
            checkpoint(last, resumable=True)

    checkpoint(run_dir / "final.pt")
    print(f"done: best val mIoU {best:.2f}, run dir {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()
