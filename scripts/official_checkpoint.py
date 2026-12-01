"""MetaRS reproduction (paper Sec. 3.1) against the authors' code, github.com/Yi-Heng/EarthMiss at a pinned commit.

    modal run scripts/official_checkpoint.py --task released      # their Best2.pth through our code: test 31.6
    modal run scripts/official_checkpoint.py --task equivalence   # same data, logits, losses, gradients (CPU)
    modal run --detach scripts/official_checkpoint.py --task train-official --spawn
                                                                  # their train.py from scratch: test 25.2

released: downloads Best2.pth (the README's Google Drive link) to /vol/official and scores it SAR-only on test and
validation with our model, data and sliding window (sar_optical_prototype.baselines.metars.official).

equivalence: (A) tiles read from the EarthMiss zip by the official EarthM3 loader vs the same tiles from our arrays;
(B) Best2.pth in the official MetaRS and in ours, one identical batch and covariance mask, fp32 on CPU: logits, every
training loss term and every parameter gradient. Differences should be float noise (~1e-5).

train-official: the official train.py, unmodified except for the data path, as their scripts/train.sh but on one GPU
with batch 8 (their 2 GPUs x 4): seed 2333 (fixed in train.py), fp32, cuDNN off, 15,000 iterations, AdamW 1e-4, poly.
The released checkpoint is reported at step 13,240 and this run's checkpoints are kept every 5 epochs; the final one
(step 15,000) and each saved checkpoint are scored with our code, as for Best2.pth. Takes ~4 h on an L40S.

Needs the EarthMiss zip in /vol/raw (scripts/prepare_data.py --source zenodo) and the converted arrays.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO, OFF, VOL = "/root/repo", "/root/official", "/vol"
EARTHMISS_DIR = os.environ.get("EARTHMISS_DIR", f"{VOL}/earthmiss")
ZIP = f"{VOL}/raw/EarthMiss.zip"
OFFICIAL_REPO, OFFICIAL_COMMIT = "https://github.com/Yi-Heng/EarthMiss.git", "edcd0374aa45510dca37268abf0b4d1fe085ae74"
BEST2_DRIVE_ID = "1NS9_Dj-cM7JFMC3KGhkQFRAiqXLPOAky"
BEST2 = f"{VOL}/official/Best2.pth"
# the flags of R0, the run behind the paper's 25.2 (its stdout.log), on top of the official scripts/train.sh
OFFICIAL_FLAGS = ["train.eval_interval_epoch", "20", "train.save_ckpt_interval_epoch", "5",
                  "data.train.params.batch_size", "8", "data.train.params.CV.cur_k", "-1",
                  "data.test.params.CV.cur_k", "-1", "train.num_iters", "15000",
                  "learning_rate.params.max_iters", "15000", "learning_rate.params.base_lr", "1e-4",
                  "data.test.params.batch_size", "8"]


def official_image(gpu):
    """Python 3.10, torch 2.4.1 and ever-beta 0.5.3 (the release current when Best2.pth was made; 0.6 removed the
    trainer API train.py uses), the official repository at OFFICIAL_COMMIT, and this repository."""
    index = "https://download.pytorch.org/whl/cu121" if gpu else "https://download.pytorch.org/whl/cpu"
    return (modal.Image.debian_slim(python_version="3.10").apt_install("git")
            .pip_install("torch==2.4.1", "torchvision==0.19.1", index_url=index)
            .pip_install("numpy<2", "albumentations==1.3.1", "scikit-image", "tifffile", "imagecodecs",
                         "opencv-python-headless==4.8.1.78", "kmeans1d==0.5.0", "segmentation_models_pytorch==0.3.3",
                         "prettytable", "pillow", "tensorboard", "tensorboardX", "matplotlib", "tqdm", "pandas",
                         "einops", "pyyaml", "scipy", "requests", "gdown==5.2.0")
            .run_commands("pip install --no-deps git+https://github.com/Z-Zheng/ever.git@v0.5.3 "
                          "git+https://github.com/Z-Zheng/SimpleCV.git",
                          f"git clone {OFFICIAL_REPO} {OFF} && git -C {OFF} checkout {OFFICIAL_COMMIT}")
            .env({"EARTHMISS_DIR": EARTHMISS_DIR})
            .add_local_dir(ROOT, REPO, ignore=[".git", "data", "runs*", "results", "**/__pycache__", "*.pyc"]))


volume = modal.Volume.from_name(os.environ.get("MODAL_VOLUME", "sar-optical-prototype"), create_if_missing=True)
app = modal.App("sar-optical-prototype-official")


def score(ckpt, split, out):
    cmd = [sys.executable, "-m", "sar_optical_prototype.baselines.metars.official", "--ckpt", str(ckpt),
           "--data-root", EARTHMISS_DIR, "--split", split, "--out", str(out)]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, check=True, env={**os.environ, "PYTHONUNBUFFERED": "1", "EO_DATASET": "earthmiss"})
    return json.loads(Path(out).read_text())


@app.function(image=official_image(gpu=True), gpu="L4", volumes={VOL: volume}, cpu=4.0, memory=16384, timeout=3600)
def released() -> dict:
    import gdown
    if not Path(BEST2).exists():
        Path(BEST2).parent.mkdir(parents=True, exist_ok=True)
        gdown.download(id=BEST2_DRIVE_ID, output=BEST2, quiet=False)
        volume.commit()
    return {s: {k: v for k, v in score(BEST2, s, f"/tmp/{s}.json").items() if k != "confusion"} for s in ("test", "val")}


@app.function(image=official_image(gpu=True), gpu="L40S", volumes={VOL: volume}, cpu=8.0, memory=65536,
              timeout=10 * 3600)
def train_official(score_all: bool = False) -> dict:
    import zipfile
    sys.path.insert(0, REPO)
    from sar_optical_prototype.data.earthmiss import build_index
    # the official loader wants <root>/<city>/{images/SAR, images/RGB, masks}/<tile> with equal counts per folder; the
    # zip holds a few extra optical tiles (Hakodate, PortHedland), so link only the tiles that have all three
    zf = zipfile.ZipFile(ZIP)
    raw, tree = Path("/tmp/EarthMiss_raw"), Path("/tmp/EarthM3")
    zf.extractall(raw)
    for split, tiles in build_index([n for n in zf.namelist() if n.endswith(".tif")]).items():
        for city, tile in tiles:
            for sub in ("images/SAR", "images/RGB", "masks"):
                dst = tree / city / sub / tile
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(raw / "EarthMiss" / city / sub / tile)
    meta = Path(OFF) / "configs" / "metadata" / "EarthMiss.py"
    meta.write_text(meta.read_text().replace('root_path = "/data/yhzhou23/data/EarthM3/"', f'root_path = "{tree}/"'))
    model_dir = Path(f"{VOL}/official/train_official_seed2333")
    model_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "torch.distributed.launch", "--nproc_per_node=1", "--master_port", "1245", "--use_env",
           "train.py", "--config_path=baseline.MetaRS", f"--model_dir={model_dir}", "--trainer=th_ddp", *OFFICIAL_FLAGS]
    print("$", " ".join(cmd), flush=True)
    with (model_dir / "stdout.log").open("w") as log:
        subprocess.run(cmd, cwd=OFF, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "PYTHONPATH": OFF, "PYTHONUNBUFFERED": "1"})
    volume.commit()
    ckpts = sorted(model_dir.glob("checkpoint-*.pth"), key=lambda p: int(p.stem.split("-")[1]))
    picked = ckpts if score_all else [p for p in ckpts if p.stem == "checkpoint-15000"]
    scores = {p.stem: score(p, "test", model_dir / f"test_{p.stem}.json")["miou"] for p in picked}
    volume.commit()
    return {"model_dir": str(model_dir), "test_miou": scores}


@app.function(image=official_image(gpu=False), volumes={VOL: volume}, cpu=8.0, memory=32768, timeout=3600)
def equivalence(n_crop: int = 512) -> dict:
    import copy
    import zipfile

    import numpy as np
    import torch

    torch.set_num_threads(8)
    torch.Tensor.cuda = lambda self, *a, **k: self                       # the official code calls .cuda() everywhere
    torch.cuda.max_memory_allocated = lambda *a, **k: 0
    sys.path[:0] = [OFF, REPO]
    os.chdir(REPO)
    out = {}

    # ------------------------------------------------------------------ (A) data
    from configs.base.EarthMiss import data as off_data
    from data.EarthMiss import EarthM3
    from sar_optical_prototype.data.tiles import Tiles
    zf = zipfile.ZipFile(ZIP)
    prefix = zf.namelist()[0].split("/")[0] + "/"
    index = json.loads((Path(EARTHMISS_DIR) / "index.json").read_text())
    picks = {}                                                          # (split, city) -> tiles (3 for Rotterdam)
    for split in ("train", "test"):
        seen = {}
        for row, (city, f) in enumerate(index[split]):
            if len(seen.setdefault(city, [])) < (3 if city == "Netherlands-Rotterdam" else 1):
                seen[city].append((row, f))
        for city, rows in seen.items():
            picks[(split, city)] = rows
    tmp = Path("/tmp/em")
    for (split, city), rows in picks.items():
        for _, f in rows:
            for sub in ("images/SAR", "images/RGB", "masks"):
                dst = tmp / city / sub / f
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(zf.read(f"{prefix}{city}/{sub}/{f}"))
    tf = off_data["test"]["params"]["transforms"]
    ours = {(s, rot): Tiles(EARTHMISS_DIR, s, "official", rgb_norm="official", rotterdam_rgb=rot)
            for s in ("train", "test") for rot in ("stretched", "raw")}
    data_rows = []
    for (split, city), rows in picks.items():
        ds = EarthM3([str(tmp / city / "images")], [str(tmp / city / "masks")], tf, ("SAR", "RGB"))
        for i, (row, f) in enumerate(sorted(rows, key=lambda r: r[1])):
            img, gt = ds[i]
            assert gt["fname"] == f, (gt["fname"], f)
            off_sar, off_rgb, off_mask = img[:1].numpy(), img[1:].numpy(), gt["cls"].numpy().astype(np.int64)
            rec = {"split": split, "city": city, "tile": f}
            for rot in ("stretched", "raw"):
                t = ours[(split, rot)]
                rec[f"rgb_maxabs_{rot}"] = float(np.abs(t.rgb_input(t.rgb[row], row) - off_rgb).max())
            t = ours[(split, "stretched")]
            our_mask = np.asarray(t.mask[row]).astype(np.int64)
            our_mask[our_mask == 255] = -1
            rec["sar_maxabs"] = float(np.abs(t.input(np.asarray(t.sar[row]), row) - off_sar).max())
            rec["mask_agree"] = float((our_mask == off_mask).mean())
            data_rows.append(rec)
            print("data", json.dumps(rec), flush=True)
    out["data"] = data_rows

    # ------------------------------------------------------------------ (B) model
    from ever.core.builder import make_model
    from configs.baseline.MetaRS import config as off_config
    import module.baseline.MetaRS  # noqa: F401  (registers MetaRS)
    from sar_optical_prototype.baselines.metars.covariance import official_mask
    from sar_optical_prototype.baselines.metars.losses import mmr_losses, mse_loss
    from sar_optical_prototype.baselines.metars.official import remap
    from sar_optical_prototype.losses import ce_loss
    from sar_optical_prototype.models.segmenter import build_model
    from sar_optical_prototype.utils import load_config

    ck = torch.load(BEST2, map_location="cpu", weights_only=False)
    off_state = {k.removeprefix("module."): v for k, v in ck["model"].items()}
    mcfg = copy.deepcopy(off_config["model"])
    mcfg["params"]["encoder"]["pretrained"] = False

    def fresh():
        om = make_model(copy.deepcopy(mcfg))
        om.load_state_dict(off_state, strict=True)
        cfg = load_config(["configs/baselines/em_metars.yaml"])
        um = build_model({**cfg, "pretrained": False}, 1)
        um.load_state_dict(remap(ck["model"]), strict=True)
        return om, um, cfg

    om, um, cfg = fresh()
    pnames = [n for n, _ in om.named_parameters()]
    tagged = remap({n: torch.tensor(float(i)) for i, n in enumerate(pnames)})
    name_map = {pnames[int(v)]: k for k, v in tagged.items()}

    t = ours[("train", "raw")]
    rows = [r for r, c in zip(t.rows, t.cities) if c != "Netherlands-Rotterdam"][:2]
    sar = torch.from_numpy(np.stack([t.input(np.asarray(t.sar[r, :n_crop, :n_crop]), r) for r in rows]))
    rgb = torch.from_numpy(np.stack([t.rgb_input(t.rgb[r, :n_crop, :n_crop], r) for r in rows]))
    mask255 = torch.from_numpy(np.stack([np.asarray(t.mask[r, :n_crop, :n_crop]) for r in rows])).long()
    mask_m1 = mask255.clone()
    mask_m1[mask_m1 == 255] = -1
    g = np.random.default_rng(0)                                        # identical covariance masks in both models
    masks = []
    for layer in om.cov_matrix_layer:
        v = g.random((layer.dim, layer.dim))
        masks.append(official_mask(v + v.T, 10)[0])

    def cmp(a, b):
        a, b = a.detach().double(), b.detach().double()
        return {"maxabs": float((a - b).abs().max()), "rel": float((a - b).norm() / (a.norm() + 1e-30))}

    res = {}
    om.eval()
    um.eval()
    with torch.no_grad():
        o = um(sar, rgb)
        res["eval_sar_prob"] = cmp(om(torch.cat([sar, rgb], 1)), o["sar"].softmax(1))
        res["eval_sar_logits_test_path"] = cmp(om.test(sar), o["sar"])
    om, um, cfg = fresh()
    for layer, m in zip(om.cov_matrix_layer, masks):
        layer.mask_matrix = m.clone()
        layer.num_sensitive = m.sum()
    om.train()
    um.train()
    om.global_step.fill_(2000)                                          # > begin_mmr_iter: alignment losses active
    ld = om(torch.cat([sar, rgb], 1), {"cls": mask_m1})
    off_terms = {k: v.reshape(()) for k, v in ld.items() if k != "mem"}
    o = um(sar, rgb)
    feats = um.transfer_features(o)
    our_terms = {"sarce_loss": ce_loss(o["sar"], mask255), "rgbce_loss": ce_loss(o["rgb"], mask255),
                 "fusece_loss": ce_loss(o["fuse"], mask255),
                 "mmr_loss": mmr_losses(o["whitened"]["sar"], o["whitened"]["rgb"], masks),
                 "mse_loss": cfg["alpha"] * mse_loss(feats["sar"], feats["rgb"], cfg["mse_stages"])}
    res["loss_terms"] = {k: {"official": float(off_terms[k]), "ours": float(our_terms[k])} for k in off_terms}
    sum(off_terms.values()).backward()
    sum(our_terms.values()).backward()
    up = dict(um.named_parameters())
    grads = [{"official": n, "ours": name_map[n], **cmp(p.grad, up[name_map[n]].grad)}
             for n, p in om.named_parameters()
             if name_map.get(n) in up and p.grad is not None and up[name_map[n]].grad is not None]
    res["grad_n"] = len(grads)
    res["grad_rel_median"] = float(np.median([r["rel"] for r in grads]))
    res["grad_worst"] = sorted(grads, key=lambda r: -r["rel"])[:10]
    out["model"] = res
    return out


@app.local_entrypoint()
def main(task: str = "released", spawn: bool = False, score_all: bool = False):
    dest = ROOT / "results" / "official"
    dest.mkdir(parents=True, exist_ok=True)
    if task == "train-official" and spawn:
        print("spawned", train_official.spawn(score_all).object_id, "- results land in /vol/official")
        return
    fn = {"released": released, "equivalence": equivalence}.get(task)
    if task == "train-official":
        res = train_official.remote(score_all)
    elif fn is None:
        raise SystemExit("task: released | equivalence | train-official")
    else:
        res = fn.remote()
    (dest / f"{task}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res if task != "equivalence" else res["model"], indent=1)[:3000])
