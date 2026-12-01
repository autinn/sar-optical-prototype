"""Frozen DINOv3 class prototypes on a Modal GPU (no training): the files the prototype configs read.

    modal run scripts/compute_prototypes.py --dataset earthmiss       # -> EARTHMISS_DIR/prototypes_web_l23.pt
    modal run scripts/compute_prototypes.py --dataset whu             # -> WHU_DIR/prototypes_web_l23.pt
    modal run scripts/compute_prototypes.py --dataset whu --hide prototypes/whu_waterrare_plain.yaml
                                                                      # -> WHU_DIR/prototypes_web_l23_waterrare.pt
    modal run scripts/compute_prototypes.py --dataset earthmiss --ckpt <volume path to final.pt>
                                                                      # SAR prototype angles of a trained model

Each prototype file gets a JSON report next to it (angles, nearest-prototype confusions); a copy is written to
results/prototypes/, where `python -m sar_optical_prototype.prototypes.criteria` reads it.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO, VOL = "/root/repo", "/vol"
EARTHMISS_DIR = os.environ.get("EARTHMISS_DIR", f"{VOL}/earthmiss")
WHU_DIR = os.environ.get("WHU_DIR", f"{VOL}/whu")

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install_from_requirements(str(ROOT / "requirements.txt"))
         .env({"EARTHMISS_DIR": EARTHMISS_DIR, "WHU_DIR": WHU_DIR})
         .add_local_dir(ROOT, REPO, ignore=[".git", "data", "runs*", "results", "**/__pycache__", "*.pyc"]))
volume = modal.Volume.from_name(os.environ.get("MODAL_VOLUME", "sar-optical-prototype"), create_if_missing=True)
app = modal.App("sar-optical-prototype-prototypes", image=image)


@app.function(gpu="L40S", volumes={VOL: volume}, cpu=4.0, memory=24576, timeout=2 * 3600,
              secrets=[modal.Secret.from_name(os.environ.get("HF_SECRET", "huggingface-secret"))])
def compute(dataset: str, hide: str = "", ckpt: str = "", limit: int = 0) -> dict:
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "EO_DATASET": dataset}
    data = WHU_DIR if dataset == "whu" else EARTHMISS_DIR
    cmd = [sys.executable, "-m", "sar_optical_prototype.prototypes.compute", "--data", data]
    if ckpt:
        out = f"/tmp/trained_{Path(ckpt).parent.parent.name}_{Path(ckpt).parent.name}.json"
        cmd += ["--ckpt", ckpt, "--out", out]
    else:
        tag = f"_{Path(hide).stem.split('_')[1]}" if hide else ""          # whu_waterrare_plain -> _waterrare
        out = f"{data}/prototypes_web_l23{tag}.pt"
        cmd += ["--out", out, "--norm", "pooled" if dataset == "whu" else "official"]
        cmd += ["--hide-config", f"configs/{hide}"] if hide else []
    cmd += ["--limit", str(limit)] if limit else []
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
    volume.commit()
    report = Path(out) if out.endswith(".json") else Path(out).with_suffix(".json")
    return {"name": f"{dataset}_{report.name}", "report": json.loads(report.read_text())}


@app.local_entrypoint()
def main(dataset: str = "earthmiss", hide: str = "", ckpt: str = "", limit: int = 0):
    res = compute.remote(dataset, hide, ckpt, limit)
    dest = ROOT / "results" / "prototypes" / res["name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res["report"], indent=1))
    print("wrote", dest)
