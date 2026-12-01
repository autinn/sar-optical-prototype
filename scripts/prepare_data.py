"""Put both datasets on the Modal volume, in the layout every other script reads (Modal CPU only).

    modal run scripts/prepare_data.py --dataset earthmiss --source hub      # converted arrays from the HF Hub (~30 GB)
    modal run scripts/prepare_data.py --dataset earthmiss --source zenodo   # or: the 20 GB zip, converted here
    modal run scripts/prepare_data.py --dataset whu                         # WHU-OPT-SAR: download, split, convert

EarthMiss lands in EARTHMISS_DIR (default /vol/earthmiss), WHU-OPT-SAR in WHU_DIR (default /vol/whu); the EarthMiss
zip is kept in /vol/raw for the official-code check (scripts/official_checkpoint.py). The WHU step also prints the
scene choices of the two label-scarcity settings, which must equal those in configs/prototypes/whu_{scenes10,waterrare}_*.
"""

import json
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO, VOL = "/root/repo", "/vol"
EARTHMISS_DIR = os.environ.get("EARTHMISS_DIR", f"{VOL}/earthmiss")
WHU_DIR = os.environ.get("WHU_DIR", f"{VOL}/whu")

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install_from_requirements(str(ROOT / "requirements.txt"))
         .env({"EARTHMISS_DIR": EARTHMISS_DIR, "WHU_DIR": WHU_DIR})
         .add_local_dir(ROOT, REPO, ignore=[".git", "data", "runs*", "results", "**/__pycache__", "*.pyc"]))
volume = modal.Volume.from_name(os.environ.get("MODAL_VOLUME", "sar-optical-prototype"), create_if_missing=True)
app = modal.App("sar-optical-prototype-data", image=image)


@app.function(volumes={VOL: volume}, cpu=2.0, memory=8192, timeout=6 * 3600)
def earthmiss(source: str) -> dict:
    sys.path.insert(0, REPO)
    from sar_optical_prototype.data import earthmiss as em
    if source == "hub":
        em.fetch_processed(EARTHMISS_DIR)
    elif source == "zenodo":
        zip_path = em.download_zip(f"{VOL}/raw")
        volume.commit()
        em.convert(zip_path, EARTHMISS_DIR)
    else:
        raise ValueError(f"source {source!r}; use hub or zenodo")
    volume.commit()
    index = json.loads((Path(EARTHMISS_DIR) / "index.json").read_text())
    return {"tiles": {s: len(t) for s, t in index.items()}}


@app.function(volumes={VOL: volume}, cpu=4.0, memory=16384, timeout=4 * 3600)
def whu() -> dict:
    sys.path.insert(0, REPO)
    os.environ["EO_DATASET"] = "whu"
    from sar_optical_prototype.data import whu as w
    raw = "/tmp/whu_raw"
    w.download(raw)
    counts = w.convert(raw, WHU_DIR)
    volume.commit()
    scene_counts = w.scene_counts(WHU_DIR)
    return {"tiles": counts, "scenes10": w.scene_subset(scene_counts, 0.1),
            "water_rare_keep": w.rare_class_scenes(scene_counts)}


@app.local_entrypoint()
def main(dataset: str = "earthmiss", source: str = "hub"):
    res = earthmiss.remote(source) if dataset == "earthmiss" else whu.remote()
    print(json.dumps(res, indent=1))
