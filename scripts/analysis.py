"""The post-hoc analyses of Sec. 3.2 on finished runs (Modal GPU; no training).

    modal run scripts/analysis.py --task farmland
        # test predictions of the plain and prototype runs (seeds 0-2) and the ResNet-50 (seed 1), then
        # results/farmland/analysis.json (Agricultural confusion row, per-tile gains) and figures/fig3_maps.pdf
    modal run scripts/analysis.py --task logit-adjust --runs metars_r1_vit_web:0,metars_whu_r1_vit_web_waterrare:0
        # results/logit_adjust/<run>_s<seed>.json

Checkpoints are read from <volume>/runs/<name>/seed<k>/final.pt (scripts/train.py) or, if absent, downloaded from the
Hugging Face repo RUNS_REPO. Names starting with metars_whu_ are scored on WHU-OPT-SAR.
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
RUNS_REPO = os.environ.get("RUNS_REPO", "")
PLAIN, PROTO, RESNET = "metars_r1_vit_web", "metars_r1_vit_web_proto_nce", "metars_r1_baseline"

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install_from_requirements(str(ROOT / "requirements.txt"))
         .env({"EARTHMISS_DIR": EARTHMISS_DIR, "WHU_DIR": WHU_DIR, "RUNS_REPO": RUNS_REPO})
         .add_local_dir(ROOT, REPO, ignore=[".git", "data", "runs*", "results", "**/__pycache__", "*.pyc"]))
volume = modal.Volume.from_name(os.environ.get("MODAL_VOLUME", "sar-optical-prototype"), create_if_missing=True)
app = modal.App("sar-optical-prototype-analysis", image=image)
SECRETS = [modal.Secret.from_name(os.environ.get("HF_SECRET", "huggingface-secret"))]


def env_for(name):
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "EO_DATASET": "whu" if name.startswith("metars_whu_") else "earthmiss"}
    token = next((env[k] for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if env.get(k)), None)
    if token:
        env["HF_TOKEN"] = env["HUGGING_FACE_HUB_TOKEN"] = token
    return env


def run_dir(name, seed):
    """A local run directory holding final.pt: the volume's copy, else a download from RUNS_REPO."""
    on_volume = Path(f"{VOL}/runs/{name}/seed{seed}")
    if (on_volume / "final.pt").exists():
        return on_volume
    if not RUNS_REPO:
        raise FileNotFoundError(f"{on_volume}/final.pt missing and RUNS_REPO not set")
    from huggingface_hub import hf_hub_download
    hf_hub_download(RUNS_REPO, f"{name}/seed{seed}/final.pt", local_dir="/tmp/runs", token=os.environ.get("HF_TOKEN"))
    return Path(f"/tmp/runs/{name}/seed{seed}")


def sh(cmd, env):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)


@app.function(gpu="L40S", volumes={VOL: volume}, cpu=6.0, memory=32768, timeout=3 * 3600, secrets=SECRETS)
def farmland() -> dict:
    env = env_for(PLAIN)
    dirs = {}
    for name, seeds in ((PLAIN, (0, 1, 2)), (PROTO, (0, 1, 2)), (RESNET, (1,))):
        for s in seeds:
            d = run_dir(name, s)
            sh([sys.executable, "-m", "sar_optical_prototype.evaluate", "--run", str(d), "--ckpt", "final.pt",
                "--split", "test", "--final", "--save-preds", "--data-root", EARTHMISS_DIR], env)
            dirs[(name, s)] = str(d)
    out = "/tmp/farmland.json"
    sh([sys.executable, "-m", "sar_optical_prototype.analysis", "--data", EARTHMISS_DIR, "--out", out,
        "--plain", *[dirs[(PLAIN, s)] for s in (0, 1, 2)], "--proto", *[dirs[(PROTO, s)] for s in (0, 1, 2)]], env)
    sh([sys.executable, "figures/fig3_maps.py", "--data", EARTHMISS_DIR, "--analysis", out, "--resnet",
        dirs[(RESNET, 1)], "--plain", dirs[(PLAIN, 0)], "--proto", dirs[(PROTO, 0)], "--out", "/tmp/fig3_maps.pdf"], env)
    return {"analysis": json.loads(Path(out).read_text()), "fig": Path("/tmp/fig3_maps.pdf").read_bytes()}


@app.function(gpu="L40S", volumes={VOL: volume}, cpu=6.0, memory=65536, timeout=2 * 3600, secrets=SECRETS)
def logit_adjust(name: str, seed: int) -> dict:
    env = env_for(name)
    data = WHU_DIR if name.startswith("metars_whu_") else EARTHMISS_DIR
    out = f"/tmp/{name}_s{seed}.json"
    sh([sys.executable, "-m", "sar_optical_prototype.logit_adjust", "--ckpt", str(run_dir(name, seed) / "final.pt"),
        "--data-root", data, "--out", out], env)
    return json.loads(Path(out).read_text())


@app.local_entrypoint()
def main(task: str = "farmland", runs: str = ""):
    if task == "farmland":
        res = farmland.remote()
        (ROOT / "figures" / "fig3_maps.pdf").write_bytes(res["fig"])
        (ROOT / "results" / "farmland" / "analysis.json").write_text(json.dumps(res["analysis"], indent=1))
        a = res["analysis"]
        print(f"Agricultural -> Barren (plain, mean of seeds): {a['agricultural_row_pct']['mean']['plain']['Barren']}%; "
              f"prototypes raise farmland IoU in {a['tiles_gain_positive']} of {a['tiles_ge_15pct_farmland']} tiles")
        return
    if task != "logit-adjust":
        raise SystemExit("task: farmland | logit-adjust")
    jobs = [(r.split(":")[0], int(r.split(":")[1])) for r in runs.split(",") if r]
    dest = ROOT / "results" / "logit_adjust"
    dest.mkdir(parents=True, exist_ok=True)
    for (name, seed), rep in zip(jobs, logit_adjust.starmap(jobs)):
        (dest / f"{name}_s{seed}.json").write_text(json.dumps(rep, indent=1))
        print(f"{name} s{seed}: tau {rep['tau']:.1f}, test mIoU {rep['none']['test']['miou']:.2f} -> "
              f"{rep['logit_adjust']['test']['miou']:.2f}")
