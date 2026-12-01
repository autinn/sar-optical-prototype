"""Train one config on a Modal GPU, then score final.pt on test (the number the paper reports).

    modal run --detach scripts/train.py --config finetune/em_web_lora.yaml --seed 0
    modal run scripts/train.py --config prototypes/em_optical.yaml --steps 50 --smoke     # a few-minute check

Data come from the Modal volume prepared by scripts/prepare_data.py; WHU configs (whu_*) read the WHU arrays and set
EO_DATASET=whu. The run lands in <volume>/runs/<name>/seed<k>, and its test metrics are also written locally to
results/<dataset>/<name>_s<seed>.json. With RUNS_REPO set (a Hugging Face model repo), final.pt and the logs are
uploaded there too. Environment: MODAL_VOLUME (default sar-optical-prototype), EARTHMISS_DIR / WHU_DIR (data paths on
the volume, default /vol/earthmiss and /vol/whu), HF_SECRET (a Modal secret holding HF_TOKEN, for the gated DINOv3).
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

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install_from_requirements(str(ROOT / "requirements.txt"))
         .env({"EARTHMISS_DIR": EARTHMISS_DIR, "WHU_DIR": WHU_DIR, "RUNS_REPO": RUNS_REPO})
         .add_local_dir(ROOT, REPO, ignore=[".git", "data", "runs*", "results", "**/__pycache__", "*.pyc"]))
volume = modal.Volume.from_name(os.environ.get("MODAL_VOLUME", "sar-optical-prototype"), create_if_missing=True)
app = modal.App("sar-optical-prototype-train", image=image)


def hf_env():
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    token = next((env[k] for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if env.get(k)), None)
    if token:
        env["HF_TOKEN"] = env["HUGGING_FACE_HUB_TOKEN"] = token
    return env, token


@app.function(gpu="L40S", volumes={VOL: volume}, cpu=6.0, memory=32768, timeout=3 * 3600,
              secrets=[modal.Secret.from_name(os.environ.get("HF_SECRET", "huggingface-secret"))])
def train(config: str, seed: int, steps: int = 0, smoke: bool = False) -> dict:
    env, token = hf_env()
    whu = Path(config).name.startswith("whu_")
    env["EO_DATASET"] = "whu" if whu else "earthmiss"
    data = WHU_DIR if whu else EARTHMISS_DIR
    out = f"{VOL}/runs_smoke" if smoke else f"{VOL}/runs"
    sets = [f"data_root={data}"]
    if steps:
        sets += [f"steps={steps}", f"eval_every={steps}", f"ckpt_every={steps}", "val_limit=4"]
    if smoke:   # reach the MetaRS covariance-mask pass inside the smoke
        sets += [f"meta_start_step={max(steps // 2, 1)}", "mask_tiles=8"]
    cmd = [sys.executable, "-m", "sar_optical_prototype.train", "--config", f"configs/{config}", "--seed", str(seed),
           "--out", out, "--set", *sets]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
    volume.commit()
    sys.path.insert(0, REPO)
    from sar_optical_prototype.utils import load_config
    name = load_config([f"{REPO}/configs/{config}"])["name"]
    run_dir = Path(out) / name / f"seed{seed}"
    cmd = [sys.executable, "-m", "sar_optical_prototype.evaluate", "--run", str(run_dir), "--ckpt", "final.pt",
           "--split", "test", "--final", "--data-root", data] + (["--limit", "4"] if smoke else [])
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO, env=env, check=True)
    volume.commit()
    if RUNS_REPO and token and not smoke:
        from huggingface_hub import HfApi
        HfApi(token=token).upload_folder(
            folder_path=str(run_dir), repo_id=RUNS_REPO, path_in_repo=f"{name}/seed{seed}",
            allow_patterns=["final.pt", "config.json", "log.jsonl", "val.jsonl", "test_metrics.json"])
    return {"name": name, "dataset": env["EO_DATASET"],
            "metrics": json.loads((run_dir / "test_metrics.json").read_text())}


@app.local_entrypoint()
def main(config: str, seed: int = 0, steps: int = 0, smoke: bool = False, spawn: bool = False):
    if spawn:   # with `modal run --detach`: runs on Modal alone, so closing the laptop does not cancel it
        print("spawned", train.spawn(config, seed, steps, smoke).object_id)
        return
    res = train.remote(config, seed, steps, smoke)
    if smoke:
        print("smoke test mIoU (4 tiles)", res["metrics"]["miou"])
        return
    dest = ROOT / "results" / res["dataset"] / f"{res['name']}_s{seed}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res["metrics"], indent=1))
    print("wrote", dest, "test mIoU", round(res["metrics"]["miou"], 2))
