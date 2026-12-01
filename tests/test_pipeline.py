"""End to end on the synthetic data: every paper config trains for a few steps and is evaluated, and the post-hoc
tools (distillation targets, logit adjustment, prototype angles, farmland analysis) run on the result."""

import json

import numpy as np
import pytest
import yaml

from sar_optical_prototype import analysis, distill, evaluate, logit_adjust, train
from sar_optical_prototype.prototypes import compute
from sar_optical_prototype.utils import ROOT
from tests.conftest import tiny

EM_CONFIGS = sorted(p for p in (ROOT / "configs").glob("*/em_*.yaml"))


def run(tmp_path, data_root, config, **extra):
    """Train `config` made CPU-sized; returns the run directory."""
    from sar_optical_prototype.utils import load_config
    cfg = tiny(load_config([config]), data_root, **extra)
    path = tmp_path / f"{config.stem}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return train.main(["--config", str(path), "--out", str(tmp_path / "runs"), "--device", "cpu"])


@pytest.fixture(scope="module")
def prototypes_file(data_root, tmp_path_factory):
    compute.run(data_root, data_root / "prototypes_web_l23.pt", model="tiny", device="cpu", batch_size=1, workers=0)
    return data_root / "prototypes_web_l23.pt"


@pytest.fixture(scope="module")
def soft_labels(data_root, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("teacher")
    teacher = run(tmp, data_root, ROOT / "configs/finetune/em_web_optical.yaml")
    distill.generate(data_root, teacher / "final.pt", data_root / "train_soft_optical.npy", device="cpu", workers=0)
    return data_root / "train_soft_optical.npy"


@pytest.mark.parametrize("config", EM_CONFIGS, ids=[f"{p.parent.name}/{p.stem}" for p in EM_CONFIGS])
def test_config_trains_and_evaluates(tmp_path, data_root, prototypes_file, soft_labels, config):
    d = run(tmp_path, data_root, config)
    rows = [json.loads(line) for line in (d / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(np.isfinite(r["loss"]) for r in rows)
    cfg = json.loads((d / "config.json").read_text())
    assert (d / "masks.pt").exists() == cfg["mmr"]
    if cfg["proto_weight"]:
        assert rows[-1]["proto"] > 0
    if cfg["kd_weight"]:
        assert rows[-1]["kd"] > 0
    r = evaluate.main(["--run", str(d), "--split", "test", "--final", "--device", "cpu", "--save-preds"])
    assert 0 <= r["miou"] <= 100 and (d / "test_preds.npy").exists()


def test_post_hoc_tools(tmp_path, data_root, prototypes_file):
    plain = run(tmp_path, data_root, ROOT / "configs/finetune/em_web_lora.yaml")
    proto = run(tmp_path, data_root, ROOT / "configs/prototypes/em_optical.yaml")
    for d in (plain, proto):
        evaluate.main(["--run", str(d), "--split", "test", "--final", "--device", "cpu", "--save-preds"])
    la = logit_adjust.run(plain / "final.pt", tmp_path / "la.json", device="cpu")
    ev = json.loads((plain / "test_metrics.json").read_text())
    assert abs(la["none"]["test"]["miou"] - ev["miou"]) < 5              # rule "none" ~ the evaluation (fp16 logits)
    trained = compute.run_trained(data_root, proto / "final.pt", tmp_path / "t.json", device="cpu", workers=0)
    assert trained["min_angle_sar"] > 0
    out = tmp_path / "farmland.json"
    analysis.main(["--data", str(data_root), "--plain", str(plain), "--proto", str(proto), "--out", str(out)])
    res = json.loads(out.read_text())
    assert abs(sum(res["agricultural_row_pct"]["mean"]["plain"].values()) - 100) < 0.1
    assert res["tiles_ge_15pct_farmland"] == 0                          # synthetic tiles are ~11% class 6
