"""Config loading, device choice, seeding and the git commit recorded with every run."""

import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(paths, overrides=()):
    """Merge YAML files left to right (a `base:` key pulls in another file first), then KEY=VALUE overrides."""
    cfg = {}
    for p in paths:
        layer = yaml.safe_load(Path(p).read_text()) or {}
        base = layer.pop("base", None)
        if base:
            cfg.update(load_config([Path(p).parent / base]))
        cfg.update(layer)
    for item in overrides:
        key, _, value = item.partition("=")
        if key not in cfg:
            raise KeyError(f"--set {key}: not a config key")
        cfg[key] = yaml.safe_load(value)
    return cfg


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_commit():
    """HEAD of the repository, or the GIT_COMMIT environment variable for code shipped without .git."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("GIT_COMMIT")


def forever(loader):
    while True:
        yield from loader


def resolve(path, base=ROOT):
    """`path` as given if absolute, else under `base`."""
    path = Path(path)
    return path if path.is_absolute() else Path(base) / path
