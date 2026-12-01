"""Run the test suite on a Modal CPU container (pytest needs no data: tests/conftest.py builds a synthetic dataset).

    modal run scripts/run_tests.py
    modal run scripts/run_tests.py --paths tests/test_models.py,tests/test_metars.py

Locally, the same is `pip install -e . && pytest -q`.
"""

import subprocess
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
REPO = "/root/repo"
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch", "torchvision", index_url="https://download.pytorch.org/whl/cpu")
         .pip_install_from_requirements(str(ROOT / "requirements.txt"))
         .add_local_dir(ROOT, REPO, ignore=[".git", "data", "runs*", "results", "**/__pycache__", "*.pyc"]))
app = modal.App("sar-optical-prototype-tests", image=image)


@app.function(cpu=8.0, memory=16384, timeout=3600)
def pytest(paths: str = "tests") -> dict:
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *paths.split(",")], cwd=REPO,
                       capture_output=True, text=True)
    return {"exit": p.returncode, "tail": (p.stdout[-8000:] + p.stderr[-2000:])}


@app.local_entrypoint()
def main(paths: str = "tests"):
    r = pytest.remote(paths)
    print(r["tail"])
    if r["exit"]:
        raise SystemExit("tests failed")
