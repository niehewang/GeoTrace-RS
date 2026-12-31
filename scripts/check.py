"""Run portable checks with no external assets. Native kernels are optional."""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(root / k) for k in (".", "src", "tools")),
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, "-B", *args], cwd=root, env=env, check=True)


if __name__ == "__main__":
    run("scripts/release_audit.py")
    run("demo.py")
    run("-m", "unittest", "discover", "-s", "tests")
    for name in ("counterfactual", "audit_hagen", "align_guard"):
        run("tools/" + name + ".py", "--self-test")
