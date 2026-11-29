"""Round 10: robust training plus drift and frozen sensors, on the same five splits and seeds as round 5.

Answers the limitation "drift and frozen sensors were never used in training": the fused supervised detector
(100% labels) is retrained with the round-5 robust corruption plus a bias of up to 2 SD on one channel and, in half
of the corrupted windows, one channel frozen from a random step. Everything else (config, splits, seeds, tests,
saved scores) matches results_r5/robust, so the two can be compared split by split.
Run: python scripts/run_round10.py [workers]  ->  results_r10/robust_drift_frozen/split_<k>/
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARM = "robust_drift_frozen"


def make_config():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "r5_robust.yaml")))  # the exact round-5 robust config
    cfg["variants"].update(modalities=["both"], methods=["supervised"])
    cfg["data"]["label_fractions"] = [1.0]
    cfg["training"]["corruption"].update(drift_max=2.0, freeze_p=0.5)
    path = os.path.join(ROOT, "configs", f"r10_{ARM}.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    return path


def run(job):
    k, path = job
    res = os.path.join("results_r10", ARM, f"split_{k}")
    os.makedirs(os.path.join(ROOT, res), exist_ok=True)
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    with open(os.path.join(ROOT, res, "stdout.log"), "a") as log:
        code = subprocess.call([sys.executable, os.path.join(ROOT, "src", "run_experiment.py"), "--config", path,
                                "--results", res, "--seeds", str(k), "--split-seed", str(100 + k), "--save-scores"],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"{ARM} split {k}: exit {code}", flush=True)
    return code


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    path = make_config()
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(run, [(k, path) for k in range(5)]))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)} of 5 jobs", flush=True)
