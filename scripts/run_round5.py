"""Five new train/val/test splits, one model seed each, every window score saved.

Arms: standard, robust, noise floor (standard plus an instrument-noise floor in training), and a repaired
contrastive arm with linear-probe controls. Resumable: a finished model is skipped.
Run: python scripts/run_round5.py [workers]  ->  results_r5/<arm>/split_<k>/
"""
import copy
import ctypes
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = range(5)
EXTRA_TESTS = dict(drift_inlet=[2.0], drift_node=[2.0], common_outage=[0.1, 0.3, 0.5], flatline=[1, 3])
ALL_MODS, BOTH = ["pressure", "flow", "both"], ["both"]
FULL = dict(variants=dict(modalities=ALL_MODS, methods=["supervised", "contrastive"]), fracs=[0.05, 1.0])
PROBE = dict(variants=dict(modalities=BOTH, methods=["supervised", "contrastive", "contrastive_frozen", "random_frozen"]),
             fracs=[0.05, 1.0])
FLOOR = dict(p=1.0, missing_max=0.0, gap_max_steps=0, noise_max=0.05)  # a noiseless sensor does not exist; up to 0.05 training SD
ARMS = {
    "standard": ("default.yaml", FULL, {}),
    "robust": ("robust_training.yaml", FULL, {}),
    "noise_floor": ("default.yaml", dict(variants=dict(modalities=ALL_MODS, methods=["supervised"]), fracs=[1.0]),
                    dict(corruption=FLOOR)),
    "ssl_fixed_standard": ("default.yaml", PROBE, dict(fixed=True)),
    "ssl_fixed_robust": ("robust_training.yaml", PROBE, dict(fixed=True)),
}


def make_config(arm):
    base, plan, opt = ARMS[arm]
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", base)))
    cfg["variants"].update(copy.deepcopy(plan["variants"]))
    cfg["data"]["label_fractions"] = plan["fracs"]
    cfg["evaluation"]["degradations"].update(EXTRA_TESTS)
    cfg["evaluation"]["alarm_budget_per_day"] = 0.05  # about 18 false alarms per zone-year
    cfg["evaluation"]["fill_variants"] = ["zero_nomask", "ffill_mask", "ffill_nomask"]
    if "corruption" in opt:
        cfg["training"]["corruption"] = opt["corruption"]
    if opt.get("fixed"):
        cfg["model"]["head_relu"] = False
        cfg["contrastive"]["per_view_dropout"] = True
    path = os.path.join(ROOT, "configs", f"r5_{arm}.yaml")
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    return path


def run(job):
    arm, k, path = job
    res = os.path.join("results_r5", arm, f"split_{k}")
    os.makedirs(os.path.join(ROOT, res), exist_ok=True)
    env = {**os.environ, "TORCH_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONIOENCODING": "utf-8"}
    with open(os.path.join(ROOT, res, "stdout.log"), "a") as log:
        code = subprocess.call([sys.executable, os.path.join(ROOT, "src", "run_experiment.py"), "--config", path,
                                "--results", res, "--seeds", str(k), "--split-seed", str(100 + k), "--save-scores"],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"{arm} split {k}: exit {code}", flush=True)
    return code


def main():
    if os.name == "nt":  # stop Windows sleeping while this process lives; lapses by itself on exit
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    paths = {a: make_config(a) for a in ARMS}
    jobs = [(a, k, paths[a]) for a in ARMS for k in SPLITS]
    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(run, jobs))
    print("ALL DONE" if not any(codes) else f"FAILED: {sum(c != 0 for c in codes)} of {len(codes)} jobs", flush=True)


if __name__ == "__main__":
    main()
