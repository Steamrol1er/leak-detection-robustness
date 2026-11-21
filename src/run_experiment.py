"""Run the full grid: seeds x modalities x label fractions x methods, each tested on every degradation.

Results are appended row by row to results/raw_results.csv, so an interrupted run
can be restarted and will skip what is already done.
"""
import argparse
import copy
import csv
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import degradations as D  # noqa: E402
from data import (Normaliser, build_set, channel_groups, labelled_subset,  # noqa: E402
                  load_scenarios, scenario_windows, split_scenarios)
from metrics import event_metrics, window_metrics  # noqa: E402
from train import (choose_threshold, predict_proba, pretrain_contrastive,  # noqa: E402
                   threshold_for_alarm_budget, train_detector)

FIELDS = ["seed", "modality", "label_fraction", "method", "degradation", "level", "threshold",
          "val_f1_clean", "precision", "recall", "f1", "auprc",
          "event_recall", "median_delay_h", "false_alarms_per_day", "n_labelled_scenarios"]


def keep_for(modality, groups):
    return groups["pressure"] + groups["flow"] if modality == "both" else groups[modality]


MISSING_TYPES = ("random_missing", "block_gaps", "common_outage")
VAL_DAMAGE = [("gaussian_noise", 0.25), ("gaussian_noise", 0.5), ("random_missing", 0.1), ("random_missing", 0.3),
              ("block_gaps", 0.1), ("block_gaps", 0.3)]  # the damage a utility could rehearse on validation data


def prepare(x, m, variant):
    """How missing readings reach the model. Values are filled here, so scenario_windows must not re-zero them."""
    fill, show = variant.split("_")
    x = D.causal_ffill(x, m) if fill == "ffill" else np.where(m > 0, x, 0.0)
    return x.astype(np.float32), (m if show == "mask" else np.ones_like(m)).astype(np.float32)


def evaluate(model, test, norm, groups, keep, thr, cfg, store=None):
    stride = cfg["data"]["eval_stride"]
    step_h = cfg["generation"]["step_minutes"] / 60
    k = cfg["evaluation"]["alarm_consecutive"]
    prefilled = {**cfg, "evaluation": {**cfg["evaluation"], "missing_fill": "done"}}
    rows = []
    for name, level in D.conditions(cfg):
        variants = cfg["evaluation"].get("fill_variants", []) if name in MISSING_TYPES else []
        for variant in [None] + list(variants):
            ps, ys, per = [], [], []
            for s in test:
                x, m = D.apply(norm.scenario(s), name, level, s.index, groups, cfg)
                if variant:
                    x, m = prepare(x, m, variant)
                xw, yw, ends = scenario_windows(s, norm, prefilled if variant else cfg, stride, keep,
                                                x_override=x, mask_override=m)
                p = predict_proba(model, xw)
                ps.append(p); ys.append(yw); per.append((p, ends, s.onset, stride))
            wm = window_metrics(np.concatenate(ps), np.concatenate(ys), thr)
            em = event_metrics(per, thr, k, step_h)
            label = name + ("+" + variant if variant else "")
            rows.append(dict(degradation=label, level=level, **wm, **em))
            if store is not None:
                store[f"{label}:{level}"] = (np.stack(ps) * 65535).round().astype(np.uint16)
    return rows


def damaged_thresholds(model, val, norm, groups, keep, cfg):
    """Thresholds chosen on validation data that carry rehearsed damage (never the test scenarios)."""
    stride, k = cfg["data"]["eval_stride"], cfg["evaluation"]["alarm_consecutive"]
    step_h = cfg["generation"]["step_minutes"] / 60
    budget = cfg["evaluation"]["alarm_budget_per_day"]
    clean, dmg, ps, ys = [], [], [], []
    for name, level in [("clean", 0)] + VAL_DAMAGE:
        for s in val:
            x, m = D.apply(norm.scenario(s), name, level, s.index, groups, cfg)
            xw, yw, ends = scenario_windows(s, norm, cfg, stride, keep, x_override=x, mask_override=m)
            p = predict_proba(model, xw)
            (clean if name == "clean" else dmg).append((p, ends, s.onset, stride))
            ps.append(p); ys.append(yw)
    return dict(thr_damaged=choose_threshold(np.concatenate(ps), np.concatenate(ys)),
                thr_budget_clean=threshold_for_alarm_budget(clean, budget, k, step_h),
                thr_budget_damaged=threshold_for_alarm_budget(clean + dmg, budget, k, step_h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/default.yaml"))
    ap.add_argument("--data", help="override scenario folder")
    ap.add_argument("--results", help="override results folder")
    ap.add_argument("--seeds", type=int, nargs="*", help="override seeds")
    ap.add_argument("--quick", action="store_true", help="tiny epochs for a smoke test")
    ap.add_argument("--split-seed", type=int, help="draw a different train/val/test split")
    ap.add_argument("--save-scores", action="store_true", help="store every test window score for later analysis")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.seeds is not None:
        cfg["experiment"]["seeds"] = args.seeds
    if args.split_seed is not None:
        cfg["data"]["split_seed"] = args.split_seed
    if args.quick:
        cfg["training"]["epochs"] = 3
        cfg["contrastive"]["epochs"] = 3
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", max(1, os.cpu_count() or 1))))  # lets seeds run as parallel processes

    data_dir = os.path.join(ROOT, args.data or cfg["generation"]["out_dir"])
    res_dir = os.path.join(ROOT, args.results or cfg["experiment"]["results_dir"])
    os.makedirs(res_dir, exist_ok=True)
    out_csv = os.path.join(res_dir, "raw_results.csv")
    logf = open(os.path.join(res_dir, "log.txt"), "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    with open(os.path.join(res_dir, "config_used.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    done = set()
    if os.path.exists(out_csv):
        for r in csv.DictReader(open(out_csv)):
            done.add((int(r["seed"]), r["modality"], float(r["label_fraction"]), r["method"]))
    write_header = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0  # a crash can leave an empty file
    fout = open(out_csv, "a", newline="")
    writer = csv.DictWriter(fout, fieldnames=FIELDS)
    if write_header:
        writer.writeheader()

    scen = load_scenarios(cfg, data_dir)
    parts = split_scenarios(scen, cfg)
    log(f"scenarios: train {len(parts['train'])}, val {len(parts['val'])}, test {len(parts['test'])} "
        f"(leaks: {sum(s.has_leak for s in parts['train'])}/{sum(s.has_leak for s in parts['val'])}/"
        f"{sum(s.has_leak for s in parts['test'])})")
    baseline = int(cfg["data"].get("baseline_days", 0) * 24 * 60 / cfg["generation"]["step_minutes"])
    norm = Normaliser(parts["train"], baseline)
    for s in scen:
        if s.has_leak and s.onset < baseline:
            raise ValueError(f"scenario {s.index}: leak starts inside the reference period")
    groups = channel_groups(cfg)
    v = cfg["variants"]

    for seed in cfg["experiment"]["seeds"]:
        for modality in v["modalities"]:
            keep = keep_for(modality, groups)
            todo = [(f, m) for f in cfg["data"]["label_fractions"] for m in v["methods"]
                    if (seed, modality, float(f), m) not in done]
            if not todo:
                continue
            x_va, y_va = build_set(parts["val"], norm, cfg, cfg["data"]["eval_stride"], keep)
            pre_enc = None
            if any(m.startswith("contrastive") for _, m in todo):
                t0 = time.time()
                x_un, _ = build_set(parts["train"], norm, cfg, cfg["data"]["train_stride"], keep)
                log(f"[seed {seed} | {modality}] contrastive pretraining on {len(x_un)} unlabelled windows")
                pre_enc = pretrain_contrastive(x_un, cfg, seed, groups if modality == "both" else None, log)
                log(f"    done in {time.time() - t0:.0f}s")
            for frac, method in todo:
                t0 = time.time()
                lab = labelled_subset(parts["train"], frac, seed)
                x_tr, y_tr = build_set(lab, norm, cfg, cfg["data"]["train_stride"], keep)
                log(f"[seed {seed} | {modality} | labels {frac:.0%} ({len(lab)} scenarios) | {method}]")
                enc = copy.deepcopy(pre_enc) if method.startswith("contrastive") else None
                model = train_detector(x_tr, y_tr, x_va, y_va, cfg, seed, enc,
                                       groups if modality == "both" else None, log, freeze=method.endswith("_frozen"))
                p_va = predict_proba(model, x_va)
                thr = choose_threshold(p_va, y_va)
                val_f1 = window_metrics(p_va, y_va, thr)["f1"]
                store = {} if args.save_scores else None
                rows = evaluate(model, parts["test"], norm, groups, keep, thr, cfg, store)
                if store is not None:
                    t = damaged_thresholds(model, parts["val"], norm, groups, keep, cfg)
                    os.makedirs(os.path.join(res_dir, "scores"), exist_ok=True)
                    np.savez_compressed(os.path.join(res_dir, "scores", f"{seed}_{modality}_{frac}_{method}.npz"),
                                        thr_clean=thr, test_index=[s.index for s in parts["test"]], **t, **store)
                for r in rows:
                    writer.writerow(dict(seed=seed, modality=modality, label_fraction=frac, method=method,
                                         threshold=thr, val_f1_clean=val_f1,
                                         n_labelled_scenarios=len(lab), **r))
                fout.flush()
                log(f"    threshold {thr:.2f}, val F1 {val_f1:.3f}, done in {time.time() - t0:.0f}s")
    log("all runs complete")


if __name__ == "__main__":
    main()
