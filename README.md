# Leak-detection robustness experiment

Does self-supervised (contrastive) pretraining make a leak detector more robust to noisy or
missing sensor data than ordinary supervised training? And does combining pressure and
flow sensors help or hurt once sensors start failing?

This is the code behind the simulation study in *With full labels, training on damaged data protects simulated
leak detectors more than self-supervised pretraining: a review and simulation study*
(T. Kovalev). It uses the paper's measures: retention R(d), absolute loss ΔS(d) and modality
advantage A(d).

The paper's numbers come from the five-split runs: `scripts/run_round5.py` (configs
`r5_*.yaml`) and `scripts/analyse_round5.py`, then `scripts/round6.py` to `round9.py` for the
fault screen, small leaks and the pressure-only switch, and `scripts/rule_baseline.py` for the
non-learned rules. `scripts/run_round10.py` and `analyse_round10.py` add drift and frozen
sensors to robust training, and `scripts/round11.py` runs those detectors behind the second
drift check (`round11.py train`, `score`, then `analyse`). `scripts/round12.py` tests spikes, coarse
rounding and a lagging clock, leak-free scenarios with fire-flow draws or a new customer (`round12.py gen`, configs
`events_*.yaml`), the fused 5% arms with scarce validation labels, and computing cost. `scripts/round13.py` tests delayed
transmission and leak-free scenarios with a heatwave demand rise or valve closures (`round13.py gen`, `score`, then
`analyse`). `scripts/round14.py` scores the same detectors on several kinds of damage at once (`round14.py score`,
then `analyse`). `scripts/round15.py` pretrains the contrastive arm on damaged views over all five splits
(`round15.py run`, then `analyse`), and `scripts/round16.py` scores the weekday night rule on every test.
`scripts/round17.py run` simulates the scenarios again with day-to-day demand variation, then retrains and rescores
detectors and rules on them. `scripts/round18.py run` repeats the linear probes with a fully frozen encoder.
`scripts/round19.py run` tests boosted trees, logistic regression, an eight-sensor rule, faults in physical units and
training on one family of damage. `scripts/round20.py run` pretrains with 600 extra unlabelled scenarios.
`scripts/round21.py run` repeats the main comparison on the Net3 network (`data/base/Net3_base.inp`, derived from the copy
shipped with WNTR), and `scripts/round21.py run 4 second large` repeats it with leaks matched in relative size to Hanoi.
`scripts/round22.py` repeats the main comparisons on ten new sets of 300 scenarios, then with 10% daily demand variation, and
`scripts/round23.py` trains with 5% of the labels on the same ten sets. The main outcomes of both were fixed, and committed, before they ran.
`scripts/round24.py` adds a CUSUM baseline on the same sets, scored against the saved round-22 results, after a reviewer asked about classical change-point detection.
`scripts/event_chance.py` and `scripts/round16_small_chance.py` compare event recall with the share of leaks that false
alarms alone would appear to find, and `scripts/small_leak_twins.py` compares each small leak with the same scenario without it. Run
`rule_baseline.py` before `analyse_round5.py`, which reads its output. The quick start below is the first, single-split
version. `scripts/corrected_intervals.py`
gives the intervals corrected for overlapping test sets, and `scripts/incipient_rescore.py`
re-scores the incipient leaks. Generated scenarios and results are not stored here; the scripts recreate
them from the seeds in the configs.

## What it does

1. **Generates leak scenarios** on the Hanoi network using a port of the LeakDB
   generator: 300 independent 28-day scenarios at 30-minute resolution. 60% contain one
   abrupt or incipient leak, and every scenario has its own demand pattern and pipe
   uncertainty.
2. **Splits by scenario** (60/20/20 train/validation/test), so no window from a test
   scenario, and no neighbouring window of a training one, is ever seen in training.
3. **Trains six arms per seed:** {pressure only, flow only, both} × {supervised, contrastive}.
   All arms use the same 1D-CNN, optimiser, epochs and early stopping. The only
   difference is whether the encoder starts from random weights or from contrastive
   pretraining on the unlabelled training scenarios.
4. **Varies label scarcity:** 5%, 25% and 100% of training scenarios keep their labels.
   Pretraining always sees all training scenarios without labels.
5. **Fixes the alarm threshold on clean validation data**, then tests every model on
   identical, seeded corruptions:
   - Gaussian noise (0.1 to 1.0 training SDs)
   - random missing readings (10–50%)
   - contiguous 12-hour gaps (10–50% of time)
   - sensor drift (0.5–2 SDs on one sensor)
   - loss of every pressure sensor, or of every flow sensor
6. **Reports** window F1 and AUPRC, plus event recall, median detection delay and false
   alarms per day, followed by R(d), ΔS(d), A(d) and the contrastive-minus-supervised
   effect on both the score and the loss.

## Quick start

```bash
pip install -r requirements.txt

# 1. scenarios (about 10 min on 2 cores; resumable)
python src/generate_scenarios.py

# 2. experiment (several hours on 2 cores; resumable, results append to results/raw_results.csv)
python src/run_experiment.py

# 3. tables, figures and a markdown summary in results/
python src/analyse.py              # F1-based
python src/analyse.py --metric event_recall
```

To try it in minutes first:

```bash
python src/generate_scenarios.py --n 40 --days 14 --out data/smoke
python src/run_experiment.py --data data/smoke --results results/smoke --seeds 0 --quick
python src/analyse.py --results results/smoke
```

Every setting is in `configs/default.yaml`, and each run saves the exact config it used
to `results/config_used.yaml`.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `raw_results.csv` | one row per seed × modality × label fraction × method × degradation |
| `summary_by_condition.csv` | mean and SD over seeds |
| `robustness.csv` | R(d) and ΔS(d) |
| `modality_advantage.csv` | A(d): both sensors minus the strongest single modality, chosen on validation F1 |
| `ssl_effect.csv` | contrastive minus supervised: `score_gain` and `loss_reduction` (positive = lost less) |
| `fig_*.png`, `summary.md` | quick-look figures and tables |

## Design choices that matter for the paper

- **Scenario-level split and seeded corruptions.** These are the two flaws the review
  criticises in the literature, so they are built in here.
- **Reference period.** Each scenario is compared against its own first 3 days, which
  never contain a leak, the way a utility compares new data with recent history. That
  period counts as clean historical data.
- **Missing readings.** A missing reading is set to zero and flagged in a mask channel
  the model can see. `missing_fill: ffill` switches to causal forward fill. No method
  ever uses future readings.
- **Augmentations ≠ degradations.** Pretraining uses small jitter, scaling and time
  shifts only. Pretraining on the same corruptions used at test time would favour the
  contrastive arm unfairly; if you change this, say so in the paper.
- **Optional third arm.** Setting `variants.modality_dropout_p` above 0 trains the
  fused model with whole modalities randomly blanked. That tests the review's
  suggestion of models trained to accept absent modalities.
- **Strongest single modality** is chosen on validation data, never on the test set.

## Known limitations (say these in the paper)

- The data are simulated, on a single small network. Transfer to the field is not tested.
- Leak sizes follow LeakDB (0.02–0.2 m hole diameter), and the larger ones are easy
  to see in the inflow. The difficulty can be changed in the config.
- There is one sensor layout. Changing `sensors:` in the config re-runs without
  regenerating, because every scenario stores all nodes and links.
- The base network is the LeakDB Hanoi_CMH input from benchmark Scenario 1, which
  already includes one draw of pipe uncertainty; new uncertainty is applied on top.

## Credits and licence

- Scenario generator: ported from **LeakDB** (Vrachimis, Kyriakou, Eliades and
  Polycarpou, 2018, *LeakDB: A benchmark dataset for leakage diagnosis in water
  distribution networks*, WDSA/CCWI). `src/generate_scenarios.py` and the files in
  `data/base/` are derived from LeakDB and are licensed under **EUPL-1.2** (see
  `data/base/LeakDB_LICENSE.md`), except `Net3_base.inp`, which is derived from the copy
  distributed with WNTR.
- Hydraulic simulation: **WNTR** (Klise et al., 2018, *A software framework for
  assessing the resilience of drinking water systems to disasters*, Environmental
  Modelling & Software).
- Contrastive objective: **SimCLR** NT-Xent loss (Chen et al., 2020, ICML).
