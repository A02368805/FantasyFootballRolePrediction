# Fantasy Football Role Prediction

**Predicting whether an NFL running back, wide receiver or tight end will have an *Increasing*, *Stable* or
*Decreasing* offensive role in his next game, from past statistics and natural-language features of
play-by-play text.**

One project submitted for two courses: **CS 5615 Natural Language Processing** and **CS 5640 Artificial Neural
Networks**. Seven models (a majority-class baseline, three logistic regressions and three PyTorch neural networks)
were trained on 2022-2023, tuned on 2024, frozen, and scored **once** on the untouched 2025 season.

**About this repository.** This repository is the **research artifact** that accompanies the project: the code,
the cached nflverse input data, the seven frozen models, the experiment manifest, all results and graphs, and the
automated tests needed to inspect and reproduce the reported numbers. It is not a deployed application. The
**final academic papers and the PowerPoint presentations are submitted separately** and are not part of this repository.

- Repository: <https://github.com/A02368805/FantasyFootballRolePrediction>
- Detailed phase-by-phase technical record: [`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md)

## Contents

1. [Quick start (for graders)](#quick-start-for-graders)
2. [Course information and team](#course-information-and-team)
3. [Research objectives and questions](#research-objectives-and-questions)
4. [Project summary and key findings](#project-summary-and-key-findings)
5. [Results](#results)
6. [Installation and requirements](#installation-and-requirements)
7. [Reproducing the original frozen results](#reproducing-the-original-frozen-results)
8. [Train from scratch (separate from the frozen experiment)](#train-from-scratch-separate-from-the-frozen-experiment)
9. [Tests](#tests)
10. [Expected runtime, hardware and numerical differences](#expected-runtime-hardware-and-numerical-differences)
11. [Method](#method)
12. [Limitations and future work](#limitations-and-future-work)
13. [Repository structure and output locations](#repository-structure-and-output-locations)
14. [Data sources, references and acknowledgments](#data-sources-references-and-acknowledgments)
15. [Troubleshooting](#troubleshooting)

---

## Quick start (for graders)

Everything needed to verify the reported results is **in the repository**: the seven frozen model files
(`models/`, under 1 MB in total), the cached nflverse data (`data/raw/`, `data/processed/`), all results and
graphs (`results/`). On the verified platform (macOS arm64, Python 3.11, CPU only) no GPU, no account and no internet
access are needed after `pip install`.

```bash
git clone https://github.com/A02368805/FantasyFootballRolePrediction.git
cd FantasyFootballRolePrediction

python3.11 -m venv .venv                 # Python 3.11 was used; see "Installation" for other versions
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m pytest -q                      # 224 tests (about 15 s): expect "224 passed" (see "Tests")
python main.py --freeze-experiment       # verifies the 7 model files against the SHA-256 manifest (about 15 s)
python main.py --evaluate-test           # re-scores the 7 FROZEN models on the 2025 test set (about 20 s, CPU)
```

Expected outcome of the last command: the line `evaluation: reproduced_identical_predictions` and the
results table below (for example `Statistics-only LR 0.4446`, `Combined LR 0.4438`, `Combined NN 0.4016`).
Re-running does **not** retrain anything and rewrites only `results/final_test_results.json`
(new timestamp and a new `evaluation_history` entry); `git checkout -- results/final_test_results.json`
restores the committed file. The graphs are in `results/graphs/` (see
[output locations](#repository-structure-and-output-locations)).

To train new models instead, do **not** run the training commands in this checkout; follow
[Train from scratch](#train-from-scratch-separate-from-the-frozen-experiment).

---

## Course information and team

| | |
|---|---|
| Courses | CS 5615 Natural Language Processing; CS 5640 Artificial Neural Networks |
| University / semester / instructors | **[MANUAL INPUT NEEDED: not recorded anywhere in the repository]** |
| Submission type | Research artifact (this repository). The final academic papers and the PowerPoint presentations are submitted separately and are not part of this repository. |

**Team members and contributions: [MANUAL INPUT NEEDED]**

The repository contains no team roster and no per-person contribution record, so none is invented here. The only
verifiable information is that all six commits in the git history were authored by one account
(`A02368805`). Please replace this block with the real names and contributions, for example:

| Name | Contributions |
|---|---|
| *[full name]* | *[e.g. data pipeline, label definition, ...]* |
| *[full name]* | *[e.g. NLP text pipeline, baselines, ...]* |
| *[full name]* | *[e.g. neural networks, final evaluation, papers, presentations, ...]* |

How the project maps to the course objectives:

| Course | Where it is covered |
|---|---|
| **NLP (CS 5615)** | Play-by-play description text as the language data: attribution of plays to players by official id, strict past-only 3-game text windows, football-aware cleaning and player-name/jersey masking with a quantitative audit, TF-IDF unigram+bigram features, logistic-regression text classifiers, and learned word embeddings with masked mean pooling. Compares statistics-only, text-only and combined models. |
| **ANN (CS 5640)** | Three PyTorch networks (statistics MLP, text-embedding network, two-branch combined network), cross-entropy training with Adam, class weighting, early stopping on validation loss, small learning-rate / class-weight grid, seed-stability study, CPU vs Apple-MPS cross-check, and comparison against the logistic-regression baselines on validation and on the final holdout. |

---

## Research objectives and questions

> **[MANUAL INPUT: please confirm these match the wording of your proposal.]** They are stated here as the
> questions the experiments were designed to answer (the "primary comparison" in the project documentation).

**Objective:** build and honestly evaluate models that predict the *direction of change* of a player's
offensive workload in his next scheduled game, with a strictly chronological split and no use of future data.

- **RQ1.** Can past statistics and/or past play-by-play text predict next-game role change better than a
  majority-class baseline?
- **RQ2.** Does adding NLP features from play descriptions improve on statistics alone? (primary comparison)
- **RQ3.** Do neural networks improve on their logistic-regression counterparts?

---

## Project summary and key findings

**Data.** nflverse weekly player statistics, schedules and play-by-play descriptions for the 2022-2025 regular
seasons (RB/WR/TE only). Each row is one player-game; features are the current game plus trailing 3-game
averages, and the text is that player's own run/target play descriptions over the same 3 games.

**Target (experimental label, not an official NFL classification).** Compare the player's opportunities
(carries + targets) in his team's *next scheduled game* with his 3-game average: Increasing if it is at least
`max(3, 30% of average)` higher, Decreasing if at least that much lower, otherwise Stable.

**Split (chronological).** Train 2022-2023 (5,497 labeled player-weeks), validation 2024 (2,796), test 2025
(2,889). The test set was used only once, for the final evaluation of frozen models.

**Findings on the 2025 test set** (all supported by the numbers in [Results](#results)):

1. **Every trained model beats the majority-class baseline on macro F1** (0.364-0.445 vs 0.275), but absolute
   performance is modest: the best model reaches macro F1 0.445 and Increasing-class F1 at most 0.300.
2. **Adding NLP text features did not measurably help.** Combined LR vs Statistics-only LR: -0.0008 macro F1
   (95% interval [-0.013, +0.011], includes 0). The text-only LR is clearly above the baseline. On the 2024
   validation set it performed about the same as the statistics-only LR (macro F1 0.4223 vs 0.4234), but on the
   final 2025 test set it performed worse (0.4077 vs 0.4446; difference -0.037, interval excludes 0). Text-only
   LR therefore did not match statistics-only LR on unseen data, even though validation alone could not tell them apart.
3. **Neural networks did not beat logistic regression.** Each network is below its LR counterpart
   (statistics MLP -0.020, text NN -0.044, combined NN -0.042 macro F1; all intervals exclude 0).
4. **Accuracy is misleading here.** The majority-class baseline has the *highest* accuracy (0.701) and the *lowest*
   macro F1 (0.275) because it always predicts Stable (70% of 2025 rows). Macro F1 is the primary metric (see below).
5. **Increasing is the hardest class** for every model (precision 0.19-0.27 for the six trained models, against a 15.9% base rate).
6. **No sign that validation tuning overfit the 2024 season:** no model lost more than 0.015 macro F1 from
   validation to test.

These are negative or modest results and are reported as such. The models act largely as a usage-level
heuristic: for the 829 test rows with a 3-game average of at least 8 opportunities, Combined LR predicts Stable
for only 3 of them.

### Why macro F1 (and not accuracy) is the primary metric

The classes are imbalanced (Stable is about 67-70% of every split, Increasing 16-17%, Decreasing 14-16%). Accuracy
rewards a model for predicting the majority class: a classifier that always answers "Stable" scores **0.7009
accuracy on the 2025 test set** while never detecting a single Increasing or Decreasing role (its macro F1 is
**0.2747**). The best learned model has *lower* accuracy (0.534) but a much higher macro F1 (0.445) because it
actually finds minority-class players. Macro F1 averages the F1 of the three classes with equal weight, so a
model cannot score well without handling the rare classes; the question of interest (will a role grow or
shrink?) is exactly about those classes. Accuracy, per-class precision/recall/F1 and confusion matrices are
reported for every model, but no conclusion or model choice relies on accuracy.

---

## Results

All numbers below are read from `results/final_test_results.json`, `results/baseline_results.json` and
`results/neural_results.json` and were cross-checked against them. Intervals are player-clustered 95% bootstrap
intervals (1,000 resamples, seed 42) that capture test-player sampling variability only (not retraining or
label-definition variability).

### Final test results (2025, n = 2,889: 404 Decreasing / 2,025 Stable / 460 Increasing)

| Model | Macro F1 [95% CI] | Accuracy | Macro precision | Macro recall | F1 Decr / Stable / Incr |
|---|---|---|---|---|---|
| Majority-class dummy | 0.2747 [0.269, 0.280] | 0.7009 | 0.2336 | 0.3333 | 0.000 / 0.824 / 0.000 |
| Statistics-only LR | **0.4446** [0.422, 0.469] | 0.5344 | 0.4466 | 0.4947 | 0.365 / 0.669 / 0.300 |
| Text-only LR (TF-IDF) | 0.4077 [0.385, 0.431] | 0.5763 | 0.4173 | 0.4273 | 0.296 / 0.732 / 0.195 |
| Combined LR (stats + TF-IDF) | 0.4438 [0.421, 0.466] | 0.5427 | 0.4462 | 0.4895 | 0.356 / 0.682 / 0.293 |
| Statistics-only MLP | 0.4244 [0.401, 0.449] | 0.4953 | 0.4491 | 0.5031 | 0.370 / 0.625 / 0.278 |
| Text-only NN (embeddings) | 0.3642 [0.345, 0.385] | 0.4403 | 0.4023 | 0.4342 | 0.314 / 0.582 / 0.197 |
| Combined NN (stats + text) | 0.4016 [0.379, 0.425] | 0.4732 | 0.4421 | 0.4954 | 0.368 / 0.601 / 0.235 |

Ranking by test macro F1 is descriptive only: nothing was selected from it. (Combined LR had been declared the
reference model from validation before the test set was opened; it ties with Statistics LR on test.)

![Final test macro F1](results/graphs/final_test_macro_f1.png)

### Validation (2024, n = 2,796) versus test (2025)

| Model | Val macro F1 | Test macro F1 | Change | Val accuracy | Test accuracy |
|---|---|---|---|---|---|
| Majority-class dummy | 0.2684 | 0.2747 | +0.0063 | 0.6738 | 0.7009 |
| Statistics-only LR | 0.4234 | 0.4446 | +0.0213 | 0.5182 | 0.5344 |
| Text-only LR (TF-IDF) | 0.4223 | 0.4077 | -0.0146 | 0.5812 | 0.5763 |
| Combined LR (stats + TF-IDF) | 0.4267 | 0.4438 | +0.0171 | 0.5207 | 0.5427 |
| Statistics-only MLP | 0.4168 | 0.4244 | +0.0076 | 0.4832 | 0.4953 |
| Text-only NN (embeddings) | 0.3683 | 0.3642 | -0.0042 | 0.4356 | 0.4403 |
| Combined NN (stats + text) | 0.4073 | 0.4016 | -0.0057 | 0.4678 | 0.4732 |

### Pre-registered paired comparisons on the test set (macro F1 difference A - B)

| A vs B | Difference [95% CI] | Reading |
|---|---|---|
| Combined LR vs Statistics LR | -0.0008 [-0.0130, +0.0105] | interval includes 0 (text added nothing measurable) |
| Text LR vs Statistics LR | -0.0369 [-0.0633, -0.0133] | excludes 0 (Statistics LR higher) |
| Statistics MLP vs Statistics LR | -0.0203 [-0.0360, -0.0042] | excludes 0 (LR higher) |
| Text NN vs Text LR | -0.0436 [-0.0655, -0.0209] | excludes 0 (LR higher) |
| Combined NN vs Combined LR | -0.0422 [-0.0593, -0.0244] | excludes 0 (LR higher) |
| Combined NN vs Statistics MLP | -0.0228 [-0.0350, -0.0098] | excludes 0 (Statistics MLP higher) |

Six comparisons are reported without multiple-comparison correction. The intervals do not include training
randomness: the networks are single seed-42 checkpoints (on validation, seed standard deviations were
0.001-0.011 macro F1, and CPU vs MPS differed by up to 0.024). Each neural network is below its
logistic-regression counterpart on both validation and test, which is more convincing than any single interval. The
text-only versus statistics-only LR comparison is the exception: the two were nearly tied on validation (0.4223 vs
0.4234) and separated only on the test set (0.4077 vs 0.4446).

### Seed stability of the neural networks (validation, seeds 42 / 43 / 44, mean ± std macro F1)

| Model | Macro F1 by seed | Mean ± std |
|---|---|---|
| Statistics-only MLP | 0.4168 / 0.4187 / 0.4179 | 0.4178 ± 0.0009 |
| Text-only NN | 0.3683 / 0.3904 / 0.3822 | 0.3803 ± 0.0111 |
| Combined NN | 0.4073 / 0.4045 / 0.4099 | 0.4072 ± 0.0027 |

Selected hyperparameters (chosen on validation macro F1 only): Statistics LR `C=10`, Text LR `C=0.01`,
Combined LR `C=0.01` (all `class_weight="balanced"`); Statistics MLP lr 3e-4, Text NN lr 3e-4, Combined NN
lr 1e-3 (all class-balanced loss). Full tables (per-class precision/recall, confusion matrices, grids, bootstraps)
are in [`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md) and the JSON files.

### Example Predictions and Case Study

The following files are precomputed outputs of the frozen models on the 2025 test set; nothing is run or retrained to
produce them.

- `results/final_test_predictions.csv`: every 2025 test row with the actual label and all seven models' predicted
  labels and class probabilities (this is the file to search for individual real players).
- `results/final_test_examples.json`: 10 real-player examples chosen by a fixed, pre-declared, non-cherry-picked
  procedure (shortfall documented in the file).
- `case_study/`: a one-player walk-through (Kareem Hunt, KC, 2025) built from the saved predictions:
  `hunt_case_study.png`, `hunt_predictions_by_week.csv`, and the script `hunt_case_study.py`
  (read-only, trains nothing). This is an illustrative single-player example, not additional evidence of model
  quality. Example: after week 11 his 3-game average was 12.7 opportunities and he had 33 in
  week 12 (Increasing); five of six models predicted Increasing.

![Hunt case study](case_study/hunt_case_study.png)

---

## Installation and requirements

- **Python 3.11** (the frozen experiment was trained, frozen and re-evaluated with CPython 3.11.18 on macOS arm64).
  Other Python versions were not tested (see the table below).
- **No GPU is required on the verified platform.** All verification runs (frozen evaluation, tests, and the isolated
  from-scratch retraining) were executed on the CPU of an Apple M4 Mac (macOS arm64, 16 GB). The original networks were
  trained on Apple Silicon MPS; `--device cpu` forces CPU. Other hardware and operating systems were not tested.
- **Disk:** the repository is about 13 MB of data/models/results; the virtual environment is about 1.5 GB
  (`torch` is the bulk of it).
- **Internet:** only needed for `pip install`. The frozen evaluation uses the committed caches in `data/raw/` and
  never downloads. (Only `--check-data`, `--refresh-data`, or a from-scratch run with an empty `data/raw/` need it.)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Library versions

`requirements.txt` pins the exact versions of the original run: `numpy 2.4.6`, `pandas 3.1.1`, `polars 2.1.0`,
`scikit-learn 1.9.1`, `torch 2.15.0`, `joblib 1.6.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `nflreadpy 0.1.5`,
`scipy 1.17.1`, `pytest 9.2.0` (these are also recorded in `results/final_experiment_manifest.json`).
The `.joblib` baselines are scikit-learn pickles, so **keep scikit-learn at 1.9.1** if you change anything else.

| Environment | Python | Key versions | Result |
|---|---|---|---|
| Pinned `requirements.txt` | 3.11.18 | polars 2.1.0, pandas 3.1.1 | 223 passed + 1 sandbox skip (the skipped test passes when git may write); `--freeze-experiment` OK; `--evaluate-test` reproduced identical predictions |
| Same file with the previous `>=` ranges (resolved to newer polars 2.2.0, pandas 3.1.2) | 3.11.18 | polars 2.2.0, pandas 3.1.2 | same: 223 passed + 1 sandbox skip; identical predictions CSV, examples and graphs |
| Python 3.12 / 3.13, Windows, Linux | - | - | **not verified** (only macOS arm64 + Python 3.11 was available for testing) |
| macOS on **Intel** (x86_64) | 3.11 / 3.13 | - | **not supported by the pinned requirements**: a `pip` resolution attempt reported `No matching distribution found for torch==2.15.0` (PyPI publishes no `torch` newer than 2.2.2 for Intel Macs), and a quick attempt with `torch==2.2.2` + `numpy==1.26.4` did not resolve. No other workaround was tested. |

Only the first two rows were verified. `.gitattributes` marks the models, data and hashed JSON results as
binary/unconverted so that Git does not change their line endings and break the SHA-256 checks; this is the intent and
it was verified only on macOS.

---

## Reproducing the original frozen results

This path **uses the original saved models** (`models/baseline_*.joblib`, `models/neural_*.pt`) and never
retrains. It is the only way to reproduce the reported numbers exactly: retraining on another machine produces
different weights and different model hashes (see the next section).

### Experiment integrity and verification history

- **The original models were frozen before the first 2025 evaluation.** `results/final_experiment_manifest.json` records
  the SHA-256 of the seven models and the stored results, with `test_data_opened_during_freeze: false`. The 2025 test
  set was scored for the first time afterwards (`results/final_test_results.json`, history entry `first_evaluation`,
  2026-11-23).
- **Later evaluations were verification only.** The three subsequent history entries are re-runs of
  `--evaluate-test` on the same frozen models; each one reproduced identical predictions. They were run to confirm
  reproducibility (including in a clean clone and in a second library environment), not to select, tune or change
  anything.
- **The isolated CPU retraining was also a reproducibility check only.** It was done in a separate scratch copy with a
  new manifest, never in this repository's frozen artifacts (see "Train from scratch"). No model, hyperparameter, label
  definition, data split or architecture of the original experiment was changed, and the original results reported
  here are the original ones.
- The test results were not used to improve the models. The reference model had been declared from validation before the
  test set was opened.

```bash
python main.py --freeze-experiment   # step 1: verify models + stored results against results/final_experiment_manifest.json
python main.py --evaluate-test       # step 2: one inference pass of the 7 frozen models on 2025, metrics, bootstraps, graphs
```

What `--evaluate-test` does, in order:

1. Verifies the SHA-256 of all seven model files and the two results files against the manifest (before opening any 2025 file).
2. Re-computes each model's 2024 validation metrics from the saved weights and requires them to equal the stored ones exactly.
3. Opens the 2025 files, hashes them, and validates them (row count 2,889, season 2025 only, unique keys, valid labels, ...).
4. Rebuilds the 2025 features, labels and text windows from the cached raw data and requires them to equal the saved test files
   (and re-runs the no-future-data truncation tests).
5. Runs the seven models on CPU with `fit`/`train` patched to raise; verifies weights and files are unchanged afterwards.
6. Writes metrics, player-clustered bootstraps, predictions, examples and graphs. The evaluation is **write-once**: if
   predictions or test-file hashes ever differed from the stored ones it raises `ResultsConflict` instead of overwriting.

Verified for this submission (separate clone of the files to be committed, pinned environment): the manifest check
passes, all seven models reproduce their stored validation metrics, `results/final_test_predictions.csv`,
`results/final_test_examples.json` and all seven `final_test_*.png` graphs are **byte-identical** to the committed
ones, and only the timestamp / environment / history fields of `results/final_test_results.json` change.

You can also hash the files yourself and compare with the manifest:

```bash
shasum -a 256 models/*.joblib models/*.pt      # Linux: sha256sum ...
python - <<'EOF'
import json; m = json.load(open("results/final_experiment_manifest.json"))
for k, v in m["artifacts"]["models"].items(): print(v["sha256"], v["path"])
EOF
```

Optional independent audit (read-only, writes nothing): `python case_study/verify_rebuild.py` rebuilds the 2025 features,
labels and text windows in memory and compares them and the saved predictions with the committed files.

---

## Train from scratch (separate from the frozen experiment)

Training new models produces **new** weights and hashes. It must never be done inside the submission checkout:
`main.py` therefore **refuses** `--prepare-data`, `--train-baselines` and `--train-neural` (without
`--output-dir`) while `results/final_experiment_manifest.json` exists, and tells you what to do instead. Use a
separate copy:

```bash
git clone https://github.com/A02368805/FantasyFootballRolePrediction.git ffrp_scratch
cd ffrp_scratch
python3.11 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt

# remove the frozen artifacts IN THIS SCRATCH COPY ONLY (the manifest and test outputs belong to the original models)
rm -f models/*.joblib models/*.pt models/*_meta.json
rm -f results/final_experiment_manifest.json results/final_test_results.json \
      results/final_test_predictions.csv results/final_test_examples.json

python main.py --prepare-data                 # features, labels, chronological splits (uses the cached raw data)
python main.py --train-baselines              # text features + 4 baselines (tuned on 2024 validation)
python main.py --train-neural --device cpu    # 3 PyTorch networks, CPU
python main.py --freeze-experiment            # new manifest for the NEW models
python main.py --evaluate-test                # one evaluation of the new models on 2025
```

Notes:

- `--prepare-data` uses the cached `data/raw/*.parquet` (nothing is downloaded). Add `--refresh-data` only if you want to
  re-download from nflverse: a fresh 2024 download made during this audit was **not** identical to the cached file. The
  counting stats (`carries`, `targets`, `receptions`) matched on every row, but metadata had been revised (`position`
  labels, mostly of non-skill positions, on 429 rows, plus display names and URLs). nflverse can change historical data
  at any time, which is why the exact cached inputs are committed; a refresh may change the datasets and results.
- To only cross-check the neural networks on CPU **without leaving the checkout**:
  `python main.py --train-neural --device cpu --output-dir /some/scratch/dir` (allowed; it never touches `models/` or `results/`).
- Results from a scratch run are expected to be close to, but not identical to, the frozen ones (see below).

**Verified for this submission** (isolated scratch copy, pinned environment, CPU only, all commands above executed):
`--prepare-data` regenerated `train/validation/test/text_*.parquet` and `preparation_report.json` **byte-identical** to the
committed files; the four baselines reproduced their stored validation metrics exactly (and chose the same
hyperparameters) although two of the `.joblib` files are not byte-identical (the pickles serialize differently, which is why
hashes must not be compared across training runs); the three networks, retrained on CPU, differ from the frozen MPS
checkpoints and the new manifest/evaluation were created from them without touching the originals:

| Test macro F1 (2025) | Frozen original (MPS-trained) | From-scratch run (CPU) |
|---|---|---|
| Statistics-only LR / Text-only LR / Combined LR | 0.4446 / 0.4077 / 0.4438 | 0.4446 / 0.4077 / 0.4438 (identical) |
| Statistics-only MLP | 0.4244 | 0.4172 |
| Text-only NN | 0.3642 | 0.3884 |
| Combined NN | 0.4016 | 0.4176 |

The neural differences (up to 0.024 macro F1) are exactly the device/seed noise described in "Numerical expectations"; the
CPU validation numbers match the CPU cross-check recorded in the technical document (e.g. validation macro F1 0.4138 /
0.3926 / 0.4159). The scratch evaluation was a reproducibility check only: nothing was selected or changed because of it,
and the frozen results in this repository are the originals. Because the networks differ between runs, the
neural-vs-logistic-regression gaps change somewhat in a from-scratch run, so a rerun should be read through the seed/device noise
bands in the technical document, not as a second independent test result.

---

## Tests

```bash
python -m pytest -q           # all tests, offline, no internet or GPU needed
python -m pytest -q -rs       # also show why a test was skipped
```

Verified result for this submission: **224 tests collected, 0 failed.** In a normal shell all 224 pass; in a
sandboxed shell that forbids `git init` (the one used for most of the audit runs) the single git-dependent test,
`test_git_info_lists_dirty_files_with_intact_names`, skips itself, giving "223 passed, 1 skipped". That test was also run
on its own with git write access and passed. The tests use tiny hand-written fixtures to check logic only (fake seasons and team codes);
they are never used to produce data, graphs or results. They cover data loading and caching, cleaning, next-game
lookup, labels, rolling features and the leakage detector, text cleaning/masking/windows, the scikit-learn and
PyTorch pipelines, metrics and bootstraps, the frozen-evaluation safeguards (hash mismatch, training guard,
write-once results) and the frozen-artifact overwrite guard.

---

## Expected runtime, hardware and numerical differences

Measured on the original machine class (Apple M4, 10 CPU cores, 16 GB RAM, macOS, CPU-only unless stated):

| Task | Approximate time |
|---|---|
| `pip install -r requirements.txt` | 0.5-3 min (network dependent; torch is the largest download) |
| `python -m pytest -q` | 10-20 s (about 50 s the very first time, while caches warm up) |
| `python main.py --freeze-experiment` (verification) | about 15 s |
| `python main.py --evaluate-test` | about 20 s |
| `--prepare-data` (cached raw data, from scratch) | about 10 s |
| `--train-baselines` (from scratch) | about 20 s |
| `--train-neural --device cpu` (from scratch; 3 networks, grid + 3 seeds) | about 9 min on this CPU (the original run recorded about 11 min on Apple MPS and about 17 min on CPU while another job was running) |
| from-scratch `--freeze-experiment` + `--evaluate-test` | about 15 s together |

Numerical expectations:

- **Frozen-model evaluation is deterministic** (CPU inference of unchanged weights). On the original and on a newer
  library set it produced identical labels, probabilities (CSV byte-identical) and graphs.
- **Retrained baselines** (logistic regression) should reproduce closely; **retrained neural networks will differ**:
  the original networks were trained on Apple MPS, whose embedding backward pass is not deterministic, and CPU
  training with the same seeds already differed by up to 0.024 macro F1 in the original CPU cross-check; seed-to-seed
  standard deviation is 0.001-0.011. Differences below about 0.02 macro F1 between single runs should not be
  interpreted. Other BLAS libraries or CPU architectures could also change low-order digits; this was not tested.
- Only the frozen files (identified by SHA-256) reproduce the reported numbers exactly. Do not expect retrained model
  hashes to match.

---

## Method

Full details, with every number, are in [`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md).

### Data preprocessing and feature engineering

- Weekly player stats and schedules from `nflreadpy`, cached per season as Parquet. Regular season only, RB/WR/TE only,
  duplicates and invalid required values removed (the counts are in `data/processed/preparation_report.json`);
  optional missing values stay missing (never imputed with 0 during preparation).
- `opportunities = carries + targets`. The next game is the team's next *scheduled* game (bye weeks skipped); a player's
  next appearance is never assumed to be the next team game.
- **11 statistical features:** `carries`, `targets`, `opportunities`, `target_share` (current game) and trailing 3-game
  averages (current game included) of `opportunities`, `carries`, `targets`, `receptions`, `rushing_yards`,
  `receiving_yards`, `fantasy_points_ppr`. Windows are strict: three consecutive team games within one season for the
  same team. Rows without such a window are not model-ready (3,966 + 3,463 excluded; 13,457 model-ready; 11,182 labeled).
- **Future-information safety:** only `FEATURE_COLUMNS` can reach a model; next-game and label columns are audit columns.
  A truncation test (delete all later games, recompute, require identical earlier features) runs on every data
  preparation and again inside `--evaluate-test`.

### Experimental role-change label (not an official NFL role)

```
baseline  = average opportunities over the last 3 games (current game included)
change    = next_game_opportunities - baseline
threshold = max(3.0, 0.30 * baseline)

change >=  threshold -> Increasing
change <= -threshold -> Decreasing
otherwise            -> Stable
```

If the player has no stats record in the next scheduled game (inactive, traded, season ended) the label is *missing*
(never assumed Decreasing) and the row is dropped. A recorded game with 0 carries and 0 targets is a valid 0.
Label counts: train 894 / 3,715 / 888, validation 438 / 1,884 / 474, test 404 / 2,025 / 460
(Decreasing / Stable / Increasing).

### NLP methods and text processing

- Play-by-play `desc` text; a run is attributed to `rusher_player_id` and a pass to `receiver_player_id` (official ids, never names).
- A player's text for one row is the concatenation of his play descriptions over the same strict 3-game window as the
  statistics (the next game is never included; verified by a no-future-text test).
- Cleaning: game clock removed, jersey numbers and player names masked (audited on all 125,861 run/pass plays: 0 leftover
  jersey tokens, 0 leftover initial+surname, 4 own-surname survivors = 0.003%), lowercase; football words, team abbreviations
  kept.
- **TF-IDF** (fixed, not tuned): unigrams + bigrams, `min_df=5`, `max_features=5000`, `sublinear_tf`, fit on training rows only (vocabulary 1,332).
- **Neural text input:** lowercase alphabetic tokens, vocabulary from training text only (367 tokens), most recent 512 tokens,
  learned 128-d embeddings with masked mean pooling.

### Traditional machine-learning models

`DummyClassifier(most_frequent)` and three `LogisticRegression` pipelines (lbfgs, `max_iter=2000`, seed 42) on statistics
only (median imputation + standard scaling), TF-IDF only, and both together. Grid `C in {0.01, 0.1, 1, 10}` x
`class_weight in {None, balanced}`, selected by **validation macro F1 only**; models stay fit on 2022-2023.

### Neural network architectures (`src/neural_network.py`)

| Model | Layers |
|---|---|
| Statistics-only MLP | 11 -> Linear 64, ReLU, Dropout 0.2 -> Linear 32, ReLU -> Linear 3 |
| Text-only NN | Embedding(367, 128) -> Dropout 0.2 -> masked mean pooling -> Linear 64, ReLU, Dropout 0.2 -> Linear 3 |
| Combined NN | statistics branch (11 -> 64 -> 32) and text branch (embedding, masked mean, Linear 64) concatenated (96) -> Linear 32, ReLU, Dropout 0.2 -> Linear 3 |

Cross-entropy (class-weighted when `balanced`), Adam, weight decay 1e-4, batch 64, at most 150 epochs, early stopping on
validation loss (patience 8, best weights restored); grid of 4 configurations per model (lr {1e-3, 3e-4} x class weight
{none, balanced}) on validation macro F1; seed 42 for the saved checkpoint, seeds 43/44 only to measure stability.

### Evaluation methodology

- **Chronological split:** train 2022-2023, validation 2024, test 2025 (`chronological_split` asserts the seasons are
  disjoint and strictly ordered; labels never cross a season boundary).
- **Preprocessing fit on training data only:** imputers, scalers, TF-IDF vocabulary/IDF and the neural vocabulary. This is
  *checked*, not assumed: `--freeze-experiment` refits every one on the training rows and requires equality with the saved
  artifacts.
- **Test-set discipline:** the 2025 split was not used for training, tuning, early stopping, seed or checkpoint choice, or
  model selection; training/validation code never loads it; the frozen manifest (written before the test files were
  opened) records every model hash; the final evaluation is one inference pass with training patched to raise.
- **Metrics:** macro F1 (primary), accuracy, macro and per-class precision/recall/F1, confusion matrices, validation-vs-test
  comparison, and player-clustered paired bootstrap (players, not rows, are resampled, since a player contributes many rows).

---

## Limitations and future work

**Limitations (negative and modest results included)**

- The labels are **experimental**: usage changes depend on game script, opponent, injuries and pace, not only on a "role".
  The `3.0` floor dominates for low-volume players and the 30% rule for high-volume players; the classes are imbalanced.
- Strict windows and the next-game requirement exclude traded players and players with injury gaps, so the dataset
  over-represents healthy regulars; rookies need 3 games of history.
- **Text carries no measurable extra signal over statistics**, and the text and statistics describe the *same plays*, so they
  overlap. Numbers (yardage) are dropped by the token pattern; team abbreviations stay in the text, so team identity can
  leak into text models; documents contain only the player's own run/target plays (no routes, snaps, quarterback, defense
  or game context); 2-4% of windows are empty.
- **The neural networks did not beat logistic regression**; only learning rate and class weighting were searched
  (architecture, dropout, batch size, weight decay, vocabulary and sequence length were fixed), so this does not show that
  no neural architecture could help. Neural results are single seed-42 checkpoints trained on MPS.
- One validation season was used for tuning and early stopping (validation scores are slightly optimistic); one test season;
  bootstrap intervals reflect test-player sampling only; six paired comparisons are uncorrected.
- The models are largely a usage-level / regression-to-the-mean heuristic: they almost never predict Stable for
  high-volume players, so Increasing precision is only about 0.26 (base rate 0.16).
- The 2025 data has now been used; any further modelling must treat it as seen and use a new holdout.

**Future work (not done here)**

- Add snap counts, routes, depth-chart/injury news and game-context features; consider a continuous target (change in
  opportunities) instead of three bins; try other thresholds as sensitivity analyses.
- Use pretrained language representations and richer text (including numeric yardage); evaluate on more seasons with
  rolling-origin validation; tune neural architectures with a proper nested validation scheme; report seed variation for
  the final test.

---

## Repository structure and output locations

```
README.md                    this file
docs/TECHNICAL_DETAILS.md    full phase-by-phase technical record (Phases 1-5, all numbers)
requirements.txt             pinned dependencies
pytest.ini                   test configuration
main.py                      command-line entry point (see "Command reference")
.gitignore, .gitattributes   ignore rules; binary/no-newline-conversion rules that protect the SHA-256 checks

src/
  data_loader.py             nflreadpy download + per-season Parquet cache
  preprocessing.py           cleaning, next-game lookup, labels, chronological splits
  feature_engineering.py     rolling features, column groups, leakage checks
  text_features.py           play-by-play text: attribution, cleaning, name masking, 3-game windows, TF-IDF
  models.py                  dummy / statistics / text / combined logistic-regression pipelines, validation tuning
  neural_network.py          PyTorch networks, train-only scaler + vocabulary, training loop, checkpoints
  neural_experiment.py       --train-neural orchestration: grid, seeds, comparison with baselines, bootstrap, graphs
  final_evaluation.py        frozen manifest, test-data checks, one-pass CPU inference, bootstraps, outputs
  evaluation.py              metrics, confusion matrices, paired and player-clustered bootstrap
  visualization.py           all charts
tests/                       pytest suite (fixtures in tests/synthetic.py)

data/raw/                    cached nflverse inputs (player stats, schedules, play-by-play text), 2022-2025   [committed, 6.7 MB]
data/processed/              train/validation/test splits, text windows, preparation_report.json           [committed, 2.1 MB]
models/                      the 7 FROZEN models: baseline_{dummy,stats,text,combined}.joblib,
                             neural_{stats,text,combined}.pt and *_meta.json                                [committed, 0.7 MB]
results/
  final_experiment_manifest.json   frozen models, configurations, SHA-256 hashes, environment
  final_test_results.json          2025 metrics, bootstraps, validation-vs-test, test-file hashes, checks
  final_test_predictions.csv       every 2025 row with all 7 models' predictions and probabilities
  final_test_examples.json         real-player example predictions + shortfall report
  baseline_results.json            Phase 3 settings, tuning grids, validation metrics, audits
  neural_results.json              Phase 4 settings, grids, seeds, validation metrics, comparisons
  graphs/                          all PNG charts (below)
case_study/                  one-player example (Kareem Hunt): script, CSV, figure; verify_rebuild.py (read-only audit)
```

### Graphs (all in `results/graphs/`, regenerated by the commands in parentheses)

| File | Shows |
|---|---|
| `final_test_macro_f1.png` | **final** 2025 macro F1 per model with 95% bootstrap intervals (`--evaluate-test`) |
| `final_test_accuracy.png` | 2025 accuracy per model |
| `final_test_validation_vs_test_macro_f1.png` | 2024 validation vs 2025 test macro F1 |
| `final_test_confusion_matrices.png` | 2025 confusion matrices of the 7 models |
| `final_test_per_class_f1.png` | 2025 per-class F1 |
| `final_test_increasing_precision_recall.png` | 2025 Increasing-class precision/recall/F1 |
| `final_test_prediction_distribution.png` | actual vs predicted class counts, 2025 |
| `neural_vs_baselines_macro_f1.png`, `..._accuracy.png`, `..._per_class_f1.png` | validation comparison of all 7 models (`--train-neural`) |
| `neural_loss_curves.png`, `neural_epoch_histories.png`, `neural_confusion_matrices.png` | network training curves and validation confusion matrices |
| `baseline_validation_macro_f1.png`, `..._accuracy.png`, `..._confusion_matrices.png`, `..._predicted_label_distribution.png` | validation results of the baselines (`--train-baselines`) |
| `observations_by_season.png`, `label_distribution.png`, `avg_opportunities_by_position.png` | dataset description (`--prepare-data`) |
| `top_targets_2024.png` | 2024 top targets smoke-test chart (`--check-data`) |

The graphs are committed, so you can open them without running anything. Graph titles, legends and values were checked against the JSON results.

### Command reference

| Command | Purpose | Safe in the submission checkout? |
|---|---|---|
| `python main.py --freeze-experiment` | verify the frozen manifest (writes it only if absent) | yes |
| `python main.py --evaluate-test` | re-score the frozen models on 2025 (write-once) | yes |
| `python main.py --train-neural --device cpu --output-dir DIR` | CPU cross-check into a scratch folder | yes |
| `python main.py --check-data` | optional smoke test: downloads 2024 stats and rewrites `results/graphs/top_targets_2024.png`; needs internet; does not touch `data/raw/` | yes (needs internet) |
| `python main.py --prepare-data [--refresh-data]` | rebuild data, features, labels, splits | **refused** (use a separate clone) |
| `python main.py --train-baselines [--refresh-data]` | text features + 4 baselines | **refused** (use a separate clone) |
| `python main.py --train-neural [--device auto\|cpu\|mps]` | 3 PyTorch networks | **refused** without `--output-dir` |
| `python -m pytest -q` | automated tests | yes |
| `python case_study/hunt_case_study.py` | rebuild the one-player example from saved predictions | yes (rewrites the files in `case_study/`) |

---

## Data sources, references and acknowledgments

**Data (all from nflverse, accessed through the `nflreadpy` Python package):**

- nflreadpy: <https://github.com/nflverse/nflreadpy> (`load_player_stats(..., summary_level="week")`, `load_schedules`, `load_pbp`)
- nflverse data releases: <https://github.com/nflverse/nflverse-data>
- nflverse project / data dictionaries: <https://nflreadr.nflverse.com/>
- nflfastR (play-by-play data and `desc` field): <https://www.nflfastr.com/>

The 2022-2025 data used in the experiment is cached in `data/raw/`, because nflverse may revise historical data.

**Data attribution and license.** This project uses data from the [nflverse](https://github.com/nflverse) project
(player statistics, schedules and play-by-play descriptions, accessed through `nflreadpy`). The `nflverse-data`
repository, which hosts these data releases, is licensed under the
[Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
(see its [`LICENSE.md`](https://github.com/nflverse/nflverse-data/blob/master/LICENSE.md)). In keeping with that
license, we credit nflverse as the source, link to the license, and indicate that the data were modified: the cached
files in `data/raw/` are the 2022-2025 nflverse weekly player-stats and schedule tables as downloaded, plus a reduced
play-by-play table (only game/play ids, season/week, play type, description and rusher/receiver ids), and
`data/processed/` contains features, labels and text windows derived from them. The CC BY 4.0 license applies to the
nflverse data, **not** to this repository's code, and no endorsement by nflverse or the NFL is implied.

*What was verified:* that the `nflverse-data` repository's license file is CC BY 4.0 and that the files redistributed here
(weekly player stats, schedules, and play-by-play text from `load_player_stats`, `load_schedules` and `load_pbp`) come
from nflverse. *Not verified:* a dataset-by-dataset license check (the license page of each individual release), and
whether any third-party rights exist in the underlying NFL play descriptions beyond the CC BY 4.0 grant. Other nflverse
datasets may carry different terms; none are intentionally included here. Check the nflverse documentation linked
above before reusing the data outside this course project.

**Software:** [scikit-learn](https://scikit-learn.org/), [PyTorch](https://pytorch.org/), [Polars](https://pola.rs/),
[pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [matplotlib](https://matplotlib.org/),
[seaborn](https://seaborn.pydata.org/), [pytest](https://pytest.org/).

**Academic references and acknowledgments: [MANUAL INPUT NEEDED].** No papers, textbooks, instructors, collaborators
or tools beyond the software above are recorded in the repository, so none are listed. Add any course readings you
cite in the final papers and presentations, and any acknowledgments or disclosures required by your course policy.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `[error] Refusing to run --prepare-data ...` | Intentional: you are in a checkout that holds the frozen experiment. Use the separate clone described in "Train from scratch". |
| `FrozenArtifactsChanged: Saved artifacts no longer match results/final_experiment_manifest.json` | A model or results file was changed (retrained, edited, or line endings converted). Restore it with `git checkout -- models results` and re-run. |
| `MissingArtifactsError ... Required Phase 1-4 artifacts are missing` | The clone is incomplete (models/data are part of the repository): `git status`, `git pull`, or re-clone. |
| `ResultsConflict` | The new predictions differ from `final_test_results.json` (the final evaluation is write-once). This means the models or inputs are not the frozen ones. |
| `ModuleNotFoundError: No module named 'src'` / `'polars'` | Run commands from the repository root with the virtual environment active. |
| scikit-learn pickle / version warnings or errors when loading `.joblib` | Install the pinned versions: `python -m pip install -r requirements.txt`. |
| `--check-data` fails with a download error | It needs internet access; it is optional and not needed for any result. |
| Fontconfig / matplotlib cache warnings | Harmless; they only mean the matplotlib font cache is being built (set `MPLCONFIGDIR` to a writable folder to silence them). |
