# Fantasy Football Role Prediction

**Detecting emerging fantasy football player roles with NLP and neural networks: will an NFL running back, wide receiver or tight end have an *Increasing*, *Stable* or *Decreasing* offensive role in his next game?**

**Authors:** Braxton Edwards and Peyton Boxx

Repository: <https://github.com/A02368805/FantasyFootballRolePrediction>

## Overview

Fantasy football decisions depend on spotting players whose workload is about to grow or shrink before the box score
shows it. This project predicts the **direction of change of a player's offensive role** in his team's next scheduled
game, using two kinds of evidence:

- **Statistics:** the player's recent weekly numbers (carries, targets, yards, fantasy points, and so on).
- **Natural language:** the play-by-play descriptions of the plays he was involved in, processed with an NLP pipeline.

Seven models were trained on 2022-2023, tuned on 2024, **frozen**, and scored **once** on the untouched 2025 season:
a majority-class baseline, three logistic regressions (statistics only, text only, combined) and three PyTorch neural
networks (statistics MLP, text-embedding network, two-branch combined network).

**Research questions**

- **RQ1.** Can past statistics and/or past play-by-play text predict next-game role change better than a
  majority-class baseline?
- **RQ2.** Does adding NLP features from play descriptions improve on statistics alone? (primary comparison)
- **RQ3.** Do neural networks improve on their logistic-regression counterparts?

**Short answers (2025 test season, details in [Results](#results)):** all trained models beat the baseline, but
absolute performance is modest (best macro F1 0.445); the TF-IDF and learned-embedding text features evaluated here
added no measurable gain over statistics; and the neural networks, as configured here, did not beat logistic
regression. These conclusions apply to the specific features, models and data of this study, not to NLP or neural
approaches in general.

This repository is a research artifact: code, cached input data, the seven frozen models, an experiment manifest,
all results and graphs, and an automated test suite. It is not a deployed application.

## Contents

1. [Quick start: reproduce the final results (no retraining)](#quick-start-reproduce-the-final-results-no-retraining)
2. [Requirements and installation](#requirements-and-installation)
3. [Included data, models and results](#included-data-models-and-results)
4. [Reproducing the frozen results in detail](#reproducing-the-frozen-results-in-detail)
5. [Train from scratch](#train-from-scratch)
6. [Visualizations](#visualizations)
7. [Tests](#tests)
8. [Data sources and preparation](#data-sources-and-preparation)
9. [Method](#method)
10. [Results](#results)
11. [Limitations and future work](#limitations-and-future-work)
12. [Repository structure and command reference](#repository-structure-and-command-reference)
13. [References and acknowledgments](#references-and-acknowledgments)
14. [Troubleshooting](#troubleshooting)

Phase-by-phase technical record with every number: [`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md).

---

## Quick start: reproduce the final results (no retraining)

Everything needed is in the repository (frozen models, cached data, results, graphs). After `pip install` no GPU,
account or internet access is needed. Python 3.11 is required for the verified setup (see
[Requirements](#requirements-and-installation)).

```bash
git clone https://github.com/A02368805/FantasyFootballRolePrediction.git
cd FantasyFootballRolePrediction

python3.11 -m venv .venv
source .venv/bin/activate                # Windows (not tested): .venv\Scripts\activate
python -m pip install -r requirements.txt

python main.py --freeze-experiment       # verifies the 7 model files against the SHA-256 manifest (about 15 s)
python main.py --evaluate-test           # re-scores the 7 FROZEN models on the 2025 test set (about 20 s, CPU)
python -m pytest -q                      # optional: 224 tests (10-120 s, see "Tests")
```

**Received the project as a ZIP archive?** Extract it, open a terminal in the extracted project directory (the folder
that contains `main.py` and `requirements.txt`), and skip the `git clone` and `cd` commands above. Start at
`python3.11 -m venv .venv`. All other commands are identical. Git commands elsewhere in this README (such as
`git checkout`) only work in a Git clone; see the restoration note below.

Expected outcome of `--evaluate-test`: the line `evaluation: reproduced_identical_predictions` and the metrics in
the [results table](#final-test-results-2025) (for example `Statistics-only LR 0.4446`, `Combined LR 0.4438`,
`Combined NN 0.4016` macro F1).

- Nothing is retrained. The command re-runs inference on the saved weights.
- It rewrites the `results/final_test_*` files and the `final_test_*.png` graphs with identical content, except the
  timestamp, environment and history fields of `results/final_test_results.json`. To restore the original file in a
  Git clone: `git checkout -- results/final_test_results.json`. `git checkout` and other Git-based restoration commands
  only work in a Git clone; if you are running from an extracted ZIP archive, restore the original files by extracting
  a fresh copy of the archive.
- To view the graphs without running anything, open the PNG files in `results/graphs/`
  (see [Visualizations](#visualizations)).
- To train new models instead, do **not** run the training commands in this checkout. Follow
  [Train from scratch](#train-from-scratch).

---

## Requirements and installation

| Item | Requirement |
|---|---|
| Python | **3.11** (verified with CPython 3.11.18). Other versions are untested. |
| Operating system | Verified on **macOS arm64 (Apple M4)**. Linux, Windows and Intel Macs are untested (see the table below). |
| Hardware | CPU only is sufficient. Verified on a 10-core Apple M4 with 16 GB RAM. No GPU or CUDA is needed. The original networks were trained on Apple Silicon MPS; `--device cpu` forces CPU. |
| Disk | About 14 MB for the repository (data, models, results). The virtual environment is about 1.5 GB (`torch` is most of it). |
| Internet | Only for `pip install`. Evaluation and tests use the committed caches and never download. Only `--check-data`, `--refresh-data`, or a from-scratch run with an empty `data/raw/` need internet. |

**Create and activate a virtual environment, then install the pinned dependencies:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows (not tested): .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Run every command from the repository root with the environment active.

### Library versions

[`requirements.txt`](requirements.txt) pins the exact versions of the original run: `numpy 2.4.6`, `pandas 3.1.1`,
`polars 2.1.0` (`rtcompat` build), `scikit-learn 1.9.1`, `torch 2.15.0`, `joblib 1.6.0`, `matplotlib 3.11.2`,
`seaborn 0.13.2`, `nflreadpy 0.1.5`, `scipy 1.17.1`, `pytest 9.2.0`. They are also recorded in
`results/final_experiment_manifest.json`. The saved `.joblib` baselines are scikit-learn pickles, so **keep
scikit-learn at 1.9.1** if you change anything else.

| Environment | Python | Result |
|---|---|---|
| Pinned `requirements.txt`, macOS arm64, fresh virtual environment | 3.11.18 | **Verified:** full test suite 223 passed, 1 skipped, 0 failed (the skipped test is sandbox-dependent, see [Tests](#tests)); `--freeze-experiment` OK; `--evaluate-test` reproduced identical predictions |
| Same file with newer polars 2.2.0 / pandas 3.1.2, macOS arm64 | 3.11.18 | **Verified:** same test outcome; identical predictions CSV, examples and graphs |
| Python 3.12 / 3.13 | - | Not verified |
| Linux, Windows | - | Not verified |
| macOS on Intel (x86_64) | 3.11 / 3.13 | **Not supported by the pinned requirements:** `pip` reported `No matching distribution found for torch==2.15.0` (PyPI publishes no `torch` newer than 2.2.2 for Intel Macs). A quick attempt with `torch==2.2.2` and `numpy==1.26.4` did not resolve; no other workaround was tested. |

`.gitattributes` marks the models, data and hashed JSON results as binary/unconverted so that Git never changes their
line endings and breaks the SHA-256 checks. This was verified on macOS only.

---

## Included data, models and results

The repository is self-contained for evaluation:

| Path | Contents |
|---|---|
| `data/raw/` | Cached nflverse downloads for 2022-2025 (player stats, schedules, reduced play-by-play text). nflverse can revise historical data, so the exact inputs of the experiment are kept. |
| `data/processed/` | Train / validation / test tables, text windows and `preparation_report.json`. |
| `models/` | The seven **frozen** models: `baseline_{dummy,stats,text,combined}.joblib`, `neural_{stats,text,combined}.pt`, and `neural_*_meta.json`. Under 1 MB in total. Preprocessing (imputer, scaler, TF-IDF, vocabulary) is stored inside each model file. |
| `results/` | Frozen manifest, final test results, predictions, example predictions, phase results and all graphs. |

---

## Reproducing the frozen results in detail

This path **uses the original saved models** and never retrains. It is the only way to reproduce the reported numbers
exactly; retraining on another machine produces different weights and hashes (see
[Train from scratch](#train-from-scratch)).

```bash
python main.py --freeze-experiment   # step 1: verify models + stored results against results/final_experiment_manifest.json
python main.py --evaluate-test       # step 2: one inference pass of the 7 frozen models on 2025, metrics, bootstraps, graphs
```

What `--evaluate-test` does, in order:

1. Verifies the SHA-256 of all seven model files and the two phase results files against the manifest (before opening any 2025 file).
2. Re-computes each model's 2024 validation metrics from the saved weights and requires them to equal the stored ones exactly.
3. Opens the 2025 files, hashes them and validates them (2,889 rows, season 2025 only, unique keys, valid labels, and so on).
4. Rebuilds the 2025 features, labels and text windows from the cached raw data and requires them to equal the saved test files (and re-runs the no-future-data truncation tests).
5. Runs the seven models on CPU with `fit`/`train` patched to raise, then verifies the weights and files are unchanged.
6. Writes metrics, player-clustered bootstraps, predictions, examples and graphs. The evaluation is **write-once**: if predictions or test-file hashes ever differ from the stored ones it raises `ResultsConflict` instead of overwriting.

### Experiment integrity

- **The models were frozen before the first 2025 evaluation.** `results/final_experiment_manifest.json` records the
  SHA-256 of the seven models and the stored phase results, with `test_data_opened_during_freeze: false`. The 2025 test
  set was first scored afterwards (history entry `first_evaluation` in `results/final_test_results.json`).
- **Later entries in `evaluation_history` are verification re-runs only.** Each reproduced identical predictions. They
  were run to confirm reproducibility (including in a separate copy of the project files and in a second library
  environment), not to select, tune or change anything. A fresh `git clone` of the GitHub repository could not be used
  for the final end-to-end run because of temporary-directory permission errors in the verification environment, so
  that run used a downloaded copy of the repository files (about 14 MB, 93 files). That the repository is public and
  reachable was checked separately.
- **The isolated CPU retraining was also a reproducibility check only.** It was done in a separate scratch copy with a
  new manifest, never in the frozen artifacts. No model, hyperparameter, label definition, split or architecture of the
  original experiment was changed, and the results reported here are the original ones.
- The reference model (Combined LR, highest validation macro F1) was declared before the test set was opened. Test
  results were not used to improve any model.

You can also hash the files yourself and compare with the manifest:

```bash
shasum -a 256 models/*.joblib models/*.pt      # Linux: sha256sum ...
python - <<'EOF'
import json; m = json.load(open("results/final_experiment_manifest.json"))
for k, v in m["artifacts"]["models"].items(): print(v["sha256"], v["path"])
EOF
```

Optional independent audit (read-only, writes nothing): `python case_study/verify_rebuild.py` rebuilds the 2025
features, labels and text windows in memory, re-runs the frozen models and compares everything with the committed files.

---

## Train from scratch

Training new models produces **new** weights and hashes. It must never be done inside a checkout that holds the frozen
experiment: `main.py` **refuses** `--prepare-data`, `--train-baselines` and `--train-neural` (without `--output-dir`)
while `results/final_experiment_manifest.json` exists, and tells you what to do instead. Use a separate copy. If you
received the project as a ZIP archive, extract a second, fresh copy into a new folder (for example `ffrp_scratch`) and
start at the `python3.11 -m venv` line instead of cloning:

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

- `--prepare-data` uses the cached `data/raw/*.parquet`; nothing is downloaded. Add `--refresh-data` only if you want
  to re-download from nflverse. A fresh 2024 download made during verification was **not** identical to the cached file:
  the counting statistics (`carries`, `targets`, `receptions`) matched on every row, but metadata had been revised
  (`position` labels, mostly of non-skill positions, on 429 rows, plus display names and URLs). nflverse can change
  historical data at any time, so a refresh may change the datasets and results.
- `--device` accepts `auto` (Apple MPS if available, else CPU), `cpu` or `mps`. A run that fails on MPS is restarted on CPU.
- To cross-check the neural networks on CPU **without leaving the checkout**:
  `python main.py --train-neural --device cpu --output-dir /some/scratch/dir` (allowed; it never touches `models/` or `results/`).

### What differs when you retrain

| Component | Expectation |
|---|---|
| Data preparation | **Identical.** `--prepare-data` regenerated `train/validation/test/text_*.parquet` and `preparation_report.json` byte-identical to the committed files. |
| Logistic-regression baselines | **Same metrics and same selected hyperparameters.** Two of the `.joblib` files are not byte-identical because pickles serialize differently, so never compare model hashes across training runs. |
| Neural networks | **Will differ.** The original networks were trained on Apple MPS, whose embedding backward pass has no deterministic kernel. CPU training with the same seeds differed by up to 0.024 macro F1. Seed-to-seed standard deviation is 0.001-0.011. Differences below about 0.02 macro F1 between single runs should not be interpreted. Other BLAS libraries or CPU architectures could also change low-order digits; this was not tested. |
| Frozen-model evaluation | **Deterministic** (CPU inference of unchanged weights). Identical labels, probabilities and graphs on the original and on a newer library set. |

Measured in an isolated scratch copy (pinned environment, CPU only, all commands above executed):

| Test macro F1 (2025) | Frozen original (MPS-trained) | From-scratch run (CPU) |
|---|---|---|
| Statistics-only LR / Text-only LR / Combined LR | 0.4446 / 0.4077 / 0.4438 | 0.4446 / 0.4077 / 0.4438 (identical) |
| Statistics-only MLP | 0.4244 | 0.4172 |
| Text-only NN | 0.3642 | 0.3884 |
| Combined NN | 0.4016 | 0.4176 |

The scratch evaluation was a reproducibility check only; nothing was selected or changed because of it. Because the
networks differ between runs, the neural-versus-logistic-regression gaps change somewhat in a from-scratch run, so read
a rerun through the seed and device noise bands above rather than as a second independent test result.

### Approximate runtimes (Apple M4, 10 cores, 16 GB, CPU unless stated)

| Task | Time |
|---|---|
| `pip install -r requirements.txt` | 0.5-3 min (network dependent; torch is the largest download) |
| `python -m pytest -q` | 10-120 s, depending on hardware and cache initialization (a fresh-environment run took 92 s) |
| `--freeze-experiment` (verification) | about 15 s |
| `--evaluate-test` | about 20 s |
| `--prepare-data` (cached raw data) | about 10 s |
| `--train-baselines` | about 20 s |
| `--train-neural --device cpu` (3 networks, grid + 3 seeds) | about 9 min (the original run took about 11 min on Apple MPS) |

---

## Visualizations

All graphs are committed in `results/graphs/`, so you can open them without running anything. They are regenerated by
the command in parentheses; the final-test graphs are rewritten identically by `--evaluate-test`.

| File | Shows |
|---|---|
| `final_test_macro_f1.png` | **Final** 2025 macro F1 per model with 95% bootstrap intervals (`--evaluate-test`) |
| `final_test_accuracy.png` | 2025 accuracy per model |
| `final_test_validation_vs_test_macro_f1.png` | 2024 validation versus 2025 test macro F1 |
| `final_test_confusion_matrices.png` | 2025 confusion matrices of the 7 models |
| `final_test_per_class_f1.png` | 2025 per-class F1 |
| `final_test_increasing_precision_recall.png` | 2025 Increasing-class precision, recall and F1 |
| `final_test_prediction_distribution.png` | Actual versus predicted class counts, 2025 |
| `neural_vs_baselines_macro_f1.png`, `..._accuracy.png`, `..._per_class_f1.png` | Validation comparison of all 7 models (`--train-neural`) |
| `neural_loss_curves.png`, `neural_epoch_histories.png`, `neural_confusion_matrices.png` | Network training curves and validation confusion matrices |
| `baseline_validation_macro_f1.png`, `..._accuracy.png`, `..._confusion_matrices.png`, `..._predicted_label_distribution.png` | Validation results of the baselines (`--train-baselines`) |
| `observations_by_season.png`, `label_distribution.png`, `avg_opportunities_by_position.png` | Dataset description (`--prepare-data`) |
| `top_targets_2024.png` | 2024 top-targets chart from the optional `--check-data` smoke test |

![Final test macro F1](results/graphs/final_test_macro_f1.png)

---

## Tests

```bash
python -m pytest -q           # all tests, offline, no internet or GPU needed
python -m pytest -q -rs       # also show why a test was skipped
```

224 tests are collected.

- **Full-suite result that was verified:** 223 passed, 1 skipped, 0 failed, in a fresh virtual environment with the
  pinned requirements (a sandboxed shell that does not allow Git to create a repository).
- **The one skipped test**, `test_git_info_lists_dirty_files_with_intact_names`, creates a scratch Git repository and
  skips itself when Git cannot write one. It is therefore not counted among the verified passes of the full-suite run.
  It is expected to pass in an environment where Git can create a repository (so such a run should show "224 passed"),
  but a full 224-of-224 run was not part of the recorded verification, so treat that outcome as expected rather than
  verified.
- Expect "223 passed, 1 skipped" in a restricted environment and "224 passed" otherwise.

The tests use tiny hand-written fixtures to check logic only; they are never used to produce data, graphs or results.
They cover data loading and caching, cleaning, next-game lookup, labels, rolling features and the leakage detector, text
cleaning, masking and windows, the scikit-learn and PyTorch pipelines, metrics and bootstraps, the frozen-evaluation
safeguards (hash mismatch, training guard, write-once results) and the frozen-artifact overwrite guard.

---

## Data sources and preparation

**Source.** All data come from [nflverse](https://github.com/nflverse), accessed through the `nflreadpy` package:
weekly player statistics (`load_player_stats(..., summary_level="week")`), schedules (`load_schedules`) and
play-by-play (`load_pbp`) for the 2022-2025 regular seasons. Each season is cached as Parquet in `data/raw/`.

**Preparation** (`python main.py --prepare-data`, counts from `data/processed/preparation_report.json`):

| Stage | Rows |
|---|---|
| Raw player-weeks | 75,879 |
| Removed: non-regular-season (3,422), non-RB/WR/TE (51,571) | 20,886 remain |
| Excluded: fewer than 3 games of history (3,966), gap or team change inside the window (3,463) | 13,457 model-ready |
| Unlabeled: season end (845), no stats in the next scheduled game (1,430) | **11,182 labeled** |

- Regular season only; RB/WR/TE only; rows with invalid required values and duplicate player-games are removed (0 such
  rows were found in this data). Optional missing values stay missing and are never imputed with 0 during preparation.
- `opportunities = carries + targets`. The next game is the team's next *scheduled* game (bye weeks skipped); a
  player's next appearance is never assumed to be the next team game.
- If the player has no stats record in the next scheduled game (inactive, traded, season ended), the label is *missing*
  (never assumed Decreasing) and the row is dropped. A recorded game with 0 carries and 0 targets is a valid 0.

**Chronological split.** Labels never cross a season boundary, and `chronological_split` asserts that the seasons are
disjoint and strictly ordered.

| Split | Seasons | Rows | Decreasing / Stable / Increasing |
|---|---|---|---|
| Train | 2022-2023 | 5,497 | 894 / 3,715 / 888 |
| Validation | 2024 | 2,796 | 438 / 1,884 / 474 |
| Test | 2025 | 2,889 (382 players) | 404 / 2,025 / 460 |

---

## Method

Full details, with every number, are in [`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md).

### Role-change label (experimental, not an official NFL role)

```
baseline  = average opportunities over the last 3 games (current game included)
change    = next_game_opportunities - baseline
threshold = max(3.0, 0.30 * baseline)

change >=  threshold -> Increasing
change <= -threshold -> Decreasing
otherwise            -> Stable
```

### Statistical features and feature engineering

- **11 statistical features:** `carries`, `targets`, `opportunities`, `target_share` (current game) and trailing
  3-game averages (current game included) of `opportunities`, `carries`, `targets`, `receptions`, `rushing_yards`,
  `receiving_yards` and `fantasy_points_ppr`.
- Windows are strict: three consecutive team games within one season for the same team. Rows without such a window are
  not model-ready.
- **Future-information safety:** only `FEATURE_COLUMNS` can reach a model; next-game and label columns are audit
  columns. A truncation test (delete all later games, recompute, require identical earlier features) runs on every data
  preparation and again inside `--evaluate-test`.

### NLP methods and text processing

- Play-by-play `desc` text. A run is attributed to `rusher_player_id` and a pass to `receiver_player_id` (official ids,
  never names).
- A player's text for one row is the concatenation of his play descriptions over the same strict 3-game window as the
  statistics. The next game is never included (verified by a no-future-text test).
- **Cleaning:** game clock removed, jersey numbers and player names masked, lowercase; football words and team
  abbreviations kept. The masking was audited on all 125,861 run/pass plays: 0 leftover jersey tokens, 0 leftover
  initial-plus-surname, 4 own-surname survivors (0.003%).
- **TF-IDF** (fixed, not tuned): unigrams and bigrams, `min_df=5`, `max_features=5000`, `sublinear_tf`, fit on training
  rows only (vocabulary 1,332 terms).
- **Neural text input:** lowercase alphabetic tokens, vocabulary built from training text only (367 tokens), most recent
  512 tokens, learned 128-dimensional embeddings with masked mean pooling.
- Empty text windows: 2.3% (train), 3.4% (validation), 4.1% (test).

### Baseline models

`DummyClassifier(most_frequent)` and three `LogisticRegression` pipelines (lbfgs, `max_iter=2000`, seed 42) on
statistics only (median imputation + standard scaling), TF-IDF only, and both together. Grid `C in {0.01, 0.1, 1, 10}`
x `class_weight in {None, balanced}`, selected by **validation macro F1 only**; the models stay fit on 2022-2023.
Selected: Statistics LR `C=10`, Text LR `C=0.01`, Combined LR `C=0.01` (all `balanced`).

### Neural network architectures (`src/neural_network.py`)

| Model | Layers | Parameters |
|---|---|---|
| Statistics-only MLP | 11 -> Linear 64, ReLU, Dropout 0.2 -> Linear 32, ReLU -> Linear 3 | 2,947 |
| Text-only NN | Embedding(367, 128) -> Dropout 0.2 -> masked mean pooling -> Linear 64, ReLU, Dropout 0.2 -> Linear 3 | 55,427 |
| Combined NN | Statistics branch (11 -> 64 -> 32) and text branch (embedding, masked mean, Linear 64) concatenated (96) -> Linear 32, ReLU, Dropout 0.2 -> Linear 3 | 61,283 |

The combined network is trained end to end with one loss; it is not an average of the other two models.

### Training and evaluation methodology

- **Training:** cross-entropy loss (class-weighted when `balanced`, weights `n / (3 * class count)` from the training
  labels), Adam, weight decay 1e-4, batch size 64, at most 150 epochs, **early stopping on validation loss** (patience 8,
  best weights restored). Class weighting matters because of class imbalance: without it the networks collapse toward
  the majority class (validation macro F1 0.27-0.31 versus 0.36-0.42 with balanced weights).
- **Tuning:** a grid of 4 configurations per network (learning rate {1e-3, 3e-4} x class weight {none, balanced}),
  selected on validation macro F1. Selected: Statistics MLP lr 3e-4, Text NN lr 3e-4, Combined NN lr 1e-3 (all
  balanced). Architecture, dropout, batch size and weight decay are fixed.
- **Seeds:** seed 42 gives the saved checkpoints and the primary numbers. Seeds 43 and 44 were used only to measure
  stability, never to choose a model.
- **Preprocessing is fit on training data only:** imputers, scalers, the TF-IDF vocabulary and IDF, and the neural
  vocabulary. This is checked, not assumed: `--freeze-experiment` refits every one on the training rows and requires
  equality with the saved artifacts.
- **Test-set discipline:** the 2025 split was not used for training, tuning, early stopping, seed or checkpoint choice,
  or model selection. The final evaluation is one inference pass with training patched to raise.
- **Metrics:** macro F1 (primary), accuracy, macro and per-class precision, recall and F1, confusion matrices,
  validation-versus-test comparison, and a player-clustered paired bootstrap (1,000 resamples, seed 42; players, not
  rows, are resampled because a player contributes many rows).

**Why macro F1 and not accuracy.** The classes are imbalanced (Stable is about 67-70% of every split). A classifier
that always answers "Stable" scores **0.7009 accuracy** on the 2025 test set while never detecting a single Increasing
or Decreasing role (macro F1 **0.2747**). The best learned model has *lower* accuracy (0.534) but a much higher macro F1
(0.445) because it finds minority-class players. Macro F1 gives the three classes equal weight, and the question of
interest (will a role grow or shrink?) is about the minority classes.

---

## Results

All numbers are read from `results/final_test_results.json`, `results/baseline_results.json` and
`results/neural_results.json`. Intervals are player-clustered 95% bootstrap intervals that capture test-player sampling
variability only (not retraining or label-definition variability).

### Final test results (2025)

n = 2,889: 404 Decreasing / 2,025 Stable / 460 Increasing.

| Model | Macro F1 [95% CI] | Accuracy | Macro precision | Macro recall | F1 Decr / Stable / Incr |
|---|---|---|---|---|---|
| Majority-class dummy | 0.2747 [0.269, 0.280] | 0.7009 | 0.2336 | 0.3333 | 0.000 / 0.824 / 0.000 |
| Statistics-only LR | **0.4446** [0.422, 0.469] | 0.5344 | 0.4466 | 0.4947 | 0.365 / 0.669 / 0.300 |
| Text-only LR (TF-IDF) | 0.4077 [0.385, 0.431] | 0.5763 | 0.4173 | 0.4273 | 0.296 / 0.732 / 0.195 |
| Combined LR (stats + TF-IDF) | 0.4438 [0.421, 0.466] | 0.5427 | 0.4462 | 0.4895 | 0.356 / 0.682 / 0.293 |
| Statistics-only MLP | 0.4244 [0.401, 0.449] | 0.4953 | 0.4491 | 0.5031 | 0.370 / 0.625 / 0.278 |
| Text-only NN (embeddings) | 0.3642 [0.345, 0.385] | 0.4403 | 0.4023 | 0.4342 | 0.314 / 0.582 / 0.197 |
| Combined NN (stats + text) | 0.4016 [0.379, 0.425] | 0.4732 | 0.4421 | 0.4954 | 0.368 / 0.601 / 0.235 |

Ranking by test macro F1 is descriptive only: nothing was selected from it. Combined LR had been declared the reference
model from validation before the test set was opened; on test it performs comparably to Statistics LR.

### Validation (2024) versus test (2025)

| Model | Val macro F1 | Test macro F1 | Change | Val accuracy | Test accuracy |
|---|---|---|---|---|---|
| Majority-class dummy | 0.2684 | 0.2747 | +0.0063 | 0.6738 | 0.7009 |
| Statistics-only LR | 0.4234 | 0.4446 | +0.0213 | 0.5182 | 0.5344 |
| Text-only LR (TF-IDF) | 0.4223 | 0.4077 | -0.0146 | 0.5812 | 0.5763 |
| Combined LR (stats + TF-IDF) | 0.4267 | 0.4438 | +0.0171 | 0.5207 | 0.5427 |
| Statistics-only MLP | 0.4168 | 0.4244 | +0.0076 | 0.4832 | 0.4953 |
| Text-only NN (embeddings) | 0.3683 | 0.3642 | -0.0042 | 0.4356 | 0.4403 |
| Combined NN (stats + text) | 0.4073 | 0.4016 | -0.0057 | 0.4678 | 0.4732 |

### Paired comparisons on the test set (macro F1 difference A - B)

| A vs B | Difference [95% CI] | Reading |
|---|---|---|
| Combined LR vs Statistics LR | -0.0008 [-0.0130, +0.0105] | interval includes 0 (the TF-IDF text features added no measurable gain) |
| Text LR vs Statistics LR | -0.0369 [-0.0633, -0.0133] | excludes 0 (Statistics LR higher) |
| Statistics MLP vs Statistics LR | -0.0203 [-0.0360, -0.0042] | excludes 0 (LR higher) |
| Text NN vs Text LR | -0.0436 [-0.0655, -0.0209] | excludes 0 (LR higher) |
| Combined NN vs Combined LR | -0.0422 [-0.0593, -0.0244] | excludes 0 (LR higher) |
| Combined NN vs Statistics MLP | -0.0228 [-0.0350, -0.0098] | excludes 0 (Statistics MLP higher) |

Six comparisons are reported without multiple-comparison correction. The intervals do not include training randomness:
the networks are single seed-42 checkpoints.

### Seed stability of the neural networks (validation, seeds 42 / 43 / 44)

| Model | Macro F1 by seed | Mean ± std |
|---|---|---|
| Statistics-only MLP | 0.4168 / 0.4187 / 0.4179 | 0.4178 ± 0.0009 |
| Text-only NN | 0.3683 / 0.3904 / 0.3822 | 0.3803 ± 0.0111 |
| Combined NN | 0.4073 / 0.4045 / 0.4099 | 0.4072 ± 0.0027 |

Full tables (per-class precision and recall, confusion matrices, tuning grids, bootstraps) are in
[`docs/TECHNICAL_DETAILS.md`](docs/TECHNICAL_DETAILS.md) and the JSON files in `results/`.

### Key findings

1. **Every trained model beats the majority-class baseline on macro F1** (0.364-0.445 versus 0.275), but absolute
   performance is modest: the best model reaches macro F1 0.445 and Increasing-class F1 at most 0.300.
2. **Adding the text features evaluated here (TF-IDF unigrams and bigrams, and learned embeddings, built from each
   player's own run and target play descriptions) did not measurably help.** Combined LR versus Statistics LR is
   -0.0008 macro F1 (95% interval [-0.013, +0.011], includes 0). Text-only LR is clearly above the baseline and matched
   Statistics LR on the 2024 validation set (0.4223 versus 0.4234), but fell behind on the 2025 test set (0.4077 versus
   0.4446; difference -0.037, interval excludes 0). This does not show that other NLP approaches (for example
   pretrained language models or richer text) could not help.
3. **Neural networks did not beat logistic regression.** Each network is below its LR counterpart (statistics MLP
   -0.020, text NN -0.044, combined NN -0.042 macro F1; all intervals exclude 0), on both validation and test.
4. **Accuracy is misleading here.** The majority-class baseline has the highest accuracy (0.701) and the lowest macro F1
   (0.275).
5. **Increasing is the hardest class** for every model (precision 0.19-0.27 for the six trained models, against a 15.9%
   base rate).
6. **Validation and test performance were broadly consistent, with no model experiencing a decrease greater than 0.015
   macro F1.**
7. The models act largely as a usage-level heuristic: for the 829 test rows with a 3-game average of at least 8
   opportunities, Combined LR predicts Stable for only 3 of them.

These are modest and partly negative results and are reported as such.

### Example predictions and case study

Precomputed outputs of the frozen models on the 2025 test set; nothing is run or retrained to produce them.

- `results/final_test_predictions.csv`: every 2025 test row with the actual label and all seven models' predicted labels
  and class probabilities (search this file for individual players).
- `results/final_test_examples.json`: 10 real-player examples chosen by a fixed, pre-declared, non-cherry-picked
  procedure (the shortfall is documented in the file).
- `case_study/`: a one-player walk-through (Kareem Hunt, KC, 2025) built from the saved predictions:
  `hunt_case_study.png`, `hunt_predictions_by_week.csv` and the read-only script `hunt_case_study.py`. After week 11
  his 3-game average was 12.7 opportunities and he had 33 in week 12 (Increasing); five of six models predicted
  Increasing. This is an illustrative single-player example, not additional evidence of model quality.

![Hunt case study](case_study/hunt_case_study.png)

---

## Limitations and future work

**Limitations**

- The labels are **experimental**: usage changes depend on game script, opponent, injuries and pace, not only on a
  "role". The `3.0` floor dominates for low-volume players and the 30% rule for high-volume players, and the classes
  are imbalanced.
- Strict windows and the next-game requirement exclude traded players and players with injury gaps, so the dataset
  over-represents healthy regulars; rookies need 3 games of history.
- **The text features evaluated here (TF-IDF and learned embeddings) showed no measurable extra signal over
  statistics**, and the two describe the *same plays*, so they overlap. This does not rule out other text methods.
  Numbers (yardage) are dropped by the token pattern; team abbreviations stay in the text, so team identity can leak into
  text models; documents contain only the player's own run and target plays (no routes, snaps, quarterback, defense or
  game context); 2-4% of windows are empty.
- **The neural networks did not beat logistic regression**, but only learning rate and class weighting were searched
  (architecture, dropout, batch size, weight decay, vocabulary and sequence length were fixed), so this does not show
  that no neural architecture could help. Neural results are single seed-42 checkpoints trained on MPS; CPU retraining
  differs by up to 0.024 macro F1.
- One validation season was used for tuning and early stopping (validation scores are slightly optimistic) and one test
  season for the final evaluation. Bootstrap intervals reflect test-player sampling only, and six paired comparisons
  are uncorrected.
- The models are largely a usage-level, regression-to-the-mean heuristic: they almost never predict Stable for
  high-volume players, so Increasing precision is only about 0.26 (base rate 0.16).
- The 2025 data has now been used; any further modelling must treat it as seen and use a new holdout.

**Future work (not done here)**

- Add snap counts, routes, depth-chart and injury information, and game-context features; consider a continuous target
  (change in opportunities) instead of three bins; try other label thresholds as sensitivity analyses.
- Use pretrained language representations and richer text (including numeric yardage); evaluate on more seasons with
  rolling-origin validation; tune neural architectures with a proper nested validation scheme; report seed variation for
  the final test.

---

## Repository structure and command reference

```
README.md                    this file
docs/TECHNICAL_DETAILS.md    phase-by-phase technical record (Phases 1-5, all numbers)
requirements.txt             pinned dependencies
pytest.ini                   test configuration
main.py                      command-line entry point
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

data/raw/                    cached nflverse inputs (player stats, schedules, play-by-play text), 2022-2025
data/processed/              train/validation/test splits, text windows, preparation_report.json
models/                      the 7 FROZEN models: baseline_{dummy,stats,text,combined}.joblib,
                             neural_{stats,text,combined}.pt and neural_*_meta.json
results/
  final_experiment_manifest.json   frozen models, configurations, SHA-256 hashes, environment
  final_test_results.json          2025 metrics, bootstraps, validation-vs-test, test-file hashes, checks
  final_test_predictions.csv       every 2025 row with all 7 models' predictions and probabilities
  final_test_examples.json         real-player example predictions + shortfall report
  baseline_results.json            Phase 3 settings, tuning grids, validation metrics, audits
  neural_results.json              Phase 4 settings, grids, seeds, validation metrics, comparisons
  graphs/                          all PNG charts (see Visualizations)
case_study/                  one-player example (Kareem Hunt): script, CSV, figure; verify_rebuild.py (read-only audit)
```

| Command | Purpose | Safe in a checkout with the frozen models? |
|---|---|---|
| `python main.py --freeze-experiment` | Verify the frozen manifest (writes it only if absent) | yes |
| `python main.py --evaluate-test` | Re-score the frozen models on 2025 (write-once) | yes |
| `python main.py --train-neural --device cpu --output-dir DIR` | CPU cross-check of the networks into a scratch folder | yes |
| `python main.py --check-data` | Optional smoke test: downloads 2024 stats and rewrites `results/graphs/top_targets_2024.png`; needs internet; does not touch `data/raw/` | yes (needs internet) |
| `python main.py --prepare-data [--refresh-data]` | Rebuild data, features, labels, splits | **refused** (use a separate clone) |
| `python main.py --train-baselines [--refresh-data]` | Text features + 4 baselines | **refused** (use a separate clone) |
| `python main.py --train-neural [--device auto\|cpu\|mps]` | The 3 PyTorch networks | **refused** without `--output-dir` |
| `python -m pytest -q` | Automated tests | yes |
| `python case_study/hunt_case_study.py` | Rebuild the one-player example from saved predictions | yes (rewrites the files in `case_study/`) |
| `python case_study/verify_rebuild.py` | Read-only audit of the 2025 rebuild | yes |

---

## References and acknowledgments

**Data (all from nflverse, accessed through the `nflreadpy` Python package):**

- nflreadpy: <https://github.com/nflverse/nflreadpy>
- nflverse data releases: <https://github.com/nflverse/nflverse-data>
- nflverse documentation and data dictionaries: <https://nflreadr.nflverse.com/>
- nflfastR (play-by-play data and the `desc` field): <https://www.nflfastr.com/>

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

*What was verified:* that the `nflverse-data` repository's license file is CC BY 4.0 and that the files redistributed
here (weekly player stats, schedules, and play-by-play text from `load_player_stats`, `load_schedules` and `load_pbp`)
come from nflverse. *Not verified:* a dataset-by-dataset license check (the license page of each individual release),
and whether any third-party rights exist in the underlying NFL play descriptions beyond the CC BY 4.0 grant. Other
nflverse datasets may carry different terms; none are intentionally included here. Check the nflverse documentation
linked above before reusing the data.

**Software:** [scikit-learn](https://scikit-learn.org/) (logistic regression, TF-IDF, preprocessing, metrics),
[PyTorch](https://pytorch.org/) (neural networks), [Polars](https://pola.rs/) and [pandas](https://pandas.pydata.org/)
(data handling), [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/) (numerics),
[joblib](https://joblib.readthedocs.io/) (model persistence), [matplotlib](https://matplotlib.org/) and
[seaborn](https://seaborn.pydata.org/) (graphs), [pytest](https://pytest.org/) (tests).

**Acknowledgments.** Thanks to the nflverse and nflfastR communities for maintaining open football data, and to the
developers of the open-source libraries listed above.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `[error] Refusing to run --prepare-data ...` | Intentional: you are in a checkout that holds the frozen experiment. Use the separate clone described in [Train from scratch](#train-from-scratch). |
| `FrozenArtifactsChanged: Saved artifacts no longer match results/final_experiment_manifest.json` | A model or results file was changed (retrained, edited, or line endings converted). In a Git clone, restore it with `git checkout -- models results` and re-run; from an extracted ZIP archive, extract a fresh copy instead (Git commands do not work there). |
| `MissingArtifactsError ... Required Phase 1-4 artifacts are missing` | The copy is incomplete (models and data are part of the repository). In a Git clone: `git status`, `git pull`, or re-clone. From a ZIP archive: extract a fresh, complete copy. |
| `ResultsConflict` | The new predictions differ from `final_test_results.json` (the final evaluation is write-once). The models or inputs are not the frozen ones. |
| `ModuleNotFoundError: No module named 'src'` / `'polars'` | Run commands from the repository root with the virtual environment active. |
| scikit-learn pickle / version warnings or errors when loading `.joblib` | Install the pinned versions: `python -m pip install -r requirements.txt`. |
| `--check-data` fails with a download error | It needs internet access; it is optional and not needed for any result. |
| Fontconfig / matplotlib cache warnings | Harmless; they only mean the matplotlib font cache is being built (set `MPLCONFIGDIR` to a writable folder to silence them). |
