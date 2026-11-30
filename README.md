# Fantasy Football Role Prediction

One unified project for Natural Language Processing and Artificial Neural Networks courses.

**Goal:** predict whether an NFL RB, WR, or TE will have an *increasing*, *stable*, or *decreasing*
offensive role in their next game, using historical player statistics and natural-language features
from NFL play-by-play descriptions.

## Status

Working:

- Real-data smoke test (`--check-data`): 2024 weekly stats and a top-targets chart.
- Historical data preparation (`--prepare-data`): 2022-2025 weekly stats + schedules (cached as Parquet),
  cleaning, schedule-aware next-game lookup, rolling statistical features, experimental role-change labels,
  chronological train/validation/test splits, and three graphs.
- NLP text features and the first three traditional baselines (`--train-baselines`): play-by-play text windows,
  TF-IDF, a majority-class reference, and statistics-only / text-only / combined logistic regressions, evaluated on
  2024 validation (see "Phase 3" below).
- PyTorch neural networks (`--train-neural`): a statistics MLP, a text-embedding classifier and a two-branch
  combined network, trained on 2022-2023 and evaluated on 2024 validation next to the baselines (see "Phase 4"
  below).
- Final holdout evaluation (`--freeze-experiment`, `--evaluate-test`): the seven frozen models scored once on the
  2025 test season, with a SHA-256 manifest, player-clustered bootstrap comparisons, graphs and real-player examples
  for the live demo (see "Phase 5" below).
- Offline pytest suite (212 tests).

**Not implemented yet:** the live demo itself (its inputs are produced and documented in Phase 5).

## Planned models

1. Statistics-only ML baseline
2. TF-IDF NLP-only baseline
3. Combined statistics + TF-IDF baseline
4. PyTorch neural network (structured features) - implemented (statistics MLP), plus a text-only neural network
5. Combined neural network (statistics + NLP) - implemented (two-branch network)

Evaluation: accuracy, precision, recall, macro F1, confusion matrices, player usage trends, and training
curves, using a **chronological** split (no future-data leakage).

## Setup

Requires Python 3.11 or newer. `torch` (in `requirements.txt`) is a large download; the standard macOS arm64 wheel includes Apple Silicon (MPS) support, and CPU works everywhere.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` uses `polars[rtcompat]` (a build without AVX requirements so it also runs under Rosetta).
On a native machine plain `polars` works too and is slightly faster.

## Commands

```bash
python main.py --check-data                      # 2024 smoke test + top-targets chart
python main.py --prepare-data                    # 2022-2025 preparation pipeline
python main.py --prepare-data --refresh-data     # same, ignoring cached Parquet (re-download)
python main.py --train-baselines                 # play-by-play text + 4 baseline models (needs --prepare-data first)
python main.py --train-baselines --refresh-data  # same, re-downloading play-by-play text
python main.py --train-neural                    # 3 PyTorch networks (needs --prepare-data and --train-baselines first)
python main.py --train-neural --device cpu --output-dir /tmp/ffrp_cpu_verify
                                                 # CPU run into a scratch folder; primary outputs are never touched
python main.py --freeze-experiment               # Phase 5: verify + hash the 7 saved models (never opens 2025 test files)
python main.py --evaluate-test                   # Phase 5: ONE evaluation of the 7 frozen models on the 2025 test set
python -m pytest -q                              # offline tests (no internet needed)
```

### What `--prepare-data` does

1. **Load** weekly player stats (`nflreadpy.load_player_stats([season], summary_level="week")`) and schedules
   (`nflreadpy.load_schedules([season])`) for 2022, 2023, 2024, 2025. Each season is cached in
   `data/raw/player_stats_week_<season>.parquet` and `data/raw/schedules_<season>.parquet`; only missing
   seasons are downloaded. Use `--refresh-data` to force a re-download.
2. **Clean** (`src/preprocessing.py`): regular season only, RB/WR/TE only, validate values, remove duplicate
   player-game records, sort chronologically. `opportunities = carries + targets`.
   * *Required* values (`player_id`, `team`, `season`, `week`, `game_id`, `carries`, `targets`): a row without
     valid values is excluded and counted.
   * *Optional* values (`receptions`, yards, `target_share`, `fantasy_points_ppr`, name): missing or impossible
     values become null and the row is **kept**. Nothing is imputed with 0.
3. **Schedule-aware next game**: each team's next scheduled regular-season game comes from the schedule, so bye
   weeks are skipped and a player's next *appearance* is never assumed to be the next *team game*. The last game
   of a season has no next game. Players are never carried across teams: the next-game lookup requires a record
   for the same player on the same team.
4. **Features** (`src/feature_engineering.py`): current-game `carries`, `targets`, `opportunities`, `target_share`;
   trailing 3-game averages (current game included) of opportunities, carries, targets, receptions, rushing
   yards, receiving yards, and PPR fantasy points. Windows are computed per player and season (seasons are
   independent) and are **strict**: the three records must be the same team's three consecutive scheduled games
   (byes do not break a window; a missed team game or a team change does). Rows without a valid window are
   not model-ready and are counted. Averages of optional stats use the non-null values in the window.
5. **Labels** (see below), only when the next-game outcome is known.
6. **Splits**: Training 2022-2023, Validation 2024, Test 2025, labeled model-ready rows only.
   No scalers or other learned transforms are fitted in this phase. When added later they must be fit on the
   training split only.
7. **Verify** no future information is in the features (see below), save outputs, make graphs, print a summary.

### Experimental role-change labels

These are **experimental labels, not official NFL role classifications.**

```
opportunities = carries + targets
baseline      = average opportunities over the last 3 games (current game included)
change        = next_game_opportunities - baseline
threshold     = max(3.0, baseline * 0.30)

change >=  threshold  -> Increasing
change <= -threshold  -> Decreasing
otherwise             -> Stable
```

`next_game_opportunities` is the player's opportunities in his team's next *scheduled* regular-season game.
If that game has no valid stats record for the player (inactive, did not play, traded away, missing data) or the
season has ended, the label is left **missing**; it is never assumed to be Decreasing. A recorded game with 0
carries and 0 targets is a valid 0 and can be Decreasing. The comparison is done in exact integer arithmetic, so
values exactly on the threshold are classified deterministically.

Limitations:

- Usage changes depend on game script, opponent, injuries and team pace, not only on a "role".
- The `3.0` floor dominates for low-volume players (a TE averaging 3 opportunities needs 3 more to be Increasing),
  while the 30% rule dominates for high-volume RBs.
- The baseline includes the current game; a single outlier game shifts it.
- Strict windows and the next-game requirement exclude traded players and players with injury gaps, so the
  dataset over-represents healthy regulars. Rookies and mid-season arrivals need 3 games first.
- Receivers' opportunities count targets only, not routes or snaps. No snap counts or play-by-play context yet.
- Class balance is skewed toward Stable (roughly two thirds of labels).

### Future-information safety

- `FEATURE_COLUMNS` are the only columns allowed as model inputs. Use `get_model_inputs(df)` to select them.
- Future-derived columns are kept separately as **audit columns** and must never be model inputs:
  `next_game_id`, `next_game_week`, `next_game_opportunities`, `role_change`, `role_threshold`,
  `label_missing_reason`. The label columns are `role_label` and `role_label_id`.
- `--prepare-data` runs a truncation test on the real data: for each season and several cutoff weeks it deletes all
  later games, recomputes the features, and requires identical values for the earlier weeks. It aborts if anything
  differs. Unit tests also confirm that altering future games never changes earlier features, that the detector
  catches a deliberately leaky feature, and that feature columns are disjoint from audit/label columns.

### Output files

```
data/processed/train.parquet                 2022-2023 labeled model-ready rows
data/processed/validation.parquet            2024
data/processed/test.parquet                  2025
data/processed/player_weeks_features.parquet every cleaned player-game with flags and missing-label reasons
data/processed/preparation_report.json       exclusion counts, split seasons, leakage check
data/processed/text_{train,validation,test}.parquet   play-text windows (keys + text), written by --train-baselines
results/graphs/observations_by_season.png
results/graphs/label_distribution.png
results/graphs/avg_opportunities_by_position.png
```

Column order in the split files: identifiers, then features, then labels, then audit columns. The identifiers
`player_id`, `game_id`, `season`, `week`, `team` are always present and never null so the data can be joined to
play-by-play descriptions in the NLP phase (`player_id` is the GSIS id; `game_id` matches the
nflverse play-by-play `game_id`).

## Phase 3: NLP text features and first baseline models

Command: `python main.py --train-baselines` (run `--prepare-data` first). Everything below is the output of that
command on real 2022-2025 nflverse data; nothing is simulated. Full numbers are in `results/baseline_results.json`.

### Experimental design

| Item | Setting |
|---|---|
| Train | 2022-2023 (5,497 labeled player-weeks) |
| Validation | 2024 (2,796) |
| Test | 2025 (2,889) - **not used** for fitting, tuning, selection or scoring in this phase |
| Target | Increasing / Stable / Decreasing experimental role-change label (see above) |
| Primary metric | macro F1 (also accuracy, macro precision/recall, per-class P/R/F1, confusion matrices) |
| Primary comparison | does adding NLP features to statistics improve on statistics alone (combined vs statistics-only) |
| Seed | 42 |

The test split's text windows are built only so row counts and labels can be checked against the existing split; no
vectorizer is fit or applied to them and no model sees them.

### Text pipeline

1. **Source:** `nflreadpy.load_pbp([season])`, one season at a time. Only regular-season plays and 9 columns are
   kept and cached as `data/raw/pbp_text_<season>.parquet` (about 1 MB per season, instead of about 100 MB for the
   full table).
2. **Player attribution by official id (never by name):** a `run` play belongs to its `rusher_player_id`; a `pass`
   play belongs to its `receiver_player_id` (the target). These ids are the same GSIS ids as `player_id`. Penalty
   "No Play" rows, kneels and plays without an id are excluded. The description text is the play's `desc` field.
3. **Player-game documents:** the cleaned descriptions of one player in one game, joined on `(player_id, game_id)`
   and ordered by `play_id` (chronological).
4. **Strict three-game windows:** each model-ready row's text is the concatenation of the player's documents for the
   same three consecutive team games used by the statistical features: the previous two games and the current,
   completed game. The next game (the one being predicted) and all later games are never included. A row with no
   matching play text in its window keeps `text == ""`; no observation is dropped. This is verified on the real
   data on every run: replacing every document after week `k` with a marker leaves earlier windows byte-identical,
   and no window contains the next game id.
5. **Cleaning:** the leading game clock is removed; jersey numbers and player names are masked (offense and defense,
   with or without a team prefix, including multi-word names such as `Vander Esch` / `St. Brown`, suffixes like `Jr.`,
   `#6 Driskel`, and names in "Injury Update" sentences); text is lowercased. Football language is preserved
   ("up the middle", "left tackle", "pushed ob", "short right", "shotgun", "touchdown", "fumbles"), as are team
   abbreviations and yard lines (`NYJ 25`).
6. **TF-IDF** (scikit-learn, fixed settings, not tuned): unigrams and bigrams, `min_df=5`, `max_features=5000`,
   `sublinear_tf=True`, alphabetic tokens only, no stop-word removal (words like "up" and "out" matter). The
   vectorizer is fit on **training rows only** (inside the pipeline), then used to transform validation. This gave
   a vocabulary of 1,332 terms.

### Verification of player-name masking (real data)

Every one of the 125,861 run/pass plays with an official id is audited after masking on each `--train-baselines` run:

| Check | Plays (of 125,861) |
|---|---|
| leftover jersey token (e.g. `21-X`) | 0 |
| leftover `Initial.Surname` (e.g. `S.Brown`) | 0 |
| leftover `#10 Surname` | 0 |
| the involved player's own surname still in the text | 4 (0.003%) - 1 is a false positive ("downs" vs. Josh Downs), 3 are real (see below) |
| any surname from the league player table (team/city words excluded) | 47 (0.037%) |

A first version of the masking was not good enough, and the audit found real issues that were fixed:
a 2-letter first-name pattern missed names like `Bre.Hall` and `Dari.Williams` (the involved player's own surname survived in about 0.9% of plays in a 60,000-play sample);
`A.St. Brown` and `L.Vander Esch` were only partly masked (the alternation tried `Van` before `Vander`);
bare `T.Hill`, `34-Edmunds`, `#6 Driskel`, and full names in "Injury Update: Jayron Kearse has..." sentences were not
covered. What remains is mostly the ordinary words "Ball" (as in "Loose Ball") and "Rush", which are false positives
of the audit, plus rare back-references such as "Jackson sets record". The 3 real own-surname survivors are one
narrative back-reference ("Jackson sets record..."), one `L. Tunsil 78 Eligible Receiver` (initial + space, no jersey
number) and one replay-review sentence ("TB 17 Gage"); they are left unmasked because widening the patterns to catch
them would start deleting ordinary football words. The audit's own-surname count was previously 1 because the
id-to-name map was built from two separate non-order-stable Polars `unique()` calls that could mispair ids and names;
it is now built from one deterministic call (the masking itself and all model results are unaffected).
Double-initial names such as `J.J.Watt` / `A.J.Brown` are also masked, although nflfastR never writes them that way
(0 occurrences in the 2022-2025 data). Team abbreviations and city/team names are deliberately kept, so team
identity can still be learned from the text (see limitations); the one exception is a team tag that is part of a
player token itself (`PHI-97-J.Hargrave`), which is removed together with the token.

### Text coverage (real data)

- REG run/pass plays with an official player id, 2022-2025: 125,861. Of these, 117,683 belong to cleaned RB/WR/TE
  player-games; 8,178 do not (QB rushes and other positions).
- 18,464 of 20,886 cleaned RB/WR/TE player-games have at least one matched play; 2,422 have none.
- The ids reconcile with the existing stats: the number of matched run plays equals `carries` in 99.55% of
  player-games, and matched pass targets equal `targets` in 98.46%.
- Windows exist for all 13,457 model-ready rows (same count as `--prepare-data`). Train / validation / test row
  counts and labels are unchanged after attaching text (checked).

| Split | Rows | Empty documents | Non-empty | Mean plays per window | Median words per window |
|---|---|---|---|---|---|
| Train 2022-2023 | 5,497 | 124 (2.26%) | 97.74% | 21.0 | 172 |
| Validation 2024 | 2,796 | 94 (3.36%) | 96.64% | 20.5 | 170 |
| Test 2025 | 2,889 | 118 (4.08%) | 95.92% | 20.1 | 166 |

### Models and tuning

All four are scikit-learn pipelines. Imputation (median), `StandardScaler` and TF-IDF are fit on the training rows only.
TF-IDF features stay sparse (`sparse_threshold=1.0`, no dense conversion).

0. `DummyClassifier(strategy="most_frequent")` - majority-class reference (always predicts Stable).
1. Statistics-only: the 11 existing statistical features (`carries, targets, opportunities, target_share` and the
   seven `avg3_*` features) -> `LogisticRegression`.
2. Text-only: TF-IDF of the 3-game play-text window -> `LogisticRegression`.
3. Combined: the 11 statistical features (imputed, scaled) plus TF-IDF -> one `LogisticRegression`.

`LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42)`. For models 1-3 the grid was
`C in {0.01, 0.1, 1, 10}` by `class_weight in {None, "balanced"}` (8 fits per model), fit on 2022-2023 and
scored by **validation macro F1 only**; ties would go to smaller `C`, then `None`. Models stay fit on 2022-2023 (no
refit on train + validation). No player ids, labels, audit columns, next-game statistics or next-game text are model
inputs; this is enforced by `to_model_frame` and tested.

Selected settings:

| Model | C | class_weight |
|---|---|---|
| Majority-class dummy | n/a | n/a |
| Statistics-only LR | 10 | balanced |
| Text-only LR | 0.01 | balanced |
| Combined LR | 0.01 | balanced |

### Results (validation, 2024; train 2022-2023)

| Model | Macro F1 | Accuracy | Macro precision | Macro recall |
|---|---|---|---|---|
| Majority-class dummy | 0.2684 | 0.6738 | 0.2246 | 0.3333 |
| Statistics-only LR | 0.4234 | 0.5182 | 0.4275 | 0.4597 |
| Text-only LR (TF-IDF) | 0.4223 | 0.5812 | 0.4327 | 0.4381 |
| Combined LR (stats + TF-IDF) | **0.4267** | 0.5207 | 0.4336 | 0.4635 |

Per-class precision / recall / F1 (support: Decreasing 438, Stable 1,884, Increasing 474):

| Model | Decreasing P / R / F1 | Stable P / R / F1 | Increasing P / R / F1 |
|---|---|---|---|
| Majority-class dummy | 0.000 / 0.000 / 0.000 | 0.674 / 1.000 / 0.805 | 0.000 / 0.000 / 0.000 |
| Statistics-only LR | 0.273 / 0.548 / 0.365 | 0.775 / 0.578 / 0.662 | 0.234 / 0.253 / 0.243 |
| Text-only LR | 0.271 / 0.438 / 0.335 | 0.743 / 0.722 / 0.732 | 0.284 / 0.154 / 0.200 |
| Combined LR | 0.265 / 0.546 / 0.357 | 0.792 / 0.579 / 0.669 | 0.244 / 0.266 / 0.254 |

Confusion matrices (rows true, columns predicted: Decreasing, Stable, Increasing):

| Model | Decreasing | Stable | Increasing |
|---|---|---|---|
| Statistics-only | 240, 100, 98 | 501, 1089, 294 | 138, 216, 120 |
| Text-only | 192, 203, 43 | 383, 1360, 141 | 133, 268, 73 |
| Combined | 239, 86, 113 | 515, 1091, 278 | 147, 201, 126 |

Paired bootstrap on the 2024 rows (1,000 resamples) of the macro-F1 difference:

| Comparison | Difference | 95% interval | First model better in |
|---|---|---|---|
| Combined - statistics-only (primary) | +0.0034 | [-0.0086, +0.0155] | 72% of resamples |
| Text-only - statistics-only | -0.0010 | [-0.0263, +0.0205] | 44% |
| Combined - text-only | +0.0044 | [-0.0159, +0.0263] | 68% |

### Interpretation

- All three learned models clearly beat the majority-class reference on macro F1 (0.42-0.43 vs 0.27). The
  dummy has the highest accuracy (0.674) only because Stable is 67% of 2024; it never predicts Decreasing or
  Increasing. Accuracy is therefore a poor yardstick here, which is why macro F1 is the primary metric.
- The class-balanced setting was selected for every model, and it matters: without it macro F1 is about 0.29 for
  statistics-only, because the classifiers mostly predict Stable. This costs accuracy (0.52 vs 0.67) but recovers
  the minority classes. For statistics-only, validation macro F1 is flat across `C` (0.419-0.423 with balanced
  weights), so the selection of the edge value `C=10` is not meaningful.
- **Adding NLP did not measurably improve on statistics alone.** The combined model is +0.0034 macro F1 higher, but
  the bootstrap interval includes 0 and the difference is smaller than the noise of this validation set. The
  text-only model reaches about the same macro F1 as statistics-only (-0.0010); it predicts Stable more
  often (higher Stable recall and accuracy, lower Increasing recall). Increasing is the hardest class for every
  model (F1 0.20-0.25).
- The strongest terms in the text-only model are mostly play-type words ("pass", "short", "incomplete" for Stable;
  "guard", "tackle" for Increasing/Decreasing) and, for Increasing, the team abbreviation "chi", which is a sign that
  team identity in the text carries some signal.

### Important caveats

- **Overlap between text and statistics.** The play descriptions come from the same plays used to compute the
  statistical features (`carries`, `targets`, `opportunities` and their 3-game averages). Text and statistics
  therefore share information: the text of a run play is the same event that increments `carries`. Because of this
  overlap, the text-only baseline should not be read as an independent signal, and the meaningful question is the
  primary comparison above: whether adding NLP improves over statistics alone. In this phase it does not do so
  measurably.
- **Numeric yardage is not represented.** The TF-IDF token pattern is alphabetic (`[a-z][a-z']+`), so numbers such
  as "for 12 yards", yard lines and scores are dropped; only words like "yards", "touchdown", "no gain" remain.
  Distance and field-position magnitude are therefore invisible to the text models. This is a deliberate first
  setting, not a final design; numeric features could be added later.
- **Validation is used for both tuning and reporting.** Eight configurations per model were scored on 2024 and the best
  was kept, so the validation numbers are slightly optimistic. The 2025 test split is reserved for a single final
  evaluation of locked settings and has not been looked at.
- **Fixed TF-IDF settings and a shared `C`.** The vectorizer was not tuned, and in the combined model the scaled statistics and
  the L2-normalized TF-IDF block share one regularization strength.
- **Team abbreviations remain in the text** (a deliberate choice), so team identity can leak into the text models.
- Documents contain only the player's own run and target plays: no routes, snaps, quarterback, defense or game
  context, and 2,422 player-games (nearly all of them 0-opportunity games) have no text at all (2.3% to 4.1% of windows
  are fully empty).
- The labels are experimental, class-imbalanced (about two thirds Stable), and noisy; results are preliminary.

### Generated graphs (validation only)

```
results/graphs/baseline_validation_macro_f1.png
results/graphs/baseline_validation_accuracy.png
results/graphs/baseline_validation_confusion_matrices.png
results/graphs/baseline_validation_predicted_label_distribution.png
```

## Phase 4: PyTorch neural networks

`python main.py --train-neural` trains three networks on the **same** chronological data as the baselines
(train 2022-2023, 2024 validation), compares them with the saved baseline results, and writes checkpoints, a JSON
file and six graphs. The labels, splits and baseline results are untouched, and the **2025 test split is never
loaded** (the code only reads `train` and `validation`; a test checks this).

### Inputs, and how this comparison should be read

Both text representations start from the **same cleaned text window** (`data/processed/text_*.parquet`: strict
3-game past-only window, names masked, lowercase). They differ in the *feature representation*: TF-IDF builds a
sparse bag of up to 5,000 unigrams and bigrams, while the neural text branch learns dense 128-dimensional word
embeddings from unigrams and averages them. The neural-vs-TF-IDF comparison therefore tests
**different modeling approaches** (fixed sparse features + a linear classifier versus learned embeddings + a
non-linear network), not only different classification algorithms. Likewise, a logistic regression and an MLP on the
same 11 statistics differ in capacity and training procedure, not just in the "algorithm".

* **Statistics:** the existing 11 `FEATURE_COLUMNS`, median-imputed and standardized with parameters fit on the
  **training rows only** (`StatsScaler`; checked against scikit-learn in the tests).
* **Text:** lowercase alphabetic tokens (the same token pattern as TF-IDF, so digits/yardage are dropped here too,
  deliberately, to keep the two text inputs comparable). The vocabulary comes from **training text only**
  (`min_freq` 2 -> 367 tokens incl. `<pad>` and `<unk>`); anything unseen, including validation-only words, maps to
  `<unk>` (0.20% of validation tokens). Windows are truncated to the **most recent 512 tokens** (the window is
  oldest game first and ends with the current game; 2.7% of training windows are truncated) and right-padded with a
  mask. Empty documents (124 train, 94 validation) are kept: they pool to a zero vector.
* No player ids, game ids, labels, next-game values or audit columns are model inputs.

### Architectures (`src/neural_network.py`)

| Model | Layers |
|---|---|
| Statistics-only MLP | 11 -> Linear 64, ReLU, Dropout 0.2 -> Linear 32, ReLU -> Linear 3 |
| Text-only NN | Embedding(V,128, padding 0) -> Dropout 0.2 -> **masked mean pooling** -> Linear 64, ReLU, Dropout 0.2 -> Linear 3 |
| Combined NN | statistics branch 11 -> 64 -> 32 and text branch (embedding, masked mean, Linear 64) **concatenated (96)** -> Linear 32, ReLU, Dropout 0.2 -> Linear 3 |

The combined model is a single network trained end to end with one loss, so gradients reach both branches; it is
not an average of the two other models' predictions. The 128-d embedding and 64-unit layers are deliberately small
for 5,497 training rows and a 367-token vocabulary; 512 tokens covers 97% of windows without truncation.

### Training and selection

* Cross-entropy loss (optionally class-weighted, `balanced` = n / (3 * class count) from the training labels),
  Adam, weight decay 1e-4, mini-batches of 64, at most 150 epochs.
* **Early stopping on validation loss** (patience 8; the weights of the best-validation-loss epoch are restored).
  The validation loss uses the same class weights as training. Validation loss and macro F1 are logged each epoch.
* A **small grid of 4 configurations per model** on the 2024 validation set: learning rate {1e-3, 3e-4} x class
  weighting {none, balanced}; the one with the best validation macro F1 is kept (ties: lower learning rate, then no
  class weights). 12 grid runs in total. Architecture, dropout, batch size and weight decay are fixed, not tuned.
* **Seeds.** Seed 42 runs the grid and gives the saved checkpoint and the primary numbers. The selected
  configuration is retrained with seeds 43 and 44 **only to measure stability**; the mean and sample standard
  deviation (ddof = 1) over seeds 42, 43, 44 are reported next to the seed-42 numbers, and seeds are never used to
  pick a model. No model is refit on train + validation.
* **Checkpoint integrity.** Each saved checkpoint stores its metrics from the exact predictions of the CPU model
  restored from the best weights. After saving, the checkpoint is **re-loaded** and its predictions and metrics
  are recomputed; the run aborts if they differ (they matched for all three models).

### Hardware, devices and reproducibility

* Runs on CPU or Apple Silicon **MPS** (`--device auto|cpu|mps`; `auto` = MPS if available and passing a smoke test,
  else CPU). No GPU is required; the whole experiment took about 11 minutes on MPS and about 17 minutes on CPU
  (Apple Silicon laptop, `torch` 2.15; the CPU run shared the machine with another job, so its time is an upper bound).
* If a run raises on MPS, **that run is discarded and restarted from scratch on the CPU with the same seed**;
  training never changes device midway. Any such restart is recorded in `results/neural_results.json`
  (none occurred).
* Seeds are set for Python, NumPy and PyTorch (shuffling uses a seeded generator). **CPU runs are reproducible
  for a fixed seed; MPS runs are not bit-for-bit reproducible**: `embedding` backward has no deterministic MPS
  kernel (PyTorch warns about it). The effect is real: the same seed and configuration gave a macro F1 of 0.4012 in one MPS
  execution and 0.4073 in another. See the CPU cross-check below.
* A verification run must never overwrite the primary outputs: `--output-dir /some/scratch/path` redirects the
  checkpoints, JSON and graphs, and paths that overlap `models/` or `results/` are refused.

Reproduce:

```bash
pip install -r requirements.txt
python main.py --prepare-data
python main.py --train-baselines
python main.py --train-neural                                                   # primary run
python main.py --train-neural --device cpu --output-dir /tmp/ffrp_cpu_verify    # CPU cross-check, scratch outputs
```

### Results (validation, 2024; train 2022-2023; seed 42, MPS primary run)

| Model | Accuracy | Macro F1 | Macro P | Macro R | F1 Dec / Stable / Inc | Increasing recall | Setting |
|---|---|---|---|---|---|---|---|
| Majority-class dummy | 0.6738 | 0.2684 | 0.2246 | 0.3333 | 0.000 / 0.805 / 0.000 | 0.000 | - |
| Statistics-only LR | 0.5182 | 0.4234 | 0.4275 | 0.4597 | 0.364 / 0.662 / 0.243 | 0.253 | C=10, balanced |
| Text-only LR (TF-IDF) | 0.5812 | 0.4223 | 0.4327 | 0.4381 | 0.335 / 0.732 / 0.200 | 0.154 | C=0.01, balanced |
| Combined LR | 0.5207 | 0.4267 | 0.4336 | 0.4635 | 0.357 / 0.669 / 0.254 | 0.266 | C=0.01, balanced |
| **Statistics-only MLP** | 0.4832 | 0.4168 | 0.4434 | 0.4865 | 0.389 / 0.611 / 0.250 | 0.264 | lr 3e-4, balanced, best epoch 44 |
| **Text-only NN** | 0.4356 | 0.3683 | 0.4052 | 0.4338 | 0.338 / 0.566 / 0.202 | 0.196 | lr 3e-4, balanced, best epoch 70 |
| **Combined NN** | 0.4678 | 0.4073 | 0.4488 | 0.4954 | 0.397 / 0.584 / 0.241 | 0.236 | lr 1e-3, balanced, best epoch 12 |

Seed stability of the selected configurations (seeds 42 / 43 / 44, mean +/- std of validation macro F1):

| Model | Macro F1 by seed | Mean +/- std | Accuracy mean +/- std | Increasing F1 mean +/- std | Increasing recall mean +/- std |
|---|---|---|---|---|---|
| Statistics-only MLP | 0.4168 / 0.4187 / 0.4179 | 0.4178 +/- 0.0009 | 0.4819 +/- 0.0039 | 0.2523 +/- 0.0065 | 0.2700 +/- 0.0128 |
| Text-only NN | 0.3683 / 0.3904 / 0.3822 | 0.3803 +/- 0.0111 | 0.4450 +/- 0.0163 | 0.2275 +/- 0.0232 | 0.2665 +/- 0.0677 |
| Combined NN | 0.4073 / 0.4045 / 0.4099 | 0.4072 +/- 0.0027 | 0.4678 +/- 0.0043 | 0.2410 +/- 0.0194 | 0.2546 +/- 0.0431 |

Grid (validation macro F1, MPS): without class weights every network collapses toward the majority class (macro
F1 0.27-0.31); class-balanced training is selected for all three. The grid, per-epoch histories and per-class
precision/recall for every model are in `results/neural_results.json`.

**CPU cross-check** (`--device cpu`, written to a scratch directory; same seeds and code):

| Model | MPS macro F1 (seed 42) | CPU macro F1 (seed 42) | CPU mean +/- std (3 seeds) | CPU Increasing F1 / recall (seed 42) |
|---|---|---|---|---|
| Statistics-only MLP | 0.4168 | 0.4138 | 0.4158 +/- 0.0018 | 0.248 / 0.259 |
| Text-only NN | 0.3683 | 0.3926 | 0.3884 +/- 0.0069 | 0.258 / 0.316 |
| Combined NN | 0.4073 | 0.4159 | 0.4177 +/- 0.0022 | 0.281 / 0.361 |

The selected hyperparameters are identical on both devices. Device-to-device differences are up to 0.024 macro F1
(text-only), about twice the largest seed standard deviation (0.011), so differences below roughly 0.02 between
single runs should not be interpreted.

### Comparison with the traditional baselines

**Player-clustered bootstrap.** A player contributes several player-weeks, so rows are not independent. The
intervals below resample **whole players** (364 validation players, 1,000 resamples, paired, seed 42) and are
wider than the earlier row-level bootstrap. Differences are "first minus second"; Δ macro F1 [95% CI]:

| Comparison | MPS primary | CPU cross-check |
|---|---|---|
| Statistics MLP - Statistics LR | -0.0065 [-0.0228, +0.0092] | -0.0096 [-0.0263, +0.0067] |
| Text NN - Text LR (TF-IDF) | -0.0540 [-0.0775, -0.0298] | -0.0297 [-0.0523, -0.0056] |
| Combined NN - Combined LR | -0.0194 [-0.0373, -0.0013] | -0.0109 [-0.0274, +0.0044] |
| Combined NN - Statistics MLP | -0.0095 [-0.0203, +0.0013] | +0.0021 [-0.0098, +0.0132] |
| Combined NN - Text NN | +0.0390 [+0.0165, +0.0622] | +0.0233 [+0.0023, +0.0448] |
| Combined LR - Statistics LR (reference) | +0.0034 [-0.0088, +0.0148] | (same models) |

**Findings supported by the numbers:**

* **No neural network beat its logistic-regression counterpart on macro F1.** The statistics MLP is statistically
  indistinguishable from the statistics LR (CI includes 0 on both devices). The text-only network is clearly worse
  than TF-IDF + LR on both devices (CIs exclude 0). The combined network is below the combined LR (excluded 0 on MPS,
  included 0 on CPU). With about 5,500 training rows and noisy labels, the extra capacity of the networks
  is not paid back.
* **Adding text to the neural statistics model did not reliably help**: Combined NN - Statistics MLP is -0.0095 on
  MPS and +0.0021 on CPU, both with CIs that include 0 (the same conclusion as for the logistic regressions).
  The combined network clearly beats the text-only network, because statistics carry most of the signal.
* **Accuracy** is lower for all networks (0.44-0.48) than for the logistic regressions (0.52-0.58) and the dummy
  (0.67): class-balanced training trades accuracy for minority-class recall. Macro F1 is the primary metric.
* **Increasing-class detection: no robust improvement.** Increasing is the hardest class for every model
  (F1 0.20-0.28 across all models and both devices). On the primary MPS run Increasing F1 is 0.250 (statistics MLP), 0.202 (text NN) and 0.241
  (combined NN) versus 0.243 / 0.200 / 0.254 for the matching logistic regressions, with clustered-bootstrap CIs
  that include 0 for all three (+0.007, +0.002, -0.013). On the CPU cross-check the combined network reaches 0.281
  Increasing F1 and 0.361 recall, and the text network's Increasing F1 is +0.058 [+0.014, +0.104] over TF-IDF, but this
  does not appear on the MPS run, and the seed spread of Increasing recall is large (std up to 0.087). We therefore make **no claim** that the networks
  detect Increasing roles better; the evidence is device- and seed-dependent. A decision on this needs the larger,
  untouched test set.
* The Decreasing class is recalled more often by most networks (0.50-0.80 recall over both devices) than by the LRs
  (0.44-0.55) at the cost of Stable recall (0.44-0.49 versus 0.58-0.72 for the LRs), i.e. class weighting pushes the
  networks toward predicting Decreasing.

### Generated graphs and files

```
results/graphs/neural_loss_curves.png                 train vs validation loss per network
results/graphs/neural_epoch_histories.png             validation macro F1 / accuracy per epoch
results/graphs/neural_vs_baselines_macro_f1.png       macro F1, 4 baselines + 3 networks (error bars: std over 3 seeds)
results/graphs/neural_vs_baselines_accuracy.png       accuracy, same models
results/graphs/neural_confusion_matrices.png          confusion matrix per neural network
results/graphs/neural_vs_baselines_per_class_f1.png   per-class F1, all 7 models
results/neural_results.json                           settings, grid, seeds, metrics, comparisons, checks
models/neural_{stats,text,combined}.pt                self-contained checkpoints (weights, config, vocabulary / scaler, label order)
models/neural_{stats,text,combined}_meta.json         human-readable checkpoint summary
```

A checkpoint loads without retraining and contains its own training-fit preprocessing:

```python
from src.neural_network import load_checkpoint
model = load_checkpoint("models/neural_combined.pt")          # weights_only=True load
labels = model.predict_labels(df)   # df needs the 11 feature columns and a "text" column; returns Decreasing/Stable/Increasing
```

`models/` and `*.pt` are git-ignored, so regenerate them with `--train-neural`.

### Limitations

* Validation data is used for early stopping **and** for choosing among 4 configurations per model, so the reported
  validation scores are optimistic; the 2025 test split was not used in this phase (it was evaluated once, afterwards,
  in Phase 5).
* One chronological split (a single validation season) and noisy, imbalanced experimental labels; differences below
  about 0.02 macro F1 are within seed, device and bootstrap noise.
* MPS training is not bit-reproducible; use `--device cpu` for exactly repeatable numbers. Results above are
  for the MPS primary run, and the CPU cross-check shows differences of up to 0.024 macro F1 for the same seeds.
* The text branch sees unigrams only, no word order, and no numbers (see above); the embeddings are trained from
  scratch on 5,497 documents (no pretrained vectors). The text and statistics inputs overlap because they describe the
  same plays.
* Only learning rate and class weighting were searched; architecture, dropout, batch size, weight decay, vocabulary
  size and sequence length are fixed, so these results do not show that no neural architecture could help.
* Seed variation was measured for the selected configuration only (3 seeds).

## Phase 5: final holdout evaluation (2025 test season)

`python main.py --evaluate-test` scores the **seven frozen, saved models** on the 2025 test season exactly once.
The 2025 data was not used to tune hyperparameters, change architectures, choose seeds or checkpoints, or pick a
winner, and nothing is retrained.

### Procedure and safeguards

1. **Freeze (`--freeze-experiment`, never opens the test files).** `results/final_experiment_manifest.json` records the
   seven models, the selected hyperparameters, feature columns (required vs optional), label mapping, seeds, split
   definitions, Python/library versions, hardware, git commit and dirty flag, the SHA-256 of every model file and of
   `baseline_results.json` / `neural_results.json`, and the SHA-256 of the source files. Before writing it, the code checks that:
   saved models carry the configuration the stored results say was selected; every saved model **reproduces its stored
   validation metrics exactly** (CPU); and every saved imputer/scaler/TF-IDF/vocabulary equals a fresh fit on the
   training seasons only. The expected test size (2,889) is derived from `preparation_report.json` without reading the test files.
2. **Test-data checks.** 2,889 rows, season 2025 only, no duplicate `(player_id, game_id)` keys, text file aligned
   with the statistics file (same keys, same order), labels in `{Decreasing, Stable, Increasing}` with consistent ids,
   `opportunities = carries + targets`, finite numbers, valid positions, `text_empty` consistent with the text, and
   no audit/future columns among the features. **Missing optional statistics** (`target_share`, `avg3_receptions`,
   `avg3_rushing_yards`, `avg3_receiving_yards`, `avg3_fantasy_points_ppr`) are allowed and imputed by the frozen
   training-fitted imputers; **missing identifiers, labels, required counts or text, or structurally invalid inputs, are rejected**.
   A deep audit also rebuilds the 2025 features, labels and 3-game text windows from the cached raw data (re-running
   the truncation leakage tests, which include 2025) and requires the saved test files to be identical.
3. **Inference.** One CPU pass over the seven saved models. While it runs, `fit`, `fit_transform`, optimizer steps and
   `train_run` are patched to raise, and every model's weights and file hash are verified unchanged afterwards.
   Only the 11 features and the text window reach the models; labels and audit columns do not.
4. **Metrics and statistics.** Accuracy, macro and per-class precision/recall/F1, confusion matrices, actual vs
   predicted distributions, validation-vs-test comparison, and **player-clustered paired bootstrap** (1,000 resamples,
   seed 42, 382 test players) for six pre-registered comparisons. We say "the 95% interval includes/excludes 0"; no
   multiple-comparison correction is applied.
5. **Write-once results.** The SHA-256 of `test.parquet` and `text_test.parquet` (file bytes and table content) is
   stored in `final_test_results.json`. Re-running verifies the manifest and recomputes the predictions; identical
   predictions are reported as "reproduced" (history kept in `evaluation_history`); *different* predictions or test
   files raise an error and never overwrite the earlier results.

2025 test files: `test.parquet` SHA-256 `793739ef9d78a8c55ddf452f197e2aecc9babc947b05fffc10eeb77d70321576`,
`text_test.parquet` SHA-256 `2919a637b76eb54dbf209b011cc8466a17d36b44e155360537d31d976cd5fddf`.

### Results (2025 test, n = 2,889: 404 Decreasing / 2,025 Stable / 460 Increasing)

Macro F1 is the primary metric. Intervals are player-clustered 95% bootstrap intervals (they capture the sampling
variability of test players, not variability from retraining or seed choice).

| Model | Macro F1 [95% CI] | Accuracy | Macro P | Macro R | F1 Decr / Stable / Incr |
| --- | --- | --- | --- | --- | --- |
| Majority-class dummy | 0.2747 [0.269, 0.280] | 0.7009 | 0.2336 | 0.3333 | 0.000 / 0.824 / 0.000 |
| Statistics-only LR | 0.4446 [0.422, 0.469] | 0.5344 | 0.4466 | 0.4947 | 0.365 / 0.669 / 0.300 |
| Text-only LR (TF-IDF) | 0.4077 [0.385, 0.431] | 0.5763 | 0.4173 | 0.4273 | 0.296 / 0.732 / 0.195 |
| Combined LR (stats+TF-IDF) | 0.4438 [0.421, 0.466] | 0.5427 | 0.4462 | 0.4895 | 0.356 / 0.682 / 0.293 |
| Statistics-only MLP | 0.4244 [0.401, 0.449] | 0.4953 | 0.4491 | 0.5031 | 0.370 / 0.625 / 0.278 |
| Text-only NN (embeddings) | 0.3642 [0.345, 0.385] | 0.4403 | 0.4023 | 0.4342 | 0.314 / 0.582 / 0.197 |
| Combined NN (stats+text) | 0.4016 [0.379, 0.425] | 0.4732 | 0.4421 | 0.4954 | 0.368 / 0.601 / 0.235 |

Increasing class (precision / recall): Statistics LR 0.260 / 0.354, Text LR 0.260 / 0.157, Combined LR 0.268 / 0.324,
Statistics MLP 0.250 / 0.313, Text NN 0.186 / 0.209, Combined NN 0.233 / 0.237 (the Increasing base rate is 15.9%).
Full precision/recall tables and confusion matrices are in `results/final_test_results.json` and the console output.

Accuracy is shown for completeness only: the dummy "wins" it (0.70) simply by always predicting Stable.

### Paired bootstrap comparisons (macro F1 difference A - B)

| A vs B | Difference [95% CI] | Reading |
| --- | --- | --- |
| Combined LR vs Statistics LR | -0.0008 [-0.0130, +0.0105] | interval includes 0 |
| Text LR vs Statistics LR | -0.0369 [-0.0633, -0.0133] | excludes 0 (Statistics LR higher) |
| Statistics MLP vs Statistics LR | -0.0203 [-0.0360, -0.0042] | excludes 0 (Statistics LR higher) |
| Text NN vs Text LR | -0.0436 [-0.0655, -0.0209] | excludes 0 (Text LR higher) |
| Combined NN vs Combined LR | -0.0422 [-0.0593, -0.0244] | excludes 0 (Combined LR higher) |
| Combined NN vs Statistics MLP | -0.0228 [-0.0350, -0.0098] | excludes 0 (Statistics MLP higher) |

Increasing-class F1 differences: Combined NN vs Combined LR -0.058 [-0.094, -0.020]; Statistics MLP vs Statistics LR
-0.021 [-0.051, +0.009]; Text NN vs Text LR +0.001 [-0.047, +0.046]; Combined LR vs Statistics LR -0.006 [-0.032, +0.018].

### Validation (2024) versus test (2025)

| Model | Val macro F1 | Test macro F1 | Change | Val acc | Test acc | Increasing F1 change |
| --- | --- | --- | --- | --- | --- | --- |
| Majority-class dummy | 0.2684 | 0.2747 | +0.0063 | 0.6738 | 0.7009 | +0.0000 |
| Statistics-only LR | 0.4234 | 0.4446 | +0.0213 | 0.5182 | 0.5344 | +0.0562 |
| Text-only LR (TF-IDF) | 0.4223 | 0.4077 | -0.0146 | 0.5812 | 0.5763 | -0.0043 |
| Combined LR (stats+TF-IDF) | 0.4267 | 0.4438 | +0.0171 | 0.5207 | 0.5427 | +0.0390 |
| Statistics-only MLP | 0.4168 | 0.4244 | +0.0076 | 0.4832 | 0.4953 | +0.0283 |
| Text-only NN (embeddings) | 0.3683 | 0.3642 | -0.0042 | 0.4356 | 0.4403 | -0.0048 |
| Combined NN (stats+text) | 0.4073 | 0.4016 | -0.0057 | 0.4678 | 0.4732 | -0.0060 |

### Interpretation (descriptive; written after the single evaluation, nothing was changed because of it)

* **Generalization gap.** There is no sign of optimistic validation selection: no model lost more than 0.015 macro
  F1 from validation to test, and Statistics LR, Combined LR and the Statistics MLP gained 0.008-0.021. All changes are of the
  size of the bootstrap half-width (about 0.02), so we do not interpret individual changes. The 2025 label mix is
  slightly easier for a majority-heavy classifier (Stable 70.1% vs 67.4% in 2024; Decreasing 14.0% vs 15.7%), empty text windows rose
  from 3.4% to 4.1%, and feature means moved by at most 0.13 training standard deviations
  (`distribution_shift` in the JSON), so this is a mild shift.
* **Does text help?** Combined LR is statistically indistinguishable from Statistics LR (difference -0.0008), as on
  validation; the play-by-play text added no measurable macro F1 beyond the statistics. Text-only LR is clearly above
  the dummy (+0.133) but below Statistics LR on test, driven by low Increasing recall (0.157).
* **Do the neural networks help?** No. Every network is below its logistic-regression counterpart, with intervals
  excluding 0, and the same ordering held on validation. The networks predict Decreasing much more often (1,127-1,318
  predictions vs 404 actual) and Stable less often, which raises Decreasing recall (0.64-0.79) at the cost of Stable
  recall and precision. We find no robust Increasing-class improvement from any network.
* **Caveats on those comparisons.** The intervals do not include training randomness: the networks are single seed-42 MPS
  checkpoints (Phase 4 measured seed standard deviations of 0.001-0.011 macro F1 on validation, and up to 0.024 between MPS and CPU), and six comparisons
  are reported without correction. The ordering is consistent with validation, which is more convincing than any single interval.
* **Descriptive ranking by test macro F1** (not used for any selection): Statistics LR 0.445, Combined LR 0.444, Statistics MLP 0.424,
  Text LR 0.408, Combined NN 0.402, Text NN 0.364, dummy 0.275. Combined LR was declared the reference model from
  validation before the test was opened; it is tied with Statistics LR on test.
* **What the models actually do.** Combined LR predicts Stable for only 3 of the 829 test rows whose 3-game average is at
  least 8 opportunities (630 are predicted Decreasing, 196 Increasing); the average 3-game volume of its predicted-Stable
  rows is 3.0 versus 12.6 for predicted-Decreasing. The models act largely as a usage-level / regression-to-the-mean heuristic, and absolute performance is modest
  (macro F1 about 0.44, Increasing F1 at most 0.30, Increasing precision about 0.26 vs a 0.16 base rate).

### Real-player examples for the live demo

`results/final_test_examples.json` holds a fixed, non-cherry-picked selection. Pool: 2025 test rows with a non-empty text
window and a 3-game average of at least 8 opportunities. Cells: actual label (3) x Combined-LR correct/incorrect (2).
Rows in each cell are ranked by `sha256("42|player_id|game_id")` and the first 2 with distinct players are taken. Each
example has the player, team, week, the last three games' opportunities, the 3-game average and threshold, the actual
next-game opportunities and label, all seven models' labels and class probabilities, and a text excerpt.

The procedure was fixed before the test set was opened and was not changed afterwards. **Shortfall:** the cell
"actual Stable, Combined LR correct" has 0 qualifying rows (see the previous section: Combined LR essentially never predicts Stable
for high-volume players), so 10 of 12 examples were selected; the shortfall is recorded in the JSON. A demo that needs a correctly
predicted Stable player must draw from `final_test_predictions.csv` outside this pool.

### Live-demo artifacts and inference without retraining

Everything the demo needs is listed in `live_demo_artifacts` of the manifest and results. Required:

* `models/baseline_{dummy,stats,text,combined}.joblib` - sklearn pipelines that **contain** their fitted imputer, scaler and TF-IDF.
* `models/neural_{stats,text,combined}.pt` - self-contained checkpoints (weights, config, label order, the training-fit
  `StatsScaler` and token `Vocabulary`; loaded with `weights_only=True`). No separate scaler/vocabulary file exists.
* For precomputed demo content: `results/final_test_predictions.csv`, `results/final_test_examples.json`,
  `results/final_test_results.json`, `results/final_experiment_manifest.json`.
* Code to load and run: `src/final_evaluation.py` (`load_frozen_models`, `FrozenModel.predict`), `src/models.py`
  (`to_model_frame`), `src/neural_network.py`; to featurize a *new* game, `src/feature_engineering.py` and `src/text_features.py`.
* Input contract: a Polars frame with the 11 feature columns and a `text` column (the cleaned past-3-game window, `""` if
  empty). Optional statistics may be null.

```python
from src.final_evaluation import load_frozen_models
models = load_frozen_models()                       # reads only models/*.joblib and models/*.pt
labels, probabilities = models["baseline_combined"].predict(df)   # probability columns: Decreasing, Stable, Increasing
```

A test copies only the documented model files into an empty directory and runs all seven models with training patched to
raise. Models, data and `*.csv` other than the predictions file are git-ignored: regenerate with `--prepare-data`,
`--train-baselines`, `--train-neural`, then compare against the manifest hashes (`--freeze-experiment` fails if any file differs).

### Reproducibility, devices and checkpoint evaluation versus retraining

* **Checkpoint evaluation is not retraining.** This phase evaluates the saved weights. Running `--train-neural` again
  would train new networks and produce different checkpoints (and different test numbers); the frozen manifest would then
  refuse to match. To reproduce the reported numbers, use the saved files whose hashes are in the manifest.
* **MPS nondeterminism.** The networks were trained on Apple MPS, whose embedding backward pass has no deterministic
  kernel, so retraining on MPS can give slightly different weights (up to 0.024 macro F1 in the Phase 4 cross-check).
  Final inference deliberately runs on **CPU** with the unchanged weights, which is deterministic; the device was never chosen
  using test performance. The manifest records the training device (`device_trained_on: mps`) per model; the `mps_available_to_this_process`
  flag only says whether the evaluating process could see MPS (a sandboxed shell may not).
* Re-running `--evaluate-test` reproduced identical predictions (all seven models' label hashes match).
* The manifest records `dirty: true` for the commit `5487262` because the Phase 5 code was not yet committed when the models were frozen; the model
  artifacts themselves are identified by SHA-256, not by the git commit, because they are git-ignored.

### Implementation corrections (none changed a model, a configuration or a result)

* Before any test data was read: the manifest's dirty-file list lost the first character of the first name (`strip()` on `git status`
  output) and its MPS field described the sandbox instead of the machine. Both were fixed, tested, and the manifest was re-frozen.
* After the first results: the value labels in the two macro-F1 graphs overlapped the error-bar caps. Only plotting code changed; the re-run
  reproduced identical predictions and metrics (`evaluation_history` shows `reproduced_identical_predictions`).
* No hyperparameter, architecture, seed or checkpoint was changed after viewing test results.

### Phase 5 limitations

* One test season and experimental labels; intervals reflect test-player sampling only, not training randomness or label-definition choices.
* Neural results are for the single seed-42 checkpoints; other seeds would give somewhat different numbers.
* The examples pool excludes low-volume players by design, which is why no correct Stable examples exist for Combined LR.
* The 2025 data is now used; any further modelling must treat it as seen and use a new holdout.

### Phase 5 files

```
results/final_experiment_manifest.json                frozen models, configs, SHA-256 hashes, environment
results/final_test_results.json                       all metrics, bootstraps, validation vs test, test-file hashes, checks
results/final_test_predictions.csv                    one row per test player-week: labels, all 7 predictions and probabilities
results/final_test_examples.json                      real-player examples and shortfall report
results/graphs/final_test_macro_f1.png                macro F1 with bootstrap intervals
results/graphs/final_test_accuracy.png                accuracy
results/graphs/final_test_validation_vs_test_macro_f1.png   validation vs test macro F1
results/graphs/final_test_confusion_matrices.png      7 confusion matrices
results/graphs/final_test_per_class_f1.png            per-class F1
results/graphs/final_test_increasing_precision_recall.png   Increasing precision, recall, F1
results/graphs/final_test_prediction_distribution.png actual vs predicted class counts
```

## Layout

```
data/raw/            downloaded Parquet cache (git-ignored)
data/processed/      derived datasets (git-ignored)
src/
  data_loader.py         nflreadpy download + per-season Parquet cache
  preprocessing.py       cleaning, next-game lookup, labels, chronological splits
  feature_engineering.py rolling features, column groups, leakage checks
  text_features.py       play-by-play text: cleaning, name masking, player-game documents, 3-game windows, TF-IDF
  models.py              dummy / stats / text / combined logistic-regression pipelines, validation tuning
  neural_network.py      PyTorch: device/seeds, train-only scaler + vocabulary, 3 networks, training loop, checkpoints
  neural_experiment.py   --train-neural orchestration: grid, seeds, comparison with baselines, bootstrap, graphs, JSON
  final_evaluation.py    Phase 5: frozen manifest, test-data checks, one-pass CPU inference, bootstraps, examples, outputs
  evaluation.py          accuracy, macro P/R/F1, per-class metrics, confusion matrices, paired + player-clustered bootstrap
  visualization.py       charts
models/              saved models: baseline_*.joblib, neural_*.pt + neural_*_meta.json (git-ignored)
results/graphs/      generated charts
results/baseline_results.json   settings, tuning grids, metrics, coverage, audits of the last --train-baselines run
results/neural_results.json     settings, grids, seeds, metrics, comparisons and checks of the last --train-neural run
results/final_experiment_manifest.json  Phase 5: frozen models, selected configs, SHA-256 of every artifact, environment
results/final_test_results.json         Phase 5: 2025 metrics, bootstraps, validation-vs-test, test-file hashes, checks
results/final_test_predictions.csv      Phase 5: every test row with all 7 models' predictions and probabilities
results/final_test_examples.json        Phase 5: real-player examples for the live demo
tests/               pytest tests (synthetic fixtures live in tests/synthetic.py, unit tests only)
main.py              command-line entry point
```

## Tests

`pytest` runs offline. Tests use tiny hand-written fixtures (fake seasons and team codes) to check logic only;
they are never used for graphs, datasets or results.
