"""Phase 5 tests. SYNTHETIC data only: the real 2025 test set is never touched here."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import polars as pl
import pytest
import torch

import main as main_module
from src import final_evaluation as fe
from src import neural_network as nnet
from src.evaluation import LABELS, clustered_bootstrap_difference, compute_metrics
from src.feature_engineering import AUDIT_COLUMNS, FEATURE_COLUMNS
from src.models import MODEL_NAMES, build_pipeline, to_model_frame
from src.text_features import TFIDF_PARAMS

TOKENS = {"Decreasing": "alpha", "Stable": "beta", "Increasing": "gamma"}
FAST = {**nnet.BASE_CONFIG, "lr": 1e-2, "class_weight": None, "batch_size": 32, "max_epochs": 6, "patience": 3}


# ------------------------------------------------------------------ synthetic world


def make_split(n: int, seed: int, season: int, null_optional: bool = True) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    labels = [LABELS[i] for i in y]
    carries = (rng.integers(0, 12, n) + 5 * y).astype(int)
    targets = rng.integers(0, 8, n).astype(int)
    opp = carries + targets
    share = rng.uniform(0, 0.4, n)
    share_list = [None if (null_optional and rng.random() < 0.05) else float(v) for v in share]
    text = []
    for lab in labels:
        word = lab if rng.random() > 0.3 else LABELS[int(rng.integers(0, 3))]
        text.append(" ".join([TOKENS[word]] * 4 + ["filler", "run", "left"] * 2))
    text = ["" if rng.random() < 0.04 else t for t in text]
    week = (np.arange(n) % 17 + 1).astype(int)
    df = pl.DataFrame({
        "player_id": [f"p{i % 25}" for i in range(n)],
        "player_display_name": [f"Player {i % 25}" for i in range(n)],
        "position": [["RB", "WR", "TE"][i % 3] for i in range(n)],
        "team": [["AAA", "BBB", "CCC"][i % 3] for i in range(n)],
        "season": [season] * n,
        "week": week.tolist(),
        "game_id": [f"{season}_{i:03d}" for i in range(n)],
        "team_game_number": week.tolist(),
        "carries": carries.tolist(),
        "targets": targets.tolist(),
        "opportunities": opp.tolist(),
        "target_share": share_list,
        "avg3_opportunities": (opp * 0.8 + rng.uniform(4, 8, n)).tolist(),
        "avg3_carries": (carries * 0.8 + 2).tolist(),
        "avg3_targets": (targets * 0.8 + 1).tolist(),
        "avg3_receptions": rng.uniform(0, 6, n).tolist(),
        "avg3_rushing_yards": rng.uniform(0, 80, n).tolist(),
        "avg3_receiving_yards": rng.uniform(0, 80, n).tolist(),
        "avg3_fantasy_points_ppr": rng.uniform(0, 20, n).tolist(),
        "role_label": labels,
        "role_label_id": y.tolist(),
        "next_game_id": [f"{season}_n{i:03d}" for i in range(n)],
        "next_game_week": (week + 1).tolist(),
        "next_game_opportunities": rng.integers(0, 30, n).tolist(),
        "role_change": rng.normal(size=n).tolist(),
        "role_threshold": [3.0] * n,
        "label_missing_reason": [None] * n,
    })
    df = df.with_columns(pl.Series("text", text), pl.Series("text_empty", [t == "" for t in text]))
    return df


def write_split(dirpath: Path, name: str, df: pl.DataFrame) -> None:
    stats = df.drop("text", "text_empty")
    stats.write_parquet(dirpath / f"{name}.parquet")
    text = df.select("player_id", "game_id", "season", "week", "text", "text_empty").with_columns(
        pl.lit(3).alias("window_n_plays"), pl.lit(3).alias("window_games_with_text")
    )
    text.write_parquet(dirpath / f"text_{name}.parquet")


def build_world(root: Path) -> SimpleNamespace:
    proc, models, results = root / "processed", root / "models", root / "results"
    for d in (proc, models, results):
        d.mkdir(parents=True)
    train = pl.concat([make_split(150, 1, 2022), make_split(150, 2, 2023)])
    valid = make_split(150, 3, 2024)
    test = make_split(120, 4, 2025)
    for name, df in (("train", train), ("validation", valid), ("test", test)):
        write_split(proc, name, df)
    pl.concat([train, valid, test]).select(
        "player_id", "season", "week", "game_id", "team_game_number", "carries", "targets", "opportunities"
    ).write_parquet(proc / "player_weeks_features.parquet")
    (proc / "preparation_report.json").write_text(json.dumps({"counts": {"labeled_rows": train.height + valid.height + test.height}}))

    # sklearn baselines (train only)
    base_sel, base_val = {}, {}
    ytr = train["role_label"].to_list()
    for kind in ("dummy", "stats", "text", "combined"):
        pipe = build_pipeline(kind, C=1.0, class_weight=None if kind == "dummy" else "balanced")
        pipe.fit(to_model_frame(train), ytr)
        joblib.dump(pipe, models / f"baseline_{kind}.joblib")
        base_sel[MODEL_NAMES[kind]] = {"C": 1.0, "class_weight": None if kind == "dummy" else "balanced"}
        base_val[MODEL_NAMES[kind]] = compute_metrics(valid["role_label"].to_list(), pipe.predict(to_model_frame(valid)))
    fe.write_json({"tfidf_params": TFIDF_PARAMS, "selected": base_sel, "validation_metrics": base_val},
                  results / "baseline_results.json")

    # neural nets (CPU, tiny)
    pre = nnet.Preprocessor.fit(train)
    tr, va = pre.transform(train), pre.transform(valid)
    neural_sel, neural_val = {}, {}
    for kind in nnet.NN_KINDS:
        run = nnet.train_run(kind, tr, va, len(pre.vocab), FAST, seed=42, device=torch.device("cpu"))
        nnet.save_checkpoint(models / f"neural_{kind}.pt", run, pre)
        neural_sel[nnet.NN_NAMES[kind]] = {
            "lr": FAST["lr"], "class_weight": FAST["class_weight"], "batch_size": FAST["batch_size"],
            "seed": 42, "best_epoch": run.best_epoch,
        }
        neural_val[nnet.NN_NAMES[kind]] = run.metrics
    base_config = {k: v for k, v in FAST.items() if k not in ("lr", "class_weight")}
    fe.write_json({"base_config": base_config, "selected": neural_sel, "validation_metrics": neural_val},
                  results / "neural_results.json")
    return SimpleNamespace(root=root, train=train, valid=valid, test=test)


@pytest.fixture(scope="module")
def base_world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("final_world"))


@pytest.fixture()
def env(base_world, tmp_path):
    """A private copy of the synthetic project tree for each test (tests may corrupt files)."""
    root = tmp_path / "copy"
    shutil.copytree(base_world.root, root)
    paths = fe.FinalPaths(processed=root / "processed", models=root / "models", results=root / "results")
    return SimpleNamespace(paths=paths, root=root, train=base_world.train, valid=base_world.valid, test=base_world.test)


def run_eval(env, **kw):
    kw.setdefault("deep_checks", False)
    kw.setdefault("make_plots", False)
    kw.setdefault("n_boot", 100)
    kw.setdefault("log", lambda *_: None)
    return fe.evaluate_test(env.paths, **kw)


def quiet_freeze(env):
    return fe.freeze_experiment(env.paths, log=lambda *_: None)


# ------------------------------------------------------------------ loading / no retraining


def test_frozen_models_load_and_predict_without_any_training(env, monkeypatch):
    models = fe.load_frozen_models(env.paths)
    assert list(models) == [s.key for s in fe.FROZEN_MODELS] and len(models) == 7
    test = pl.read_parquet(env.paths.test_stats).join(
        pl.read_parquet(env.paths.test_text).select("player_id", "game_id", "text"), on=["player_id", "game_id"], how="left")

    def boom(*a, **k):
        raise AssertionError("training/fitting attempted")

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    monkeypatch.setattr(Pipeline, "fit", boom)
    monkeypatch.setattr(LogisticRegression, "fit", boom)
    monkeypatch.setattr(TfidfVectorizer, "fit", boom)
    monkeypatch.setattr(TfidfVectorizer, "fit_transform", boom)
    monkeypatch.setattr(nnet, "train_run", boom)
    monkeypatch.setattr(torch.optim.Adam, "step", boom)
    for key, fm in models.items():
        labels, proba = fm.predict(test)
        assert proba.shape == (test.height, 3) and labels.shape == (test.height,)
        assert set(labels) <= set(LABELS) and np.allclose(proba.sum(1), 1.0, atol=1e-5)


def test_probability_columns_follow_label_order_not_sklearn_alphabetical(env):
    models = fe.load_frozen_models(env.paths)
    fm = models["baseline_combined"]
    test = pl.read_parquet(env.paths.test_stats).join(
        pl.read_parquet(env.paths.test_text).select("player_id", "game_id", "text"), on=["player_id", "game_id"], how="left")
    labels, proba = fm.predict(test)
    assert list(fm.obj.classes_) == ["Decreasing", "Increasing", "Stable"]  # alphabetical in sklearn
    assert (np.array(LABELS)[proba.argmax(1)] == labels).all()  # LABELS order, matched by name


def test_no_training_guard_blocks_fitting_and_restores_everything():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    original_train_run, original_fit = nnet.train_run, nnet.Vocabulary.__dict__["fit"]
    with fe.no_training_guard():
        with pytest.raises(RuntimeError, match="forbidden"):
            LogisticRegression().fit(np.zeros((4, 2)), [0, 1, 0, 1])
        with pytest.raises(RuntimeError, match="forbidden"):
            Pipeline([("clf", LogisticRegression())]).fit(np.zeros((4, 2)), [0, 1, 0, 1])
        with pytest.raises(RuntimeError, match="forbidden"):
            nnet.train_run()
        with pytest.raises(RuntimeError, match="forbidden"):
            nnet.Vocabulary.fit(["a b"])
    LogisticRegression().fit(np.array([[0.0], [1.0], [0.0], [1.0]]), [0, 1, 0, 1])  # works again
    assert nnet.train_run is original_train_run and nnet.Vocabulary.__dict__["fit"] is original_fit
    assert nnet.Vocabulary.fit(["ab ab cd cd"], min_freq=1).itos[2:] == ["ab", "cd"]


def test_predictions_depend_only_on_features_and_text(env):
    """Labels and audit/future columns can be removed or scrambled without changing any prediction."""
    models = fe.load_frozen_models(env.paths)
    test = fe.load_test_data(env.paths, env.test.height)[0]
    inputs_only = test.select(FEATURE_COLUMNS + ["text"])
    scrambled = test.with_columns(
        pl.col("role_label").reverse().alias("role_label"),
        pl.col("next_game_opportunities").reverse().alias("next_game_opportunities"),
    )
    for key, fm in models.items():
        a, pa = fm.predict(test)
        b, pb = fm.predict(inputs_only)
        c, pc = fm.predict(scrambled)
        assert (a == b).all() and (a == c).all() and np.allclose(pa, pb) and np.allclose(pa, pc)
    assert not set(FEATURE_COLUMNS) & set(AUDIT_COLUMNS)


# ------------------------------------------------------------------ freeze / manifest


def test_freeze_does_not_need_or_open_the_test_files(env):
    env.paths.test_stats.unlink()
    env.paths.test_text.unlink()
    manifest = quiet_freeze(env)
    assert manifest["test_data_opened_during_freeze"] is False
    assert manifest["splits"]["test"]["expected_rows"] == env.test.height  # derived from the prep report
    assert env.paths.manifest.exists() and not env.paths.test_stats.exists()


def test_manifest_records_models_hashes_seeds_and_environment(env):
    m = quiet_freeze(env)
    assert [e["key"] for e in m["models"]] == [s.key for s in fe.FROZEN_MODELS]
    for e in m["models"]:
        assert e["artifact"]["sha256"] == fe.sha256_file(env.paths.models / Path(e["artifact"]["path"]).name)
        assert "selected_configuration" in e and "stored_validation_macro_f1" in e
    assert set(m["artifacts"]["results_files"]) == {"baseline_results.json", "neural_results.json"}
    assert m["label_mapping"]["labels"] == LABELS
    assert m["features"]["feature_columns"] == FEATURE_COLUMNS
    assert "target_share" in m["features"]["optional_features"]
    assert m["seeds"]["neural_primary_checkpoint_seed"] == 42 and m["seeds"]["bootstrap_seed"] == 42
    assert m["splits"]["train"]["seasons"] == [2022, 2023] and m["splits"]["test"]["seasons"] == [2025]
    assert m["bootstrap"]["resamples"] == 1000 and len(m["bootstrap"]["comparisons"]) == 6
    assert m["reference_model"]["key"] == "baseline_combined"
    assert m["environment"]["libraries"]["torch"] and m["environment"]["libraries"]["scikit-learn"]
    assert m["environment"]["final_evaluation_inference_device"] == "cpu"
    assert set(m["git"]) == {"commit", "branch", "dirty", "dirty_files"}
    assert all(m["checks"]["saved_models_reproduce_stored_validation_metrics"][k]["identical"] for k in m["checks"]["saved_models_reproduce_stored_validation_metrics"])
    assert all(v["all_match_train_only_fit"] for v in m["checks"]["preprocessing_equals_train_only_refit"].values())
    json.loads(env.paths.manifest.read_text())  # valid JSON on disk


def test_refreezing_verifies_but_does_not_rewrite_and_detects_changed_artifacts(env):
    first = quiet_freeze(env)
    text_before = env.paths.manifest.read_text()
    again = quiet_freeze(env)
    assert again["frozen_at"] == first["frozen_at"] and env.paths.manifest.read_text() == text_before
    with open(env.paths.models / "neural_text.pt", "ab") as fh:
        fh.write(b"x")
    with pytest.raises(fe.FrozenArtifactsChanged):
        quiet_freeze(env)
    with pytest.raises(fe.FrozenArtifactsChanged):
        run_eval(env)


def test_selected_config_mismatch_is_rejected(env):
    path = env.paths.baseline_results
    doc = json.loads(path.read_text())
    doc["selected"][MODEL_NAMES["combined"]]["C"] = 10.0
    path.write_text(json.dumps(doc))
    with pytest.raises(fe.FrozenConfigMismatch, match="selected"):
        quiet_freeze(env)
    assert not env.paths.manifest.exists()


def test_neural_checkpoint_config_mismatch_is_rejected(env):
    path = env.paths.neural_results
    doc = json.loads(path.read_text())
    doc["selected"][nnet.NN_NAMES["stats"]]["lr"] = 0.5
    path.write_text(json.dumps(doc))
    with pytest.raises(fe.FrozenConfigMismatch, match="lr"):
        quiet_freeze(env)


def test_stored_validation_metrics_must_be_reproduced_exactly(env):
    doc = json.loads(env.paths.baseline_results.read_text())
    doc["validation_metrics"][MODEL_NAMES["stats"]]["macro_f1"] += 0.01
    env.paths.baseline_results.write_text(json.dumps(doc))
    with pytest.raises(fe.FrozenConfigMismatch, match="validation"):
        quiet_freeze(env)


def test_missing_artifacts_give_clear_guidance(env):
    (env.paths.models / "neural_combined.pt").unlink()
    with pytest.raises(fe.MissingArtifactsError, match="--train-neural"):
        quiet_freeze(env)
    env.paths.baseline_results.unlink()
    with pytest.raises(fe.MissingArtifactsError, match="--train-baselines"):
        quiet_freeze(env)


def test_preprocessing_is_train_only_and_a_train_plus_test_fit_is_detected(env):
    models = fe.load_frozen_models(env.paths)
    report = fe.verify_train_only_preprocessing(models, env.train)
    assert set(report) == {k for k in models if not k.endswith("dummy")}
    leaky = pl.concat([env.train, env.test.with_columns(pl.lit(" delta " * 50).alias("text"))])
    with pytest.raises(fe.FrozenConfigMismatch, match="train-only"):
        fe.verify_train_only_preprocessing(models, leaky)


# ------------------------------------------------------------------ test data validation


def mutate(env, fn, name="test.parquet", text=False):
    """Apply ``fn`` to the stats file (or only the text file if ``text``); with ``text=None`` to both
    (the text file is skipped when ``fn`` needs columns it does not have)."""
    if text is None:
        mutate(env, fn)
        try:
            mutate(env, fn, text=True)
        except pl.exceptions.ColumnNotFoundError:
            pass
        return
    path = env.paths.processed / (f"text_{name}" if text else name)
    pl.read_parquet(path).pipe(fn).write_parquet(path)


@pytest.mark.parametrize(
    "fn,match",
    [
        (lambda d: d.with_columns(pl.lit(2024).alias("season")), "seasons"),
        (lambda d: d.head(100), "expected"),
        (lambda d: pl.concat([d, d.head(1)]), "duplicate"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(None).otherwise(pl.col("player_id")).alias("player_id")), "player_id"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(None).otherwise(pl.col("role_label")).alias("role_label")), "role_label"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(pl.lit("Sideways")).otherwise(pl.col("role_label")).alias("role_label")), "unknown role_label"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(pl.col("role_label_id") + 1).otherwise(pl.col("role_label_id")).alias("role_label_id")), "role_label_id"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(None).otherwise(pl.col("carries")).alias("carries")), "required feature 'carries'"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(None).otherwise(pl.col("avg3_opportunities")).alias("avg3_opportunities")), "avg3_opportunities"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(float("inf")).otherwise(pl.col("avg3_receptions")).alias("avg3_receptions")), "infinite"),
        (lambda d: d.drop("carries"), "missing required columns"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(99).otherwise(pl.col("opportunities")).alias("opportunities")), "opportunities"),
        (lambda d: d.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(pl.lit("QB")).otherwise(pl.col("position")).alias("position")), "positions"),
        (lambda d: d.with_columns((pl.col("week") - 5).alias("next_game_week")), "next game"),
        (lambda d: d.with_columns(pl.col("carries").cast(pl.String)), "numeric"),
    ],
)
def test_invalid_test_inputs_are_rejected(env, fn, match):
    mutate(env, fn, text=None)
    with pytest.raises(fe.TestDataError, match=match):
        fe.load_test_data(env.paths, env.test.height)


def test_text_file_misalignment_is_rejected(env):
    mutate(env, lambda d: d.reverse(), name="test.parquet", text=True)
    with pytest.raises(fe.TestDataError, match="aligned"):
        fe.load_test_data(env.paths, env.test.height)
    mutate(env, lambda d: d.reverse(), text=True)  # undo the reversal, then duplicate a key
    mutate(env, lambda d: d.with_columns(
        pl.when(pl.int_range(pl.len()) == 1).then(pl.col("game_id").first()).otherwise(pl.col("game_id")).alias("game_id"),
        pl.when(pl.int_range(pl.len()) == 1).then(pl.col("player_id").first()).otherwise(pl.col("player_id")).alias("player_id"),
    ), text=True)
    with pytest.raises(fe.TestDataError, match="duplicate"):
        fe.load_test_data(env.paths, env.test.height)


def test_text_empty_flag_must_agree_with_text(env):
    mutate(env, lambda d: d.with_columns(pl.lit(False).alias("text_empty")), text=True, name="test.parquet")
    with pytest.raises(fe.TestDataError, match="text_empty"):
        fe.load_test_data(env.paths, env.test.height)


def test_missing_text_file_is_a_missing_artifact_not_a_crash(env):
    env.paths.test_text.unlink()
    with pytest.raises(fe.MissingArtifactsError, match="--train-baselines"):
        fe.load_test_data(env.paths, env.test.height)


def test_missing_optional_features_are_allowed_and_imputed(env):
    mutate(env, lambda d: d.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("target_share"),
        pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(pl.col("avg3_receiving_yards")).alias("avg3_receiving_yards"),
    ))
    doc = run_eval(env)
    assert doc["test_data_checks"]["optional_feature_missing_counts"]["target_share"] == env.test.height
    assert doc["test_data_checks"]["optional_feature_missing_counts"]["avg3_receiving_yards"] > 0
    probs = pl.read_csv(env.paths.predictions)
    assert probs.height == env.test.height
    assert np.isfinite(probs.select(pl.col("^p_.*$")).to_numpy()).all()  # no NaN reached the outputs


# ------------------------------------------------------------------ the evaluation itself


@pytest.fixture()
def evaluated(env):
    doc = run_eval(env)
    return env, doc


def test_evaluation_writes_outputs_and_records_test_file_hashes(evaluated):
    env, doc = evaluated
    for p in (env.paths.final_results, env.paths.predictions, env.paths.examples, env.paths.manifest):
        assert p.exists()
    assert doc["test_set_used_for_selection_or_tuning"] is False and doc["inference_device"] == "cpu"
    ti = doc["test_inputs"]
    assert ti["test_statistics"]["file_sha256"] == fe.sha256_file(env.paths.test_stats)
    assert ti["test_text"]["file_sha256"] == fe.sha256_file(env.paths.test_text)
    assert ti["test_statistics"]["content_sha256"] == fe.dataframe_content_sha256(pl.read_parquet(env.paths.test_stats))
    assert ti["test_text"]["content_sha256"] == fe.dataframe_content_sha256(pl.read_parquet(env.paths.test_text))
    assert doc["test_data_checks"]["rows"] == env.test.height
    assert doc["manifest"]["sha256"] == fe.sha256_file(env.paths.manifest)
    assert doc["weights_unchanged_during_evaluation"] and doc["training_forbidden_during_inference"]


def test_artifacts_and_weights_are_unchanged_by_evaluation(evaluated):
    env, doc = evaluated
    manifest = json.loads(env.paths.manifest.read_text())
    for key, entry in manifest["artifacts"]["models"].items():
        assert fe.sha256_file(fe.SPEC_BY_KEY[key].artifact(env.paths)) == entry["sha256"]
    for name, entry in manifest["artifacts"]["results_files"].items():
        assert fe.sha256_file(env.paths.results / name) == entry["sha256"]


def test_test_split_changes_nothing_in_frozen_preprocessing(env):
    """Identical saved artifacts whatever the test data contains (nothing is refit on it)."""
    quiet_freeze(env)
    before = fe.artifact_digests(env.paths)
    mutate(env, lambda d: d.with_columns((pl.col("avg3_receptions") * 100).alias("avg3_receptions")))
    mutate(env, lambda d: d.with_columns(pl.lit(" brand new words " * 20).alias("text"), pl.lit(False).alias("text_empty")), text=True)
    run_eval(env)
    assert fe.artifact_digests(env.paths) == before


def test_metrics_match_hand_computed_values_and_saved_csv(evaluated):
    env, doc = evaluated
    csv = pl.read_csv(env.paths.predictions)
    assert csv.height == env.test.height == doc["test_data_checks"]["rows"]
    assert csv["player_id"].to_list() == env.test["player_id"].to_list()  # row order preserved
    y = csv["role_label"].to_list()
    for spec in fe.FROZEN_MODELS:
        pred = csv[f"pred_{spec.key}"].to_list()
        m = doc["test_metrics"][spec.name]
        n = len(y)
        cm = np.zeros((3, 3), dtype=int)
        for t, p in zip(y, pred):
            cm[LABELS.index(t), LABELS.index(p)] += 1
        assert m["confusion_matrix"] == cm.tolist()
        assert m["accuracy"] == pytest.approx(np.trace(cm) / n)
        f1s = []
        for j, lab in enumerate(LABELS):
            tp, fp, fn = cm[j, j], cm[:, j].sum() - cm[j, j], cm[j, :].sum() - cm[j, j]
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            f1s.append(f1)
            assert m["per_class"][lab]["precision"] == pytest.approx(prec)
            assert m["per_class"][lab]["recall"] == pytest.approx(rec)
            assert m["per_class"][lab]["f1"] == pytest.approx(f1)
        assert m["macro_f1"] == pytest.approx(float(np.mean(f1s)))
        assert m["true_counts"] == {lab: y.count(lab) for lab in LABELS}
        assert m["predicted_counts"] == {lab: pred.count(lab) for lab in LABELS}
        probs = csv.select([f"p_{spec.key}_{lab}" for lab in LABELS]).to_numpy()
        assert np.allclose(probs.sum(1), 1.0, atol=1e-5)
        assert (np.array(LABELS)[probs.argmax(1)] == np.array(pred)).all() or spec.kind == "dummy"


def test_json_outputs_round_trip_and_are_consistent(evaluated):
    env, doc = evaluated
    on_disk = json.loads(env.paths.final_results.read_text())
    assert on_disk["test_metrics"] == json.loads(json.dumps(doc["test_metrics"]))
    assert on_disk["bootstrap_comparisons"] == json.loads(json.dumps(doc["bootstrap_comparisons"]))
    assert set(on_disk["test_metrics"]) == {s.name for s in fe.FROZEN_MODELS}
    assert {r["model"] for r in on_disk["validation_vs_test"]} == set(on_disk["test_metrics"])
    row = next(r for r in on_disk["validation_vs_test"] if r["model"] == MODEL_NAMES["combined"])
    assert row["macro_f1_change"] == pytest.approx(row["test_macro_f1"] - row["validation_macro_f1"])
    assert on_disk["validation_metrics"][MODEL_NAMES["stats"]]["macro_f1"] == pytest.approx(
        json.loads(env.paths.baseline_results.read_text())["validation_metrics"][MODEL_NAMES["stats"]]["macro_f1"])
    ex = json.loads(env.paths.examples.read_text())
    assert ex["reference_model"] == MODEL_NAMES["combined"] and ex["examples"]
    assert on_disk["outputs"]["predictions_sha256"] == fe.sha256_file(env.paths.predictions)
    assert "live_demo_artifacts" in on_disk and "distribution_shift" in on_disk


def test_distribution_shift_is_descriptive_and_complete(evaluated):
    _, doc = evaluated
    d = doc["distribution_shift"]
    for name in ("train", "validation", "test"):
        assert sum(d["label_shares"][name].values()) == pytest.approx(1.0)
        assert 0 <= d["empty_text_share"][name] <= 1
    assert set(d["feature_mean_shift_in_train_std_units"]["test"]) == set(FEATURE_COLUMNS)


# ------------------------------------------------------------------ bootstrap


def _preds(env):
    models = fe.load_frozen_models(env.paths)
    test = fe.load_test_data(env.paths, env.test.height)[0]
    return test, {k: m.predict(test) for k, m in models.items()}


def test_bootstrap_is_reproducible_paired_and_player_clustered(env):
    test, preds = _preds(env)
    y, groups = test["role_label"].to_list(), test["player_id"].to_list()
    a = fe.run_bootstraps(y, groups, preds, 200, 42)
    b = fe.run_bootstraps(y, groups, preds, 200, 42)
    c = fe.run_bootstraps(y, groups, preds, 200, 7)
    assert a == b and a != c
    assert [(r["model_a"], r["model_b"]) for r in a] == [(fe.NAME_BY_KEY[x], fe.NAME_BY_KEY[z]) for _, x, z in fe.COMPARISONS]
    assert len(a) == 6 and all(r["clusters"] == len(set(groups)) and r["n_boot"] == 200 and r["seed"] == 42 for r in a)
    first = a[0]["metrics"]["macro_f1"]
    direct = clustered_bootstrap_difference(y, preds["baseline_combined"][0], preds["baseline_stats"][0], groups, LABELS, 200, 42)
    assert first == direct["metrics"]["macro_f1"]


def test_bootstrap_of_identical_models_is_exactly_zero(env):
    test, preds = _preds(env)
    same = {"a": preds["baseline_stats"], "b": preds["baseline_stats"]}
    res = clustered_bootstrap_difference(test["role_label"].to_list(), same["a"][0], same["b"][0], test["player_id"].to_list(), LABELS, 50, 42)
    m = res["metrics"]["macro_f1"]
    assert m["point_difference"] == m["ci95_low"] == m["ci95_high"] == 0.0
    assert "includes 0" in fe.interpret_interval(m["ci95_low"], m["ci95_high"])
    assert "excludes 0" in fe.interpret_interval(0.1, 0.2) and "second model" in fe.interpret_interval(-0.2, -0.1)


def test_per_model_ci_contains_point_estimate_scale(env):
    test, preds = _preds(env)
    cis = fe.per_model_cis(test["role_label"].to_list(), test["player_id"].to_list(), preds, 100, 42)
    assert set(cis) == {s.name for s in fe.FROZEN_MODELS}
    for name, ci in cis.items():
        m = ci["metrics"]["macro_f1"]
        assert 0 <= m["ci95_low"] <= m["ci95_high"] <= 1


# ------------------------------------------------------------------ examples


def test_examples_are_deterministic_cover_all_cells_and_match_source_rows(env):
    test, preds = _preds(env)
    history = pl.read_parquet(env.paths.processed / "player_weeks_features.parquet")
    a = fe.select_examples(test, preds, history=history)
    b = fe.select_examples(test, preds, history=history)
    assert a == b
    assert len(a["cells"]) == 6 and {(c["actual_label"], c["reference_model_prediction"]) for c in a["cells"]} == {
        (l, o) for l in LABELS for o in ("correct", "incorrect")}
    players = [e["player_id"] for e in a["examples"]]
    assert len(players) == len(set(players))
    assert a["examples"] and all(c["selected"] <= fe.EXAMPLES_PER_CELL for c in a["cells"])
    assert {e["selection_cell"]["reference_model_prediction"] for e in a["examples"]} == {"correct", "incorrect"}  # not cherry-picked
    for e in a["examples"]:
        row = test.filter((pl.col("player_id") == e["player_id"]) & (pl.col("game_id") == e["game_id"])).row(0, named=True)
        assert row["text"].strip() and row["avg3_opportunities"] >= fe.EXAMPLE_MIN_AVG3_OPPORTUNITIES
        assert e["actual_label"] == row["role_label"] and e["team"] == row["team"] and e["week"] == row["week"]
        assert e["player_name"] == row["player_display_name"] and e["position"] == row["position"]
        assert e["actual_next_game_opportunities"] == row["next_game_opportunities"]
        assert e["recent_games_oldest_to_current"][-1]["opportunities"] == row["opportunities"]
        for spec in fe.FROZEN_MODELS:
            pr = e["predictions"][spec.name]
            assert pr["correct"] == (pr["label"] == e["actual_label"]) and sum(pr["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
        ref = e["predictions"][MODEL_NAMES["combined"]]["correct"]
        assert ref == (e["selection_cell"]["reference_model_prediction"] == "correct")
        assert len(e["text_excerpt"]) <= fe.EXCERPT_CHARS + 3


def test_example_selection_does_not_depend_on_row_order(env):
    test, preds = _preds(env)
    perm = np.random.default_rng(0).permutation(test.height)
    shuffled = test[perm.tolist()]
    sp = {k: (l[perm], p[perm]) for k, (l, p) in preds.items()}
    a = fe.select_examples(test, preds)
    b = fe.select_examples(shuffled, sp)
    assert sorted((e["player_id"], e["game_id"]) for e in a["examples"]) == sorted((e["player_id"], e["game_id"]) for e in b["examples"])


def test_example_shortfalls_are_reported_not_fatal(env):
    test, preds = _preds(env)
    small = test.head(9)
    sp = {k: (l[:9], p[:9]) for k, (l, p) in preds.items()}
    out = fe.select_examples(small, sp, per_cell=2, min_avg3=0.0)
    assert out["shortfalls"] and all(c["shortfall"] == c["requested"] - c["selected"] > 0 for c in out["shortfalls"])
    assert len(out["examples"]) == sum(c["selected"] for c in out["cells"])
    none = fe.select_examples(small, sp, per_cell=2, min_avg3=1e9)
    assert none["examples"] == [] and all(c["shortfall"] == 2 for c in none["cells"])
    no_text = fe.select_examples(small.with_columns(pl.lit("").alias("text")), sp, min_avg3=0.0)
    assert no_text["examples"] == [] and no_text["pool_size"] == 0


# ------------------------------------------------------------------ rerun policy


def test_rerun_reproduces_identical_predictions_and_extends_history(env):
    first = run_eval(env)
    assert first["evaluation_history"][0]["outcome"] == "first_evaluation"
    csv_before = env.paths.predictions.read_text()
    second = run_eval(env)
    assert [h["outcome"] for h in second["evaluation_history"]] == ["first_evaluation", "reproduced_identical_predictions"]
    assert second["prediction_digest"] == first["prediction_digest"] and env.paths.predictions.read_text() == csv_before
    assert second["test_metrics"] == first["test_metrics"]


def test_rerun_refuses_to_overwrite_conflicting_results(env):
    run_eval(env)
    doc = json.loads(env.paths.final_results.read_text())
    doc["prediction_digest"]["labels_sha256"]["baseline_stats"] = "0" * 64
    env.paths.final_results.write_text(json.dumps(doc))
    before = env.paths.final_results.read_text()
    with pytest.raises(fe.ResultsConflict, match="write-once"):
        run_eval(env)
    assert env.paths.final_results.read_text() == before


def test_rerun_refuses_if_test_files_changed(env):
    run_eval(env)
    mutate(env, lambda d: d.with_columns((pl.col("avg3_receptions") + 1).alias("avg3_receptions")))
    with pytest.raises(fe.ResultsConflict):
        run_eval(env)


def test_evaluation_requires_frozen_manifest_first(env):
    assert not env.paths.manifest.exists()
    run_eval(env)
    assert env.paths.manifest.exists()  # written before the test files were opened


def test_test_file_is_not_opened_before_manifest_exists(env, monkeypatch):
    opened: list[str] = []
    orig = pl.read_parquet

    def spy(path, *a, **k):
        opened.append((Path(path).name, env.paths.manifest.exists()))
        return orig(path, *a, **k)

    monkeypatch.setattr(pl, "read_parquet", spy)
    run_eval(env)
    test_opens = [m for n, m in opened if n in ("test.parquet", "text_test.parquet")]
    assert test_opens and all(test_opens)  # every test read happened after the manifest was written


# ------------------------------------------------------------------ demo artifacts


def test_live_demo_needs_only_the_documented_artifacts_and_no_retraining(env, tmp_path, monkeypatch):
    quiet_freeze(env)
    manifest = json.loads(env.paths.manifest.read_text())
    required = manifest["live_demo_artifacts"]["required_models"]
    assert required == [f"models/{Path(s.artifact(env.paths)).name}" for s in fe.FROZEN_MODELS]
    demo_models = tmp_path / "demo_models"
    demo_models.mkdir()
    for rel in required:  # copy ONLY the documented model files
        shutil.copy(env.root / rel, demo_models / Path(rel).name)
    monkeypatch.setattr(nnet, "train_run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("retrained")))
    demo = fe.load_frozen_models(fe.FinalPaths(models=demo_models))
    row = env.test.head(5).select(FEATURE_COLUMNS + ["text"])
    for key, fm in demo.items():
        with fe.no_training_guard():
            labels, proba = fm.predict(row)
        assert labels.shape == (5,) and proba.shape == (5, 3)
    # identical to the evaluation copy of the models
    ref = fe.load_frozen_models(env.paths)
    for key in demo:
        assert (demo[key].predict(row)[0] == ref[key].predict(row)[0]).all()
    assert manifest["live_demo_artifacts"]["required_input_columns"] == FEATURE_COLUMNS + ["text"]
    assert "regeneration" in manifest["live_demo_artifacts"]


# ------------------------------------------------------------------ graphs, report, CLI


def test_all_seven_final_graphs_are_created(env):
    doc = run_eval(env, make_plots=True)
    names = sorted(Path(p).name for p in doc["outputs"]["graphs"])
    assert names == sorted([
        "final_test_macro_f1.png", "final_test_accuracy.png", "final_test_validation_vs_test_macro_f1.png",
        "final_test_confusion_matrices.png", "final_test_per_class_f1.png",
        "final_test_increasing_precision_recall.png", "final_test_prediction_distribution.png",
    ])
    for g in names:
        assert (env.paths.graphs_dir / g).stat().st_size > 1000


def test_console_report_lists_every_model_and_comparison(evaluated):
    _, doc = evaluated
    text = fe.format_final_report(doc)
    for spec in fe.FROZEN_MODELS:
        assert spec.name in text
    for label, _, _ in fe.COMPARISONS:
        assert label in text
    assert "Confusion matrices" in text and "Validation (2024) vs test (2025)" in text


def test_cli_registers_phase5_flags_and_keeps_existing_ones():
    args = main_module.build_parser().parse_args(["--evaluate-test", "--freeze-experiment"])
    assert args.evaluate_test and args.freeze_experiment
    old = main_module.build_parser().parse_args(["--check-data", "--prepare-data", "--train-baselines", "--train-neural", "--device", "cpu"])
    assert old.check_data and old.prepare_data and old.train_baselines and old.train_neural and old.device == "cpu"
    assert not old.evaluate_test and not old.freeze_experiment


def test_cli_reports_missing_artifacts_clearly_and_exits_nonzero(monkeypatch, capsys):
    def fail(*a, **k):
        raise fe.MissingArtifactsError("run `python main.py --train-neural` first")

    monkeypatch.setattr(fe, "evaluate_test", fail)
    assert main_module.main(["--evaluate-test"]) == 1
    assert "--train-neural" in capsys.readouterr().err


def test_cli_dispatches_freeze(monkeypatch, capsys):
    called = {}

    def stub(*a, **k):
        called["yes"] = True
        return {"models": [1] * 7, "git": {"commit": "abc", "dirty": True}, "test_data_opened_during_freeze": False}

    monkeypatch.setattr(fe, "freeze_experiment", stub)
    assert main_module.main(["--freeze-experiment"]) == 0 and called
    assert "Models frozen: 7" in capsys.readouterr().out


def test_git_info_lists_dirty_files_with_intact_names(tmp_path):
    import subprocess

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    try:
        git("init", "-q")
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("cannot create a scratch git repository in this environment")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / ".hidden").write_text("1")
    (tmp_path / "b.txt").write_text("1")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    clean = fe.git_info(tmp_path)
    assert clean["dirty"] is False and clean["dirty_files"] == [] and len(clean["commit"]) == 40
    (tmp_path / ".hidden").write_text("2")
    (tmp_path / "new.txt").write_text("3")
    dirty = fe.git_info(tmp_path)
    assert dirty["dirty"] is True and sorted(dirty["dirty_files"]) == [".hidden", "new.txt"]
