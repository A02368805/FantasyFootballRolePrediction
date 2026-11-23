"""Neural-network tests. SYNTHETIC data only: never used for research results."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import neural_experiment as nexp
from src import neural_network as nnet
from src.evaluation import LABELS, clustered_bootstrap_difference, compute_metrics, paired_bootstrap_macro_f1
from src.feature_engineering import FEATURE_COLUMNS

TOKENS = {"Decreasing": "alpha", "Stable": "beta", "Increasing": "gamma"}
FAST = {**nnet.BASE_CONFIG, "lr": 1e-2, "class_weight": None, "batch_size": 32, "max_epochs": 40, "patience": 10}


def make_df(n: int, seed: int, nan_rate: float = 0.05, season: int = 2030) -> pl.DataFrame:
    """Separable toy data: stats feature 0 and a class-specific word both carry the label."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    stats = rng.normal(size=(n, len(FEATURE_COLUMNS)))
    stats[:, 0] += (y - 1) * 4.0
    stats[rng.random(stats.shape) < nan_rate] = np.nan
    labels = [LABELS[i] for i in y]
    text = [" ".join([TOKENS[l]] * 4 + ["filler", "run", "left"] * 2) for l in labels]
    data = {c: stats[:, j] for j, c in enumerate(FEATURE_COLUMNS)}
    data.update(
        {
            "player_id": [f"p{i % 20}" for i in range(n)],
            "game_id": [f"{season}_{i:03d}" for i in range(n)],
            "season": [season] * n,
            "text": text,
            "role_label": labels,
            "next_opportunities": rng.integers(0, 30, n).tolist(),  # future-derived audit column
        }
    )
    return pl.DataFrame(data)


@pytest.fixture(scope="module")
def frames():
    return make_df(300, 1, season=2030), make_df(150, 2, season=2031)


@pytest.fixture(scope="module")
def prepared(frames):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    return pre, pre.transform(train), pre.transform(valid)


# ---------------------------------------------------------------- shapes / loss / labels


@pytest.mark.parametrize("kind", nnet.NN_KINDS)
def test_output_shapes(kind, prepared):
    pre, tr, _ = prepared
    model = nnet.build_model(kind, len(FEATURE_COLUMNS), len(pre.vocab), nnet.BASE_CONFIG)
    logits = model(tr.stats[:7], tr.ids[:7])
    assert logits.shape == (7, 3)
    assert torch.isfinite(logits).all()


def test_architecture_dimensions_follow_the_documented_design():
    cfg = nnet.BASE_CONFIG
    mlp = nnet.StatsMLP(11, cfg)
    assert [m.out_features for m in mlp.net if isinstance(m, torch.nn.Linear)] == [64, 32, 3]
    text = nnet.TextNet(50, cfg)
    assert text.encoder.embedding.embedding_dim == 128 and text.encoder.embedding.padding_idx == nnet.PAD_ID
    comb = nnet.CombinedNet(11, 50, cfg)
    assert comb.head[0].in_features == 32 + 64  # concatenated learned representations
    # genuinely joint: one loss reaches both branches
    stats, ids = torch.randn(4, 11), torch.randint(2, 50, (4, 6))
    comb(stats, ids).sum().backward()
    assert comb.stats_branch[0].weight.grad.abs().sum() > 0
    assert comb.text_branch.embedding.weight.grad.abs().sum() > 0


def test_weighted_cross_entropy_matches_torch_and_manual_calculation():
    logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3], [-1.0, 0.0, 2.0]])
    y = torch.tensor([0, 1, 2])
    w = torch.tensor([1.0, 2.0, 4.0])
    assert torch.isclose(nnet.weighted_cross_entropy(logits, y, w), F.cross_entropy(logits, y, weight=w))
    assert torch.isclose(nnet.weighted_cross_entropy(logits, y, None), F.cross_entropy(logits, y))
    logp = torch.log_softmax(logits, 1)
    manual = -(w[y] * logp[torch.arange(3), y]).sum() / w[y].sum()
    assert torch.isclose(nnet.weighted_cross_entropy(logits, y, w), manual)
    # batched sums are additive, so evaluation over batches equals one full pass
    s1, n1 = nnet.loss_sum_and_norm(logits[:2], y[:2], w)
    s2, n2 = nnet.loss_sum_and_norm(logits[2:], y[2:], w)
    assert torch.isclose((s1 + s2) / (n1 + n2), manual)


def test_balanced_class_weights_use_training_label_frequencies():
    y = np.array([0] * 6 + [1] * 3 + [2] * 1)
    w = nnet.class_weights(y, "balanced")
    assert torch.allclose(w, torch.tensor([10 / 18, 10 / 9, 10 / 3], dtype=torch.float32))
    assert nnet.class_weights(y, None) is None
    with pytest.raises(ValueError):
        nnet.class_weights(y, "bogus")


def test_label_mapping_is_consistent_everywhere(frames, tmp_path):
    assert nnet.LABELS == ["Decreasing", "Stable", "Increasing"]
    idx = nnet.labels_to_indices(["Increasing", "Decreasing", "Stable"])
    assert idx.tolist() == [2, 0, 1]
    assert nnet.indices_to_labels(idx).tolist() == ["Increasing", "Decreasing", "Stable"]
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    run = nnet.train_run("stats", pre.transform(train), pre.transform(valid), len(pre.vocab), {**FAST, "max_epochs": 3})
    ck = nnet.load_checkpoint(nnet.save_checkpoint(tmp_path / "m.pt", run, pre))
    assert ck.labels == LABELS
    assert set(ck.predict_labels(valid)) <= set(LABELS)


# ---------------------------------------------------------------- vocabulary / scaler: train only


def test_vocabulary_is_built_from_training_text_only():
    vocab = nnet.Vocabulary.fit(["run left run left", "pass right pass right"], min_freq=2)
    assert vocab.itos[:2] == ["<pad>", "<unk>"]
    assert "left" in vocab.stoi and "right" in vocab.stoi
    # a token that only appears in validation never enters the vocabulary and maps to <unk>
    enc = vocab.encode(["secretvalidationword run"], max_len=10)
    assert enc[0, 0] == nnet.UNK_ID and enc[0, 1] == vocab.stoi["run"]
    assert "secretvalidationword" not in vocab.stoi


def test_vocabulary_min_frequency_and_digits():
    assert nnet.tokenize("shotgun pass 12 yards to nyj 25, 2-point") == ["shotgun", "pass", "yards", "to", "nyj", "point"]
    vocab = nnet.Vocabulary.fit(["rare common common"], min_freq=2)
    assert "common" in vocab.stoi and "rare" not in vocab.stoi


def test_preprocessor_vocab_and_scaler_ignore_validation_data(frames):
    train, valid = frames
    pre_a = nnet.Preprocessor.fit(train)
    valid_changed = valid.with_columns(
        (pl.col(FEATURE_COLUMNS[0]) * 1000 + 5).alias(FEATURE_COLUMNS[0]),
        pl.lit("zzzbrandnew zzzbrandnew zzzbrandnew").alias("text"),
    )
    pre_b = nnet.Preprocessor.fit(train)  # fitting never sees validation
    assert pre_a.vocab.itos == pre_b.vocab.itos
    np.testing.assert_array_equal(pre_a.scaler.mean, pre_b.scaler.mean)
    out = pre_a.transform(valid_changed)
    assert "zzzbrandnew" not in pre_a.vocab.stoi
    assert (out.ids[out.ids != nnet.PAD_ID] == nnet.UNK_ID).all()


def test_scaler_is_fit_on_training_rows_and_matches_sklearn(frames):
    train, valid = frames
    Xtr, Xva = nnet.stats_matrix(train), nnet.stats_matrix(valid)
    ours = nnet.StatsScaler().fit(Xtr)
    sk = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]).fit(Xtr)
    np.testing.assert_allclose(ours.transform(Xtr), sk.transform(Xtr), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(ours.transform(Xva), sk.transform(Xva), rtol=1e-5, atol=1e-5)
    filled = np.where(np.isnan(Xtr), np.nanmedian(Xtr, axis=0), Xtr)
    np.testing.assert_allclose(ours.mean, filled.mean(axis=0))
    # validation statistics differ, so the scaler was not fit on them
    assert not np.allclose(ours.mean, np.nanmean(Xva, axis=0))
    assert np.isfinite(ours.transform(Xva)).all()  # NaNs imputed with TRAIN medians


def test_constant_and_all_missing_columns_do_not_break_the_scaler():
    X = np.column_stack([np.ones(10), np.full(10, np.nan), np.arange(10.0)])
    out = nnet.StatsScaler().fit(X).transform(X)
    assert np.isfinite(out).all()


# ---------------------------------------------------------------- leakage / alignment


def test_only_the_eleven_statistical_features_reach_the_model(frames):
    train, _ = frames
    base = nnet.Preprocessor.fit(train).transform(train)
    assert base.stats.shape[1] == len(FEATURE_COLUMNS) == 11
    corrupted = train.with_columns(
        pl.lit("Increasing").alias("role_label"),
        pl.lit("leaked").alias("player_id"),
        (pl.col("next_opportunities") * 0 + 999).alias("next_opportunities"),
    )
    # corrupting ids / future-derived audit columns / labels cannot change the model inputs
    out = nnet.Preprocessor.fit(corrupted).transform(corrupted)
    assert torch.equal(base.stats, out.stats) and torch.equal(base.ids, out.ids)
    for forbidden in ("player_id", "game_id", "role_label", "next_opportunities", "next_game_id"):
        assert forbidden not in FEATURE_COLUMNS


def test_stats_and_text_rows_stay_aligned_with_labels(frames):
    train, _ = frames
    pre = nnet.Preprocessor.fit(train)
    full = pre.transform(train)
    perm = np.random.default_rng(0).permutation(train.height)
    shuf = pre.transform(train[perm.tolist()])
    assert torch.equal(shuf.stats, full.stats[perm]) and torch.equal(shuf.ids, full.ids[perm]) and torch.equal(shuf.y, full.y[perm])
    i = 5  # row i: the text token and the label come from the same row
    assert nnet.LABELS[int(full.y[i])] == train["role_label"][i]
    assert pre.vocab.itos[int(full.ids[i, 0])] == TOKENS[train["role_label"][i]]


def test_misaligned_inputs_are_rejected():
    with pytest.raises(AssertionError):
        nnet.NeuralInputs(torch.zeros(3, 11), torch.zeros(4, 5, dtype=torch.int64), None)


def test_split_guards(tmp_path, frames):
    train, valid = frames
    t = train.with_columns(pl.Series("season", [2022, 2023] * (train.height // 2)))
    v = valid.with_columns(pl.lit(2024).alias("season"))
    assert nexp.check_splits(t, v)["train_validation_key_overlap"] == 0
    with pytest.raises(nexp.ExperimentError):  # a 2025 (test) season in validation
        nexp.check_splits(t, valid.with_columns(pl.lit(2025).alias("season")))
    with pytest.raises(nexp.ExperimentError):  # overlapping rows between splits
        nexp.check_splits(t, t.with_columns(pl.lit(2024).alias("season")))
    with pytest.raises(nexp.ExperimentError, match="--train-baselines"):
        nexp.load_split("train", tmp_path)


def test_load_split_joins_text_by_keys_and_preserves_rows_and_labels(tmp_path, frames):
    train, _ = frames
    base = train.drop("text")
    base.write_parquet(tmp_path / "train.parquet")
    shuffled = train.select(["player_id", "game_id", "text"]).sample(fraction=1.0, shuffle=True, seed=3)
    shuffled.with_columns(pl.lit(1).alias("window_n_plays")).write_parquet(tmp_path / "text_train.parquet")
    out = nexp.load_split("train", tmp_path)
    assert out["game_id"].to_list() == train["game_id"].to_list()  # original row order
    assert out["text"].to_list() == train["text"].to_list()  # text matched on (player_id, game_id)
    assert out["role_label"].to_list() == train["role_label"].to_list()
    shuffled.head(10).write_parquet(tmp_path / "text_train.parquet")  # missing windows must raise, not drop rows
    with pytest.raises(nexp.ExperimentError, match="no text window"):
        nexp.load_split("train", tmp_path)


def test_experiment_code_never_loads_the_test_split():
    src = Path(nexp.__file__).read_text()
    assert 'load_split("test")' not in src and "test.parquet" not in src
    assert 'load_split("validation")' in src and "never loaded" in src


def test_scratch_output_dir_cannot_overwrite_primary_outputs(tmp_path):
    primary = nexp.resolve_output_dirs(None)
    assert primary["primary"] and primary["models"] == nexp.PRIMARY_MODELS_DIR
    scratch = nexp.resolve_output_dirs(tmp_path / "cpu_check")
    assert not scratch["primary"] and tmp_path in scratch["models"].parents
    for bad in (nexp.PROJECT_ROOT, nexp.PRIMARY_RESULTS_DIR, nexp.PRIMARY_MODELS_DIR, nexp.PRIMARY_MODELS_DIR / "x", nexp.GRAPHS_DIR):
        with pytest.raises(nexp.ExperimentError):
            nexp.resolve_output_dirs(bad)


# ---------------------------------------------------------------- empty documents / truncation


def test_empty_documents_are_kept_and_handled(frames):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    empty = valid.head(4).with_columns(pl.lit("").alias("text"))
    inp = pre.transform(empty)
    assert inp.n == 4 and (inp.ids == nnet.PAD_ID).all()
    emb = torch.randn(4, inp.ids.shape[1], 8)
    assert torch.equal(nnet.masked_mean(emb, inp.ids != nnet.PAD_ID), torch.zeros(4, 8))
    for kind in nnet.NN_KINDS:
        model = nnet.build_model(kind, 11, len(pre.vocab), nnet.BASE_CONFIG)
        probs = nnet.predict_proba(model, inp)
        assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1.0, atol=1e-5)
    none_text = valid.head(2).with_columns(pl.lit(None, dtype=pl.Utf8).alias("text"))
    assert (pre.transform(none_text).ids == nnet.PAD_ID).all()


def test_masked_pooling_ignores_padding_positions():
    emb = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [100.0, 100.0]]])
    mask = torch.tensor([[True, True, False]])
    assert torch.equal(nnet.masked_mean(emb, mask), torch.tensor([[2.0, 2.0]]))


def test_truncation_keeps_the_most_recent_tokens():
    vocab = nnet.Vocabulary.fit(["aa bb cc dd ee ff gg hh"] * 3, min_freq=1)
    enc = vocab.encode(["aa bb cc dd ee ff", "bb cc"], max_len=3)
    assert enc.shape == (2, 3)
    assert [vocab.itos[i] for i in enc[0]] == ["dd", "ee", "ff"]  # the newest tokens survive
    assert [vocab.itos[i] for i in enc[1][:2]] == ["bb", "cc"] and enc[1, 2] == nnet.PAD_ID  # right-padded


# ---------------------------------------------------------------- training / smoke / reproducibility


@pytest.mark.parametrize("kind", nnet.NN_KINDS)
def test_tiny_synthetic_training_and_inference_smoke(kind, frames):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    run = nnet.train_run(kind, pre.transform(train), pre.transform(valid), len(pre.vocab), FAST, 42, torch.device("cpu"))
    assert run.device_used == "cpu" and run.fallback_reason is None
    assert run.metrics["macro_f1"] > 0.8, run.metrics  # separable toy task is learned
    assert set(run.valid_pred.tolist()) <= {0, 1, 2}
    assert len(run.history) == run.epochs_run <= FAST["max_epochs"]
    for key in ("epoch", "train_loss", "val_loss", "val_macro_f1", "val_accuracy"):
        assert key in run.history[0]


def test_early_stopping_restores_the_best_validation_loss_weights(frames):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    tr, va = pre.transform(train), pre.transform(valid)
    run = nnet.train_run("combined", tr, va, len(pre.vocab), {**FAST, "lr": 3e-2, "patience": 2, "max_epochs": 30}, 42)
    best = min(run.history, key=lambda h: h["val_loss"])
    assert run.best_epoch == best["epoch"] and run.epochs_run <= 30
    loss, _ = nnet._evaluate(run.model, va, None)
    assert loss == pytest.approx(best["val_loss"], rel=1e-4)  # returned model == best-epoch weights


def test_cpu_training_is_reproducible_for_a_fixed_seed_and_differs_across_seeds(frames):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    tr, va = pre.transform(train), pre.transform(valid)
    cfg = {**FAST, "max_epochs": 6}
    a = nnet.train_run("combined", tr, va, len(pre.vocab), cfg, 7)
    b = nnet.train_run("combined", tr, va, len(pre.vocab), cfg, 7)
    c = nnet.train_run("combined", tr, va, len(pre.vocab), cfg, 8)
    for k, v in a.model.state_dict().items():
        assert torch.equal(v, b.model.state_dict()[k])
    assert a.history == b.history
    assert any(not torch.equal(v, c.model.state_dict()[k]) for k, v in a.model.state_dict().items())


def test_select_device_cpu_and_mps_fallback(monkeypatch):
    assert nnet.select_device("cpu").type == "cpu"
    monkeypatch.setattr(nnet, "mps_available", lambda: False)
    with pytest.warns(UserWarning):
        assert nnet.select_device("mps").type == "cpu"
    assert nnet.select_device("auto").type == "cpu"
    with pytest.raises(ValueError):
        nnet.select_device("cuda")


def test_failed_accelerator_run_restarts_cleanly_on_cpu(frames, monkeypatch):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    tr, va = pre.transform(train), pre.transform(valid)
    real = nnet._train_once
    seen = []

    def flaky(kind, train, valid, vocab_size, config, seed, device):
        seen.append(device.type)
        if device.type == "mps":
            raise RuntimeError("simulated unsupported MPS op")
        return real(kind, train, valid, vocab_size, config, seed, device)

    monkeypatch.setattr(nnet, "_train_once", flaky)
    cfg = {**FAST, "max_epochs": 5}
    with pytest.warns(UserWarning, match="restarting cleanly on CPU"):
        run = nnet.train_run("text", tr, va, len(pre.vocab), cfg, 42, torch.device("mps"))
    assert seen == ["mps", "cpu"]  # one failed attempt, then a complete fresh CPU run (no mid-run device switch)
    assert run.device_used == "cpu" and run.device_requested == "mps" and "simulated" in run.fallback_reason
    monkeypatch.setattr(nnet, "_train_once", real)
    direct = nnet.train_run("text", tr, va, len(pre.vocab), cfg, 42, torch.device("cpu"))
    assert run.history == direct.history and run.metrics == direct.metrics


def test_cpu_failures_are_not_swallowed(frames, monkeypatch):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)

    def boom(*a, **k):
        raise RuntimeError("real bug")

    monkeypatch.setattr(nnet, "_train_once", boom)
    with pytest.raises(RuntimeError, match="real bug"):
        nnet.train_run("stats", pre.transform(train), pre.transform(valid), len(pre.vocab), FAST, 42, torch.device("cpu"))


# ---------------------------------------------------------------- checkpoints


@pytest.mark.parametrize("kind", nnet.NN_KINDS)
def test_checkpoint_roundtrip_gives_identical_predictions_and_matching_metrics(kind, frames, tmp_path):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    run = nnet.train_run(kind, pre.transform(train), pre.transform(valid), len(pre.vocab), {**FAST, "max_epochs": 8}, 42)
    path = nnet.save_checkpoint(tmp_path / f"neural_{kind}.pt", run, pre)
    loaded = nnet.load_checkpoint(path)  # weights_only=True: plain tensors/lists only
    assert loaded.kind == kind
    probs_direct = nnet.predict_proba(run.model, pre.transform(valid))
    np.testing.assert_allclose(loaded.predict_proba(valid), probs_direct, rtol=1e-6, atol=1e-6)
    # stored metrics are the metrics of the exact predictions the checkpoint produces
    again = compute_metrics(valid["role_label"].to_numpy(), loaded.predict_labels(valid))
    assert again == loaded.payload["validation_metrics"] == run.metrics
    # the checkpoint carries its own (training-fit) preprocessing: kind-specific artifacts only
    assert (loaded.vocab is not None) == (kind in ("text", "combined"))
    assert (loaded.scaler is not None) == (kind in ("stats", "combined"))


def test_checkpoint_rejects_wrong_label_order(frames, tmp_path):
    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    run = nnet.train_run("stats", pre.transform(train), pre.transform(valid), len(pre.vocab), {**FAST, "max_epochs": 2}, 42)
    path = nnet.save_checkpoint(tmp_path / "m.pt", run, pre)
    payload = torch.load(path, weights_only=True)
    payload["labels"] = ["Stable", "Decreasing", "Increasing"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="label order"):
        nnet.load_checkpoint(path)


# ---------------------------------------------------------------- selection and clustered bootstrap


def test_select_best_neural_is_deterministic():
    entries = [
        {"lr": 1e-3, "class_weight": "balanced", "macro_f1": 0.40},
        {"lr": 3e-4, "class_weight": None, "macro_f1": 0.41},
        {"lr": 3e-4, "class_weight": "balanced", "macro_f1": 0.41},
        {"lr": 1e-3, "class_weight": None, "macro_f1": 0.41},
    ]
    assert nnet.select_best_neural(entries) == entries[1]  # tie -> lower lr, then no class weights
    assert len(nnet.config_grid()) == 4


def test_clustered_bootstrap_basics_and_wider_intervals_with_clustered_rows():
    rng = np.random.default_rng(0)
    players = 40
    reps = 25
    true, a, b, groups = [], [], [], []
    for p in range(players):
        label = LABELS[rng.integers(0, 3)]
        a_ok, b_ok = rng.random() < 0.7, rng.random() < 0.5
        for _ in range(reps):  # every row of a player behaves identically -> strongly clustered
            true.append(label)
            a.append(label if a_ok else LABELS[(LABELS.index(label) + 1) % 3])
            b.append(label if b_ok else LABELS[(LABELS.index(label) + 2) % 3])
            groups.append(f"p{p}")
    clustered = clustered_bootstrap_difference(true, a, b, groups, n_boot=400, seed=1)
    rowwise = paired_bootstrap_macro_f1(true, a, b, n_boot=400, seed=1)
    m = clustered["metrics"]["macro_f1"]
    assert clustered["clusters"] == players and clustered["rows"] == players * reps
    assert m["point_difference"] == pytest.approx(rowwise["point_difference"])
    assert m["ci95_low"] <= m["point_difference"] <= m["ci95_high"] or m["ci95_high"] - m["ci95_low"] > 0
    assert (m["ci95_high"] - m["ci95_low"]) > (rowwise["ci95_high"] - rowwise["ci95_low"])  # honest, wider CI
    assert {"f1_Decreasing", "f1_Stable", "f1_Increasing"} <= set(clustered["metrics"])
    same = clustered_bootstrap_difference(true, a, a, groups, n_boot=50)
    assert same["metrics"]["macro_f1"]["ci95_low"] == same["metrics"]["macro_f1"]["ci95_high"] == 0.0
    assert clustered_bootstrap_difference(true, a, b, groups, n_boot=100, seed=3) == clustered_bootstrap_difference(
        true, a, b, groups, n_boot=100, seed=3
    )


def test_visualization_functions_write_real_files(frames, tmp_path):
    from src import visualization as viz

    train, valid = frames
    pre = nnet.Preprocessor.fit(train)
    run = nnet.train_run("stats", pre.transform(train), pre.transform(valid), len(pre.vocab), {**FAST, "max_epochs": 4}, 42)
    hist = {"A": run.history, "B": run.history}
    res = {"A": run.metrics, "B": run.metrics}
    paths = [
        viz.plot_neural_loss_curves(hist, tmp_path / "a.png"),
        viz.plot_neural_epoch_histories(hist, tmp_path / "b.png"),
        viz.plot_comparison_bars(res, "macro_f1", "F1", "t", tmp_path / "c.png", errors={"A": 0.01}),
        viz.plot_per_class_f1_comparison(res, tmp_path / "d.png"),
        viz.plot_confusion_matrices(res, tmp_path / "e.png"),
    ]
    assert all(p.exists() and p.stat().st_size > 1000 for p in paths)
    warnings.simplefilter("ignore")
