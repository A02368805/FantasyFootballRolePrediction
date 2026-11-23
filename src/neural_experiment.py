"""Phase 4 experiment: train, select, evaluate and visualize the three neural networks.

Train on 2022-2023, compare a small documented grid and early-stop on 2024 validation.
The 2025 test split is never read. Existing baseline results are only READ for comparison.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl
import sklearn
import torch

from src import neural_network as nnet
from src.evaluation import LABELS, clustered_bootstrap_difference, compute_metrics, format_metrics_table
from src.models import MODEL_NAMES, to_model_frame
from src.preprocessing import PROCESSED_DATA_DIR, TRAIN_SEASONS, VALIDATION_SEASONS
from src.text_features import KEYS
from src.visualization import (
    GRAPHS_DIR,
    plot_comparison_bars,
    plot_confusion_matrices,
    plot_neural_epoch_histories,
    plot_neural_loss_curves,
    plot_per_class_f1_comparison,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRIMARY_RESULTS_DIR = PROJECT_ROOT / "results"
PRIMARY_MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_RESULTS_PATH = PRIMARY_RESULTS_DIR / "baseline_results.json"
BOOTSTRAP_SEED = 42


class ExperimentError(RuntimeError):
    pass


def resolve_output_dirs(output_dir: str | Path | None) -> dict[str, Path]:
    """Primary locations by default; a scratch ``output_dir`` redirects ALL outputs.

    A scratch directory may not be (or contain) the project's primary output folders, so a
    verification run can never overwrite the primary checkpoints, JSON, or graphs.
    """
    if output_dir is None:
        return {
            "models": PRIMARY_MODELS_DIR,
            "results": PRIMARY_RESULTS_DIR,
            "graphs": GRAPHS_DIR,
            "primary": True,
        }
    root = Path(output_dir).expanduser().resolve()
    primary_dirs = [PRIMARY_RESULTS_DIR.resolve(), PRIMARY_MODELS_DIR.resolve()]
    if root == PROJECT_ROOT.resolve() or root in primary_dirs or any(p in root.parents for p in primary_dirs):
        raise ExperimentError(f"--output-dir {root} would overlap the primary outputs; choose a separate scratch directory")
    return {"models": root / "models", "results": root / "results", "graphs": root / "results" / "graphs", "primary": False}


def load_split(name: str, processed: Path = PROCESSED_DATA_DIR) -> pl.DataFrame:
    """A processed split joined to its cleaned text windows (rows, order and labels unchanged)."""
    base, text = processed / f"{name}.parquet", processed / f"text_{name}.parquet"
    missing = [str(p) for p in (base, text) if not p.exists()]
    if missing:
        raise ExperimentError(
            "Processed data/text not found. Run `python main.py --prepare-data` and then "
            "`python main.py --train-baselines` first.\n  Missing: " + ", ".join(missing)
        )
    split_df = pl.read_parquet(base)
    windows = pl.read_parquet(text).select(KEYS + ["text"])
    if windows.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ExperimentError(f"Duplicate (player_id, game_id) keys in {text.name}")
    joined = split_df.join(windows, on=KEYS, how="left", maintain_order="left")
    if joined.height != split_df.height or joined.select(KEYS).rows() != split_df.select(KEYS).rows():
        raise ExperimentError(f"Joining {text.name} changed the rows or their order")
    if joined["text"].null_count():
        raise ExperimentError(f"{joined['text'].null_count()} rows of {name} have no text window (empty text must be '', not missing)")
    if joined["role_label"].to_list() != split_df["role_label"].to_list():
        raise ExperimentError("Joining text changed the labels")
    return joined


def check_splits(train: pl.DataFrame, valid: pl.DataFrame) -> dict:
    """Chronology/alignment guards. Raises if anything looks wrong."""
    if set(train["season"].unique().to_list()) != set(TRAIN_SEASONS):
        raise ExperimentError("Train split seasons differ from the project's training seasons")
    if set(valid["season"].unique().to_list()) != set(VALIDATION_SEASONS):
        raise ExperimentError("Validation split seasons differ from the project's validation seasons")
    if train["role_label"].null_count() or valid["role_label"].null_count():
        raise ExperimentError("Unlabeled rows in a training/validation split")
    overlap = set(train.select(KEYS).rows()) & set(valid.select(KEYS).rows())
    if overlap:
        raise ExperimentError(f"{len(overlap)} (player_id, game_id) keys appear in both train and validation")
    return {
        "train_rows": train.height,
        "validation_rows": valid.height,
        "train_seasons": sorted(TRAIN_SEASONS),
        "validation_seasons": sorted(VALIDATION_SEASONS),
        "train_validation_key_overlap": 0,
    }


def _entry(run: nnet.RunResult) -> dict:
    cfg = run.config
    return {
        "lr": cfg["lr"],
        "class_weight": cfg["class_weight"],
        "batch_size": cfg["batch_size"],
        "seed": run.seed,
        "macro_f1": run.metrics["macro_f1"],
        "accuracy": run.metrics["accuracy"],
        "increasing_f1": run.metrics["per_class"]["Increasing"]["f1"],
        "increasing_recall": run.metrics["per_class"]["Increasing"]["recall"],
        "best_val_loss": run.best_val_loss,
        "best_epoch": run.best_epoch,
        "epochs_run": run.epochs_run,
        "hit_epoch_cap": bool(run.epochs_run >= cfg["max_epochs"]),  # True would mean early stopping never fired
        "device": run.device_used,
        "fallback_reason": run.fallback_reason,
        "seconds": round(run.seconds, 1),
    }


def _std(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def _load_baselines() -> dict:
    if not BASELINE_RESULTS_PATH.exists():
        raise ExperimentError("results/baseline_results.json not found; run `python main.py --train-baselines` first")
    return json.loads(BASELINE_RESULTS_PATH.read_text())


def _baseline_predictions(valid: pl.DataFrame) -> dict[str, np.ndarray]:
    """Predictions of the SAVED baseline pipelines on validation (read-only; nothing is refit)."""
    frame = to_model_frame(valid)
    out = {}
    for kind in ("stats", "text", "combined"):
        path = PRIMARY_MODELS_DIR / f"baseline_{kind}.joblib"
        if path.exists():
            out[kind] = np.asarray(joblib.load(path).predict(frame))
    return out


def _print_per_class(name: str, m: dict) -> None:
    print(f"  {name}")
    print(f"    {'class':<12}{'precision':>10}{'recall':>10}{'F1':>10}{'support':>9}")
    for lab in m["labels"]:
        c = m["per_class"][lab]
        print(f"    {lab:<12}{c['precision']:>10.4f}{c['recall']:>10.4f}{c['f1']:>10.4f}{c['support']:>9,}")
    print("    confusion matrix (rows = true, cols = predicted):")
    print("      " + " " * 12 + "".join(f"{l:>12}" for l in m["labels"]))
    for lab, row in zip(m["labels"], m["confusion_matrix"]):
        print("      " + f"{lab:<12}" + "".join(f"{v:>12,}" for v in row))


def _verdict(stat: dict) -> str:
    lo, hi, d = stat["ci95_low"], stat["ci95_high"], stat["point_difference"]
    if lo > 0:
        return f"better ({d:+.4f}; CI excludes 0)"
    if hi < 0:
        return f"worse ({d:+.4f}; CI excludes 0)"
    return f"no reliable difference ({d:+.4f}; CI includes 0)"


def run_experiment(device_arg: str = "auto", output_dir: str | Path | None = None) -> dict:
    """Run the full Phase 4 experiment and return the results document."""
    t_start = time.time()
    out = resolve_output_dirs(output_dir)
    baseline_doc = _load_baselines()
    train = load_split("train")
    valid = load_split("validation")  # NOTE: the 2025 test split is deliberately never loaded
    split_info = check_splits(train, valid)

    device = nnet.select_device(device_arg)
    print(f"Device: {device.type} (requested: {device_arg}; MPS available: {nnet.mps_available()}); torch {torch.__version__}")
    if not out["primary"]:
        print(f"[scratch run] all outputs go under {out['results'].parent} - primary checkpoints/results/graphs are untouched")

    pre = nnet.Preprocessor.fit(train)  # scaler + vocabulary: TRAINING rows only
    train_in, valid_in = pre.transform(train), pre.transform(valid)
    vocab_size = len(pre.vocab)
    n_unk_valid = float((valid_in.ids == nnet.UNK_ID).sum() / max(1, (valid_in.ids != nnet.PAD_ID).sum()))
    empty_train = int((train_in.ids != nnet.PAD_ID).sum(1).eq(0).sum())
    empty_valid = int((valid_in.ids != nnet.PAD_ID).sum(1).eq(0).sum())
    trunc_train = float(np.mean([len(nnet.tokenize(t)) > nnet.MAX_LEN for t in train["text"].to_list()]))
    print(
        f"Training rows {train.height:,} | validation rows {valid.height:,} | vocabulary {vocab_size:,} tokens "
        f"(fit on training text only, min_freq {nnet.MIN_FREQ}) | validation unknown-token rate {n_unk_valid:.2%} | "
        f"empty docs train/valid {empty_train}/{empty_valid} | train windows truncated at {nnet.MAX_LEN}: {trunc_train:.1%}"
    )

    grids: dict[str, list[dict]] = {}
    selected: dict[str, dict] = {}
    primary: dict[str, nnet.RunResult] = {}
    stability: dict[str, dict] = {}
    all_runs: dict[str, dict] = {}
    for kind in nnet.NN_KINDS:
        name = nnet.NN_NAMES[kind]
        print(f"\n=== {name}: grid on validation (learning rate x class weighting; seed {nnet.RANDOM_SEED}) ===")
        runs: dict[tuple, nnet.RunResult] = {}
        entries = []
        for cfg in nnet.config_grid():
            run = nnet.train_run(kind, train_in, valid_in, vocab_size, cfg, nnet.RANDOM_SEED, device)
            runs[(cfg["lr"], cfg["class_weight"])] = run
            e = _entry(run)
            entries.append(e)
            fb = f" [restarted on CPU: {run.fallback_reason}]" if run.fallback_reason else ""
            fb += " [HIT EPOCH CAP: not early-stopped]" if e["hit_epoch_cap"] else ""
            print(
                f"  lr={cfg['lr']:g} class_weight={cfg['class_weight']}: macro F1 {e['macro_f1']:.4f}, acc {e['accuracy']:.4f}, "
                f"best epoch {e['best_epoch']}/{e['epochs_run']} ({e['device']}, {e['seconds']}s){fb}"
            )
        best = nnet.select_best_neural(entries)
        grids[kind], selected[kind] = entries, best
        primary[kind] = runs[(best["lr"], best["class_weight"])]
        print(f"  -> selected lr={best['lr']:g}, class_weight={best['class_weight']} (validation macro F1 {best['macro_f1']:.4f})")

        seed_runs = {nnet.RANDOM_SEED: primary[kind]}
        for seed in nnet.SEEDS:
            if seed == nnet.RANDOM_SEED:
                continue
            seed_runs[seed] = nnet.train_run(kind, train_in, valid_in, vocab_size, primary[kind].config, seed, device)
        all_runs[kind] = {s: r for s, r in seed_runs.items()}
        per_seed = {str(s): _entry(r) for s, r in seed_runs.items()}
        f1s = [r.metrics["macro_f1"] for r in seed_runs.values()]
        stability[kind] = {
            "seeds": list(nnet.SEEDS),
            "per_seed": per_seed,
            "primary_seed": nnet.RANDOM_SEED,
            "primary_seed_macro_f1": primary[kind].metrics["macro_f1"],
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": _std(f1s),
            "accuracy_mean": float(np.mean([r.metrics["accuracy"] for r in seed_runs.values()])),
            "accuracy_std": _std([r.metrics["accuracy"] for r in seed_runs.values()]),
            "increasing_f1_mean": float(np.mean([r.metrics["per_class"]["Increasing"]["f1"] for r in seed_runs.values()])),
            "increasing_f1_std": _std([r.metrics["per_class"]["Increasing"]["f1"] for r in seed_runs.values()]),
            "increasing_recall_mean": float(np.mean([r.metrics["per_class"]["Increasing"]["recall"] for r in seed_runs.values()])),
            "increasing_recall_std": _std([r.metrics["per_class"]["Increasing"]["recall"] for r in seed_runs.values()]),
            "std_definition": "sample standard deviation (ddof=1) over seeds 42, 43, 44; seeds are NOT used for selection",
        }
        s = stability[kind]
        print(
            f"  seeds {list(nnet.SEEDS)}: macro F1 "
            + ", ".join(f"{sd}={per_seed[str(sd)]['macro_f1']:.4f}" for sd in nnet.SEEDS)
            + f" | mean {s['macro_f1_mean']:.4f} +/- {s['macro_f1_std']:.4f} (seed 42 is the saved model: {s['primary_seed_macro_f1']:.4f})"
        )

    # ---- checkpoints: save, reload, and prove the stored metrics equal the real predictions ----
    out["models"].mkdir(parents=True, exist_ok=True)
    checkpoint_paths, verification = {}, {}
    for kind in nnet.NN_KINDS:
        run = primary[kind]
        extra = {"selected_by": "validation macro F1", "seed_stability": {k: stability[kind][k] for k in ("macro_f1_mean", "macro_f1_std")}}
        path = nnet.save_checkpoint(out["models"] / f"neural_{kind}.pt", run, pre, extra=extra)
        checkpoint_paths[kind] = str(path)
        loaded = nnet.load_checkpoint(path)
        re_pred = loaded.predict_labels(valid)
        re_metrics = compute_metrics(valid["role_label"].to_numpy(), re_pred)
        same_pred = bool(np.array_equal(re_pred, nnet.indices_to_labels(run.valid_pred)))
        same_metrics = re_metrics == loaded.payload["validation_metrics"] == run.metrics
        if not (same_pred and same_metrics):
            raise ExperimentError(f"Checkpoint {path.name}: stored metrics do not match its actual predictions")
        hist_best = next(h for h in run.history if h["epoch"] == run.best_epoch)
        verification[kind] = {
            "reloaded_predictions_identical": same_pred,
            "stored_metrics_equal_recomputed_metrics": bool(same_metrics),
            "macro_f1": re_metrics["macro_f1"],
            "training_device_macro_f1_at_best_epoch": hist_best["val_macro_f1"],
            "note": "stored metrics come from the CPU model restored from the best-validation-loss weights",
        }
        meta = {
            "model": nnet.NN_NAMES[kind], "kind": kind, "checkpoint": path.name, "config": run.config, "seed": run.seed,
            "best_epoch": run.best_epoch, "device_used": run.device_used, "labels": LABELS,
            "validation_metrics": run.metrics, "vocab_size": vocab_size if kind != "stats" else None,
            "feature_columns": nnet.FEATURE_COLUMNS,
        }
        (out["models"] / f"neural_{kind}_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print("\nCheckpoints saved and re-loaded: stored metrics equal the metrics recomputed from the reloaded model's predictions.")

    results = {nnet.NN_NAMES[k]: primary[k].metrics for k in nnet.NN_KINDS}
    baseline_metrics = baseline_doc["validation_metrics"]
    combined_all = {**baseline_metrics, **results}

    # ---- printed comparison -----------------------------------------------------------------
    print("\n=== Validation results (2024): neural networks (seed 42) ===")
    print(format_metrics_table(results))
    print("\n=== Full model comparison on 2024 validation (traditional baselines from saved results) ===")
    hdr = f"{'model':<30}{'macro F1':>9}{'acc':>8}{'macro P':>9}{'macro R':>9}{'Inc P':>8}{'Inc R':>8}{'Inc F1':>8}"
    print(hdr + "\n" + "-" * len(hdr))
    for n, m in combined_all.items():
        inc = m["per_class"]["Increasing"]
        print(f"{n:<30}{m['macro_f1']:>9.4f}{m['accuracy']:>8.4f}{m['macro_precision']:>9.4f}{m['macro_recall']:>9.4f}"
              f"{inc['precision']:>8.4f}{inc['recall']:>8.4f}{inc['f1']:>8.4f}")
    print("\n=== Per-class performance and confusion matrices (neural, validation) ===")
    for n, m in results.items():
        _print_per_class(n, m)
    print("\n=== Seed stability (seeds 42/43/44) ===")
    for kind in nnet.NN_KINDS:
        s = stability[kind]
        print(
            f"  {nnet.NN_NAMES[kind]}: macro F1 {s['macro_f1_mean']:.4f} +/- {s['macro_f1_std']:.4f} | "
            f"accuracy {s['accuracy_mean']:.4f} +/- {s['accuracy_std']:.4f} | "
            f"Increasing F1 {s['increasing_f1_mean']:.4f} +/- {s['increasing_f1_std']:.4f} | "
            f"Increasing recall {s['increasing_recall_mean']:.4f} +/- {s['increasing_recall_std']:.4f}"
        )

    # ---- player-clustered bootstrap comparisons ------------------------------------------------
    base_pred = _baseline_predictions(valid)
    nn_pred = {k: nnet.indices_to_labels(primary[k].valid_pred) for k in nnet.NN_KINDS}
    y_true = valid["role_label"].to_numpy()
    groups = valid["player_id"].to_list()
    pairs = [
        ("Statistics-only MLP - Statistics-only LR", nn_pred["stats"], base_pred.get("stats")),
        ("Text-only NN - Text-only LR (TF-IDF)", nn_pred["text"], base_pred.get("text")),
        ("Combined NN - Combined LR", nn_pred["combined"], base_pred.get("combined")),
        ("Combined NN - Statistics-only MLP", nn_pred["combined"], nn_pred["stats"]),
        ("Combined NN - Text-only NN", nn_pred["combined"], nn_pred["text"]),
        ("Combined LR - Statistics-only LR (reference)", base_pred.get("combined"), base_pred.get("stats")),
    ]
    bootstrap = {}
    print("\n=== Player-clustered paired bootstrap (1,000 resamples of validation players; seed-42 models) ===")
    for label, a, b in pairs:
        if a is None or b is None:
            print(f"  {label}: skipped (saved baseline model not found)")
            continue
        r = clustered_bootstrap_difference(y_true, a, b, groups, n_boot=1000, seed=BOOTSTRAP_SEED)
        bootstrap[label] = r
        mf, inc = r["metrics"]["macro_f1"], r["metrics"]["f1_Increasing"]
        print(
            f"  {label}  [{r['clusters']} players, {r['rows']:,} rows]\n"
            f"      macro F1 {mf['point_difference']:+.4f} CI [{mf['ci95_low']:+.4f}, {mf['ci95_high']:+.4f}] -> {_verdict(mf)}\n"
            f"      Increasing F1 {inc['point_difference']:+.4f} CI [{inc['ci95_low']:+.4f}, {inc['ci95_high']:+.4f}] -> {_verdict(inc)}"
        )

    # ---- Increasing-class analysis -------------------------------------------------------------
    pair_baseline = {"stats": MODEL_NAMES["stats"], "text": MODEL_NAMES["text"], "combined": MODEL_NAMES["combined"]}
    increasing = {}
    print("\n=== Does the neural network improve Increasing-class detection? ===")
    for kind in nnet.NN_KINDS:
        nn_inc = primary[kind].metrics["per_class"]["Increasing"]
        base_inc = baseline_metrics[pair_baseline[kind]]["per_class"]["Increasing"]
        label = [k for k in bootstrap if k.startswith(nnet.NN_NAMES[kind].split(" (")[0]) and "LR" in k]
        ci = bootstrap[label[0]]["metrics"]["f1_Increasing"] if label else None
        s = stability[kind]
        increasing[kind] = {
            "neural": nn_inc, "matching_baseline": base_inc,
            "recall_difference": nn_inc["recall"] - base_inc["recall"],
            "f1_difference": nn_inc["f1"] - base_inc["f1"],
            "f1_difference_clustered_bootstrap": ci,
            "seed_mean_f1": s["increasing_f1_mean"], "seed_std_f1": s["increasing_f1_std"],
            "seed_mean_recall": s["increasing_recall_mean"], "seed_std_recall": s["increasing_recall_std"],
        }
        verdict = _verdict(ci) if ci else "not tested"
        print(
            f"  {nnet.NN_NAMES[kind]} vs {pair_baseline[kind]}: Increasing recall {nn_inc['recall']:.3f} vs {base_inc['recall']:.3f} "
            f"({nn_inc['recall'] - base_inc['recall']:+.3f}); precision {nn_inc['precision']:.3f} vs {base_inc['precision']:.3f}; "
            f"F1 {nn_inc['f1']:.3f} vs {base_inc['f1']:.3f} ({nn_inc['f1'] - base_inc['f1']:+.3f}) -> {verdict}"
        )

    # ---- graphs -----------------------------------------------------------------------------
    g = out["graphs"]
    histories = {nnet.NN_NAMES[k]: primary[k].history for k in nnet.NN_KINDS}
    err = {nnet.NN_NAMES[k]: stability[k]["macro_f1_std"] for k in nnet.NN_KINDS}
    acc_err = {nnet.NN_NAMES[k]: stability[k]["accuracy_std"] for k in nnet.NN_KINDS}
    graphs = [
        plot_neural_loss_curves(histories, g / "neural_loss_curves.png"),
        plot_neural_epoch_histories(histories, g / "neural_epoch_histories.png"),
        plot_comparison_bars(combined_all, "macro_f1", "Validation macro F1",
                             "Validation macro F1: traditional vs neural models (error bars: std over seeds 42-44)",
                             g / "neural_vs_baselines_macro_f1.png", errors=err),
        plot_comparison_bars(combined_all, "accuracy", "Validation accuracy",
                             "Validation accuracy: traditional vs neural models (error bars: std over seeds 42-44)",
                             g / "neural_vs_baselines_accuracy.png", errors=acc_err),
        plot_confusion_matrices(results, g / "neural_confusion_matrices.png"),
        plot_per_class_f1_comparison(combined_all, g / "neural_vs_baselines_per_class_f1.png"),
    ]

    fallbacks = [
        {"model": k, "seed": s, "reason": r.fallback_reason}
        for k, runs in all_runs.items() for s, r in runs.items() if r.fallback_reason
    ]
    doc = {
        "experiment": "Phase 4 neural networks: train 2022-2023, early-stop/select on 2024 validation; 2025 test untouched",
        "primary_run": out["primary"],
        "random_seed": nnet.RANDOM_SEED,
        "seeds": list(nnet.SEEDS),
        "device": {
            "requested": device_arg, "used": device.type, "mps_available": nnet.mps_available(),
            "runs_restarted_on_cpu": fallbacks,
            "determinism_note": (
                "CPU runs are reproducible for a fixed seed. MPS embedding backward has no deterministic kernel, "
                "so MPS runs can differ slightly between executions."
            ),
        },
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "polars": pl.__version__},
        "splits": split_info,
        "preprocessing": {
            "statistical_features": nnet.FEATURE_COLUMNS,
            "imputation_scaling": "median imputation + standardization fit on training rows only",
            "tokenizer": "lowercase alphabetic tokens (same pattern as TF-IDF; digits dropped)",
            "vocabulary_size": vocab_size, "vocabulary_fit_on": "training text only", "min_freq": nnet.MIN_FREQ,
            "max_len": nnet.MAX_LEN, "truncation": "keep the most recent tokens", "padding": "right, masked",
            "validation_unknown_token_rate": n_unk_valid, "empty_documents": {"train": empty_train, "validation": empty_valid},
            "train_windows_truncated_share": trunc_train,
        },
        "base_config": nnet.BASE_CONFIG,
        "tuning_grid": {"lr": nnet.LR_GRID, "class_weight": nnet.CLASS_WEIGHT_GRID, "selection_metric": "validation macro F1",
                        "early_stopping": "validation loss (patience 8, best weights restored)"},
        "grid_results": {nnet.NN_NAMES[k]: v for k, v in grids.items()},
        "selected": {nnet.NN_NAMES[k]: v for k, v in selected.items()},
        "seed_stability": {nnet.NN_NAMES[k]: v for k, v in stability.items()},
        "validation_metrics": results,
        "baseline_validation_metrics": baseline_metrics,
        "histories": histories,
        "clustered_bootstrap": bootstrap,
        "increasing_class_analysis": {nnet.NN_NAMES[k]: v for k, v in increasing.items()},
        "checkpoint_verification": {nnet.NN_NAMES[k]: v for k, v in verification.items()},
        "saved_models": checkpoint_paths,
        "graphs": [str(p) for p in graphs],
        "test_set_used_for_selection_or_scoring": False,
        "total_seconds": round(time.time() - t_start, 1),
    }
    out["results"].mkdir(parents=True, exist_ok=True)
    results_path = out["results"] / "neural_results.json"
    results_path.write_text(json.dumps(doc, indent=2, default=str))
    doc["results_path"] = str(results_path)

    print("\n=== Output files ===")
    for k, p in checkpoint_paths.items():
        print(f"  checkpoint ({k}): {p}")
        print(f"  metadata   ({k}): {Path(p).with_name(f'neural_{k}_meta.json')}")
    print(f"  results: {results_path}")
    for p in graphs:
        print(f"  graph: {p}")
    print(f"\nTotal time {doc['total_seconds']}s. The 2025 test split was not used for model selection or scoring.")
    return doc


def main_neural(device: str = "auto", output_dir: str | None = None) -> int:
    try:
        run_experiment(device, output_dir)
    except ExperimentError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0
