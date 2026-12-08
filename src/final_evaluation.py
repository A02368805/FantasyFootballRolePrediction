"""Phase 5: frozen-experiment manifest and the one-shot 2025 holdout evaluation.

Two stages, deliberately separated:

1. ``freeze_experiment`` - verifies and records (SHA-256) every saved model/preprocessing
   artifact and the selected configurations. It never opens the 2025 test files.
2. ``evaluate_test`` - re-verifies the frozen manifest, then runs ONE inference pass of the
   seven saved models on the 2025 test split and computes metrics, bootstrap comparisons,
   graphs and demo examples. Nothing is fit, tuned, selected or re-trained: sklearn/torch
   training entry points are patched to raise during inference (``no_training_guard``).

The 2025 test split is never used to choose hyperparameters, architectures, seeds,
checkpoints or a "winning" model. Rankings in the outputs are descriptive only.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import inspect
import json
import os
import pickle
import platform
import subprocess
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Sequence

import joblib
import numpy as np
import polars as pl
import torch

from src import neural_network as nnet
from src.evaluation import (
    LABELS,
    clustered_bootstrap_difference,
    clustered_bootstrap_metric_ci,
    compute_metrics,
)
from src.feature_engineering import (
    AUDIT_COLUMNS,
    FEATURE_COLUMNS,
    LABEL_COLUMNS,
    assert_feature_columns_safe,
)
from src.models import MODEL_NAMES, STAT_FEATURES, to_model_frame
from src.preprocessing import (
    PROCESSED_DATA_DIR,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VALIDATION_SEASONS,
)
from src.text_features import KEYS, TEXT_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42
PRIMARY_NEURAL_SEED = 42
REFERENCE_MODEL_KEY = "baseline_combined"  # declared before looking at any test result
EXAMPLE_SEED = 42
EXAMPLES_PER_CELL = 2
EXAMPLE_MIN_AVG3_OPPORTUNITIES = 8.0
EXCERPT_CHARS = 300

REQUIRED_ID_COLUMNS = ["player_id", "game_id", "season", "week", "team"]
# Counting stats the whole feature set is derived from. Rows missing these are invalid.
REQUIRED_FEATURES = ["carries", "targets", "opportunities", "avg3_opportunities", "avg3_carries", "avg3_targets"]
# Optional statistics: may be missing; the frozen (training-fitted) imputers handle them.
OPTIONAL_FEATURES = [c for c in FEATURE_COLUMNS if c not in REQUIRED_FEATURES]
VALID_POSITIONS = {"RB", "WR", "TE"}


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class FinalEvaluationError(RuntimeError):
    """Base class for Phase 5 failures (message is shown to the user as-is)."""


class MissingArtifactsError(FinalEvaluationError):
    """Required processed data / models / results are missing."""


class FrozenArtifactsChanged(FinalEvaluationError):
    """A saved model/results file no longer matches the frozen manifest."""


class FrozenConfigMismatch(FinalEvaluationError):
    """A saved model does not match its recorded selected configuration or stored metrics."""


class TestDataError(FinalEvaluationError):
    """The 2025 test inputs are invalid (not safe to evaluate)."""

    __test__ = False  # not a pytest test class


class ResultsConflict(FinalEvaluationError):
    """A final-results file already exists and the new predictions differ from it."""


# ---------------------------------------------------------------------------
# Paths and model registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FinalPaths:
    """All locations used in Phase 5 (tests point these at temporary directories)."""

    processed: Path = PROCESSED_DATA_DIR
    models: Path = PROJECT_ROOT / "models"
    results: Path = PROJECT_ROOT / "results"
    graphs: Path | None = None

    @property
    def graphs_dir(self) -> Path:
        return self.graphs if self.graphs is not None else self.results / "graphs"

    @property
    def manifest(self) -> Path:
        return self.results / "final_experiment_manifest.json"

    @property
    def final_results(self) -> Path:
        return self.results / "final_test_results.json"

    @property
    def predictions(self) -> Path:
        return self.results / "final_test_predictions.csv"

    @property
    def examples(self) -> Path:
        return self.results / "final_test_examples.json"

    @property
    def baseline_results(self) -> Path:
        return self.results / "baseline_results.json"

    @property
    def neural_results(self) -> Path:
        return self.results / "neural_results.json"

    @property
    def prep_report(self) -> Path:
        return self.processed / "preparation_report.json"

    @property
    def test_stats(self) -> Path:
        return self.processed / "test.parquet"

    @property
    def test_text(self) -> Path:
        return self.processed / "text_test.parquet"

    def split_files(self, name: str) -> list[Path]:
        return [self.processed / f"{name}.parquet", self.processed / f"text_{name}.parquet"]


@dataclass(frozen=True)
class ModelSpec:
    key: str  # e.g. baseline_combined
    name: str  # display name used in all results files
    family: str  # baseline | neural
    kind: str  # dummy | stats | text | combined

    def artifact(self, paths: FinalPaths) -> Path:
        ext = "joblib" if self.family == "baseline" else "pt"
        return paths.models / f"{self.family}_{self.kind}.{ext}"


FROZEN_MODELS: list[ModelSpec] = [
    ModelSpec(f"baseline_{k}", MODEL_NAMES[k], "baseline", k) for k in ("dummy", "stats", "text", "combined")
] + [ModelSpec(f"neural_{k}", nnet.NN_NAMES[k], "neural", k) for k in nnet.NN_KINDS]
SPEC_BY_KEY = {s.key: s for s in FROZEN_MODELS}
NAME_BY_KEY = {s.key: s.name for s in FROZEN_MODELS}

# The six pre-registered paired comparisons: (label, model A, model B); difference is A - B.
COMPARISONS: list[tuple[str, str, str]] = [
    ("Combined LR vs Statistics-only LR", "baseline_combined", "baseline_stats"),
    ("Text-only LR vs Statistics-only LR", "baseline_text", "baseline_stats"),
    ("Statistics-only MLP vs Statistics-only LR", "neural_stats", "baseline_stats"),
    ("Text-only NN vs Text-only LR", "neural_text", "baseline_text"),
    ("Combined NN vs Combined LR", "neural_combined", "baseline_combined"),
    ("Combined NN vs Statistics-only MLP", "neural_combined", "neural_stats"),
]

# Files needed to load the frozen models and run inference WITHOUT retraining, relative to the
# project root. (The key name ``live_demo_artifacts`` is kept because it is already written into
# the frozen manifest/results JSON files; it is simply the "inference-only" file list. There is
# no live demo in this project.)
LIVE_DEMO_ARTIFACTS = {
    "required_models": [
        "models/baseline_dummy.joblib",
        "models/baseline_stats.joblib",
        "models/baseline_text.joblib",
        "models/baseline_combined.joblib",
        "models/neural_stats.pt",
        "models/neural_text.pt",
        "models/neural_combined.pt",
    ],
    "preprocessing_is_inside_the_model_files": (
        "Baselines are sklearn Pipelines that contain the fitted imputer/scaler/TF-IDF (train-only). "
        "Neural checkpoints are self-contained: weights, config, label order, the training-fit "
        "StatsScaler and token Vocabulary; they load with torch.load(weights_only=True). "
        "No separate scaler or vocabulary file is needed."
    ),
    "optional_metadata": [
        "models/neural_stats_meta.json",
        "models/neural_text_meta.json",
        "models/neural_combined_meta.json",
    ],
    "precomputed_demo_data": [
        "results/final_test_predictions.csv",
        "results/final_test_examples.json",
        "results/final_test_results.json",
        "results/final_experiment_manifest.json",
    ],
    "source_modules_for_loading": [
        "src/final_evaluation.py (load_frozen_models / FrozenModel.predict)",
        "src/models.py (to_model_frame)",
        "src/neural_network.py (load_checkpoint, LoadedModel)",
        "src/feature_engineering.py (FEATURE_COLUMNS and feature construction for new games)",
        "src/text_features.py (clean_description / window construction for new games' text)",
    ],
    "required_input_columns": FEATURE_COLUMNS + [TEXT_COLUMN],
    "input_contract": (
        "A Polars DataFrame with the 11 statistical feature columns and a 'text' column holding the "
        "cleaned strict past-3-game play window ('' if empty). Optional statistics may be null "
        "(imputed with the training medians). Identifiers/labels are not model inputs."
    ),
    "regeneration": [
        "python main.py --prepare-data",
        "python main.py --train-baselines",
        "python main.py --train-neural",
        "python main.py --freeze-experiment",
        "python main.py --evaluate-test",
    ],
    "git_ignored_note": (
        "The frozen model files, processed data and raw data cache are committed to the repository "
        "(see README.md). Never regenerate them in the same checkout: compare their SHA-256 values "
        "against results/final_experiment_manifest.json; to train new models, use a separate clone."
    ),
}


# ---------------------------------------------------------------------------
# Hashing / serialization helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dataframe_content_sha256(df: pl.DataFrame) -> str:
    """Hash of the table's values (CSV serialization in row/column order), independent of Parquet bytes."""
    return sha256_text(df.write_csv())


def _state_digest(obj) -> str:
    """In-memory digest of a loaded model's learned parameters."""
    if isinstance(obj, nnet.LoadedModel):
        h = hashlib.sha256()
        for k, v in sorted(obj.model.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()
    return hashlib.sha256(pickle.dumps(obj, protocol=4)).hexdigest()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"Cannot serialize {type(o).__name__}")


def write_json(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")
    return path


def _close(a, b, tol: float = 1e-9) -> bool:
    """Recursive equality with a small numeric tolerance."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) <= tol
    return a == b


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Frozen model loading and inference
# ---------------------------------------------------------------------------


class FrozenModel:
    """A saved model ready for inference only (never fit, never mutated)."""

    def __init__(self, spec: ModelSpec, obj) -> None:
        self.spec = spec
        self.obj = obj

    @property
    def key(self) -> str:
        return self.spec.key

    @property
    def name(self) -> str:
        return self.spec.name

    def predict(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """``(labels, probabilities)``; probability columns follow ``LABELS`` order."""
        if self.spec.family == "baseline":
            frame = to_model_frame(df)
            raw = self.obj.predict_proba(frame)
            classes = list(self.obj.classes_)
            if set(classes) != set(LABELS):
                raise FrozenConfigMismatch(f"{self.name}: unexpected classes {classes}")
            proba = raw[:, [classes.index(lab) for lab in LABELS]]
            labels = np.asarray(self.obj.predict(frame))
        else:
            proba = np.asarray(self.obj.predict_proba(df), dtype=np.float64)
            labels = np.array([self.obj.labels[i] for i in proba.argmax(1)])
        return labels, np.asarray(proba, dtype=np.float64)

    def state_digest(self) -> str:
        return _state_digest(self.obj)


def load_frozen_models(paths: FinalPaths | None = None) -> dict[str, FrozenModel]:
    """Load the seven saved models read-only (inference only; nothing is fitted or modified)."""
    paths = paths or FinalPaths()
    missing = [str(s.artifact(paths)) for s in FROZEN_MODELS if not s.artifact(paths).exists()]
    if missing:
        raise MissingArtifactsError(_missing_message(missing_models=missing))
    out: dict[str, FrozenModel] = {}
    for spec in FROZEN_MODELS:
        path = spec.artifact(paths)
        obj = joblib.load(path) if spec.family == "baseline" else nnet.load_checkpoint(path)
        out[spec.key] = FrozenModel(spec, obj)
    return out


def _missing_message(missing_models=(), missing_data=(), missing_results=()) -> str:
    lines = [
        "Required Phase 1-4 artifacts are missing.",
        "  If you cloned the submission repository, these files are part of it (models/, data/raw/, "
        "data/processed/, results/): make sure the clone is complete (`git status`, `git pull`).",
        "  If you are deliberately rebuilding from scratch (in a separate clone), regenerate them:",
    ]
    if missing_data:
        lines.append("  Processed data: run `python main.py --prepare-data` (stats splits) and "
                     "`python main.py --train-baselines` (text windows).")
        lines += [f"    missing: {p}" for p in missing_data]
    if missing_models:
        lines.append("  Models: run `python main.py --train-baselines` (baseline_*.joblib) and "
                     "`python main.py --train-neural` (neural_*.pt).")
        lines += [f"    missing: {p}" for p in missing_models]
    if missing_results:
        lines.append("  Results: run `python main.py --train-baselines` / `python main.py --train-neural`.")
        lines += [f"    missing: {p}" for p in missing_results]
    return "\n".join(lines)


def check_required_artifacts(paths: FinalPaths, include_test: bool = False) -> None:
    models = [str(s.artifact(paths)) for s in FROZEN_MODELS if not s.artifact(paths).exists()]
    data_files = [p for n in ("train", "validation") for p in paths.split_files(n)] + [paths.prep_report]
    if include_test:
        data_files += [paths.test_stats, paths.test_text]
    data = [str(p) for p in data_files if not p.exists()]
    results = [str(p) for p in (paths.baseline_results, paths.neural_results) if not p.exists()]
    if models or data or results:
        raise MissingArtifactsError(_missing_message(models, data, results))


@contextlib.contextmanager
def no_training_guard() -> Iterator[None]:
    """While active, any fit / fit_transform / optimizer step / ``train_run`` raises.

    Used around every inference pass so the evaluation provably cannot retrain or refit
    preprocessing on test data.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    targets = [
        (Pipeline, "fit"), (Pipeline, "fit_transform"),
        (ColumnTransformer, "fit"), (ColumnTransformer, "fit_transform"),
        (LogisticRegression, "fit"), (DummyClassifier, "fit"),
        (TfidfVectorizer, "fit"), (TfidfVectorizer, "fit_transform"),
        (StandardScaler, "fit"), (SimpleImputer, "fit"),
        (nnet.StatsScaler, "fit"), (nnet.Vocabulary, "fit"),
        (nnet, "train_run"), (torch.optim.Optimizer, "step"),
    ]

    def _raiser(label):
        def _blocked(*_a, **_k):
            raise RuntimeError(f"Training/fitting is forbidden during final evaluation: {label}")
        return _blocked

    saved = []
    try:
        for owner, attr in targets:
            in_dict = attr in getattr(owner, "__dict__", {})
            original = inspect.getattr_static(owner, attr)
            saved.append((owner, attr, original, in_dict))
            setattr(owner, attr, _raiser(f"{getattr(owner, '__name__', owner)}.{attr}"))
        yield
    finally:
        for owner, attr, original, in_dict in reversed(saved):
            if in_dict:
                setattr(owner, attr, original)
            else:
                with contextlib.suppress(AttributeError):
                    delattr(owner, attr)


# ---------------------------------------------------------------------------
# Environment, git, artifact digests
# ---------------------------------------------------------------------------


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_info() -> dict:
    def sysctl(name: str) -> str | None:
        try:
            out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5)
            return out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            return None

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_brand": sysctl("machdep.cpu.brand_string") if sys.platform == "darwin" else None,
        "cpu_count": os.cpu_count(),
        "memory_bytes": int(sysctl("hw.memsize")) if sys.platform == "darwin" and sysctl("hw.memsize") else None,
        "mps_available_to_this_process": nnet.mps_available(),
        "mps_note": "Neural checkpoints were trained on MPS (see each model's device_trained_on). Final "
                    "inference is CPU-only; this flag only says whether this process could see MPS (a "
                    "sandboxed shell may not).",
        "torch_threads": torch.get_num_threads(),
        "libraries": {
            pkg: _version(pkg)
            for pkg in (
                "numpy", "pandas", "polars", "scikit-learn", "torch", "joblib",
                "matplotlib", "seaborn", "nflreadpy", "pytest",
            )
        },
        "final_evaluation_inference_device": "cpu",
    }


def git_info(root: Path = PROJECT_ROOT) -> dict:
    def run(*args: str, strip: bool = True) -> str | None:
        try:
            out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20)
            if out.returncode != 0:
                return None
            return out.stdout.strip() if strip else out.stdout
        except (OSError, subprocess.SubprocessError):
            return None

    status = run("status", "--porcelain", strip=False)  # leading spaces are part of the format
    dirty_files = [ln[3:] for ln in status.splitlines()] if status else []
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(dirty_files) if status is not None else None,
        "dirty_files": dirty_files,
    }


def source_digests(root: Path = PROJECT_ROOT) -> dict[str, str]:
    files = sorted((root / "src").glob("*.py")) + [root / "main.py"]
    return {str(p.relative_to(root)): sha256_file(p) for p in files if p.exists()}


def artifact_digests(paths: FinalPaths) -> dict:
    """SHA-256 of every model artifact and the two stored results files (no test data)."""
    models = {}
    for spec in FROZEN_MODELS:
        p = spec.artifact(paths)
        models[spec.key] = {"path": _rel(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
    results = {}
    for p in (paths.baseline_results, paths.neural_results):
        results[p.name] = {"path": _rel(p), "sha256": sha256_file(p)}
    return {"models": models, "results_files": results}


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------------------
# Freeze: configuration, validation reproduction and train-only preprocessing checks
# ---------------------------------------------------------------------------


def _load_split(paths: FinalPaths, name: str) -> pl.DataFrame:
    from src.neural_experiment import ExperimentError, load_split

    try:
        return load_split(name, paths.processed)
    except ExperimentError as exc:
        raise MissingArtifactsError(str(exc)) from exc


def verify_selected_configs(models: dict[str, FrozenModel], baseline: dict, neural: dict) -> dict:
    """Saved models must carry exactly the configurations the stored results say were selected."""
    problems: list[str] = []
    report: dict[str, dict] = {}
    tfidf_expected = baseline.get("tfidf_params", {})
    for key, fm in models.items():
        spec, entry = fm.spec, {}
        if spec.family == "baseline":
            sel = baseline["selected"][spec.name]
            clf = fm.obj.named_steps["clf"]
            if spec.kind == "dummy":
                entry = {"strategy": clf.strategy}
                if clf.strategy != "most_frequent":
                    problems.append(f"{spec.name}: strategy {clf.strategy!r} != 'most_frequent'")
            else:
                entry = {"C": clf.C, "class_weight": clf.class_weight, "max_iter": clf.max_iter,
                         "random_state": clf.random_state}
                if not _close(float(clf.C), float(sel["C"])) or clf.class_weight != sel["class_weight"]:
                    problems.append(f"{spec.name}: saved C/class_weight {clf.C}/{clf.class_weight} != "
                                    f"selected {sel['C']}/{sel['class_weight']}")
                if spec.kind in ("text", "combined"):
                    vec = fm.obj.named_steps["prep"].named_transformers_["tfidf"]
                    got = vec.get_params()
                    for p in ("ngram_range", "min_df", "max_features", "sublinear_tf", "token_pattern", "lowercase"):
                        want = tfidf_expected.get(p)
                        if want is not None and _norm(got[p]) != _norm(want):
                            problems.append(f"{spec.name}: TF-IDF {p} {got[p]!r} != {want!r}")
                    entry["tfidf"] = {p: _norm(got[p]) for p in ("ngram_range", "min_df", "max_features", "sublinear_tf")}
        else:
            sel = neural["selected"][spec.name]
            pay = fm.obj.payload
            cfg = pay["config"]
            entry = {k: cfg.get(k) for k in ("lr", "class_weight", "batch_size")}
            entry.update({"seed": pay["seed"], "best_epoch": pay["best_epoch"], "device_trained_on": pay["device_used"]})
            if pay["kind"] != spec.kind:
                problems.append(f"{spec.name}: checkpoint kind {pay['kind']!r}")
            if pay["seed"] != PRIMARY_NEURAL_SEED or sel["seed"] != PRIMARY_NEURAL_SEED:
                problems.append(f"{spec.name}: seed {pay['seed']} / selected seed {sel['seed']} != {PRIMARY_NEURAL_SEED}")
            for k in ("lr", "class_weight", "batch_size"):
                if not _close(cfg.get(k), sel[k]):
                    problems.append(f"{spec.name}: checkpoint {k}={cfg.get(k)!r} != selected {sel[k]!r}")
            if pay["best_epoch"] != sel["best_epoch"]:
                problems.append(f"{spec.name}: best_epoch {pay['best_epoch']} != {sel['best_epoch']}")
            for k, want in neural["base_config"].items():
                if k in cfg and _norm(cfg[k]) != _norm(want):
                    problems.append(f"{spec.name}: config {k}={cfg[k]!r} != base_config {want!r}")
            if list(pay["feature_columns"]) != FEATURE_COLUMNS:
                problems.append(f"{spec.name}: feature columns differ from FEATURE_COLUMNS")
            if list(pay["labels"]) != LABELS:
                problems.append(f"{spec.name}: label order differs from LABELS")
        report[key] = {"name": spec.name, "selected": entry, "ok": not any(p.startswith(spec.name) for p in problems)}
    if problems:
        raise FrozenConfigMismatch("Saved models do not match their selected configurations:\n  - " + "\n  - ".join(problems))
    return report


def _arrays_close(a, b) -> bool:
    """np.allclose that treats a shape mismatch as 'not equal' (and NaN == NaN)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, equal_nan=True))


def _norm(v):
    return list(v) if isinstance(v, (tuple, list)) else v


def validation_predictions(models: dict[str, FrozenModel], valid: pl.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with no_training_guard():
        return {key: fm.predict(valid) for key, fm in models.items()}


def verify_validation_reproduces(
    models: dict[str, FrozenModel], valid: pl.DataFrame, baseline: dict, neural: dict
) -> tuple[dict, dict]:
    """Saved models must regenerate the stored validation metrics exactly."""
    preds = validation_predictions(models, valid)
    y = valid["role_label"].to_list()
    report, problems = {}, []
    for key, (labels, _p) in preds.items():
        spec = SPEC_BY_KEY[key]
        got = compute_metrics(y, labels)
        stored = (baseline if spec.family == "baseline" else neural)["validation_metrics"][spec.name]
        ok = _close(got, stored)
        if spec.family == "neural":
            ok = ok and _close(got, models[key].obj.payload["validation_metrics"])
        report[key] = {"name": spec.name, "macro_f1": got["macro_f1"], "stored_macro_f1": stored["macro_f1"], "identical": ok}
        if not ok:
            problems.append(f"{spec.name}: validation macro F1 {got['macro_f1']:.6f} vs stored {stored['macro_f1']:.6f}")
    if problems:
        raise FrozenConfigMismatch("Saved models do not reproduce stored validation metrics:\n  - " + "\n  - ".join(problems))
    return report, preds


def verify_train_only_preprocessing(models: dict[str, FrozenModel], train: pl.DataFrame) -> dict:
    """Refit each preprocessing step on TRAIN ONLY and require it to equal the saved artifact."""
    from src.models import _stats_block
    from src.text_features import build_tfidf_vectorizer

    frame = to_model_frame(train)
    out: dict[str, dict] = {}
    for key, fm in models.items():
        spec = fm.spec
        if spec.kind == "dummy":
            continue
        checks: dict[str, bool] = {}
        if spec.family == "baseline":
            prep = fm.obj.named_steps["prep"]
            if spec.kind in ("stats", "combined"):
                saved = prep.named_transformers_["stats"]
                fresh = _stats_block().fit(frame[STAT_FEATURES])
                checks["imputer_medians"] = _arrays_close(
                    saved.named_steps["impute"].statistics_, fresh.named_steps["impute"].statistics_)
                checks["scaler_mean"] = _arrays_close(saved.named_steps["scale"].mean_, fresh.named_steps["scale"].mean_)
                checks["scaler_scale"] = _arrays_close(saved.named_steps["scale"].scale_, fresh.named_steps["scale"].scale_)
            if spec.kind in ("text", "combined"):
                saved = prep.named_transformers_["tfidf"]
                fresh = build_tfidf_vectorizer().fit(frame[TEXT_COLUMN].tolist())
                checks["tfidf_vocabulary"] = saved.vocabulary_ == fresh.vocabulary_
                checks["tfidf_idf"] = _arrays_close(saved.idf_, fresh.idf_)
        else:
            pay = fm.obj.payload
            if spec.kind in ("stats", "combined"):
                fresh = nnet.StatsScaler().fit(nnet.stats_matrix(train)).to_dict()
                checks["scaler"] = all(_arrays_close(pay["scaler"][k], fresh[k]) for k in fresh)
            if spec.kind in ("text", "combined"):
                fresh_vocab = nnet.Vocabulary.fit(train[TEXT_COLUMN].to_list(), min_freq=pay["config"]["min_freq"])
                checks["vocabulary"] = list(pay["vocab"]) == fresh_vocab.itos
        out[key] = {"name": spec.name, **checks, "all_match_train_only_fit": all(checks.values())}
    bad = [v["name"] for v in out.values() if not v["all_match_train_only_fit"]]
    if bad:
        raise FrozenConfigMismatch(f"Saved preprocessing differs from a train-only refit for: {bad}")
    return out


def _split_info(paths: FinalPaths, train: pl.DataFrame, valid: pl.DataFrame) -> dict:
    prep = json.loads(paths.prep_report.read_text())
    labeled = prep["counts"]["labeled_rows"]
    expected_test = labeled - train.height - valid.height
    return {
        "train": {"seasons": list(TRAIN_SEASONS), "rows": train.height},
        "validation": {"seasons": list(VALIDATION_SEASONS), "rows": valid.height},
        "test": {
            "seasons": list(TEST_SEASONS),
            "expected_rows": expected_test,
            "expected_rows_derivation": "preparation_report labeled_rows - train rows - validation rows "
                                        "(derived without opening the test files)",
        },
        "labeled_rows_total": labeled,
        "chronology": "train < validation < test by season; labels never cross a season boundary",
    }


def build_manifest(paths: FinalPaths) -> dict:
    """Verify everything that can be verified WITHOUT the test files, and describe the experiment."""
    check_required_artifacts(paths, include_test=False)
    baseline = json.loads(paths.baseline_results.read_text())
    neural = json.loads(paths.neural_results.read_text())
    models = load_frozen_models(paths)
    train, valid = _load_split(paths, "train"), _load_split(paths, "validation")

    config_report = verify_selected_configs(models, baseline, neural)
    val_report, _ = verify_validation_reproduces(models, valid, baseline, neural)
    pre_report = verify_train_only_preprocessing(models, train)
    digests = artifact_digests(paths)

    model_entries = []
    for spec in FROZEN_MODELS:
        stored = (baseline if spec.family == "baseline" else neural)["validation_metrics"][spec.name]
        model_entries.append({
            "key": spec.key,
            "name": spec.name,
            "family": spec.family,
            "kind": spec.kind,
            "artifact": digests["models"][spec.key],
            "selected_configuration": config_report[spec.key]["selected"],
            "stored_validation_macro_f1": stored["macro_f1"],
            "stored_validation_accuracy": stored["accuracy"],
        })

    return {
        "experiment": "Phase 5 frozen experiment: seven saved models evaluated once on the 2025 holdout",
        "frozen_at": _now(),
        "test_data_opened_during_freeze": False,
        "models": model_entries,
        "artifacts": digests,
        "label_mapping": {
            "labels": LABELS,
            "label_to_id": {lab: i for i, lab in enumerate(LABELS)},
            "baseline_classes_order": "sklearn classes_ (alphabetical); probabilities remapped by name to LABELS",
        },
        "features": {
            "feature_columns": FEATURE_COLUMNS,
            "required_features": REQUIRED_FEATURES,
            "optional_features": OPTIONAL_FEATURES,
            "text_column": TEXT_COLUMN,
            "optional_feature_policy": "missing optional statistics are allowed and imputed by the frozen "
                                       "training-fitted imputers; missing identifiers/labels/required counts are rejected",
        },
        "splits": _split_info(paths, train, valid),
        "seeds": {
            "neural_primary_checkpoint_seed": PRIMARY_NEURAL_SEED,
            "baseline_logistic_regression_seed": 42,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "example_selection_seed": EXAMPLE_SEED,
        },
        "bootstrap": {
            "type": "player-clustered paired percentile bootstrap",
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "comparisons": [{"label": l, "model_a": a, "model_b": b} for l, a, b in COMPARISONS],
        },
        "reference_model": {
            "key": REFERENCE_MODEL_KEY,
            "name": NAME_BY_KEY[REFERENCE_MODEL_KEY],
            "reason": "highest validation macro F1 (declared before the test set was opened); used only to "
                      "label examples as correct/incorrect",
        },
        "example_selection": {
            "seed": EXAMPLE_SEED,
            "per_cell": EXAMPLES_PER_CELL,
            "cells": "actual label (3) x reference model correct/incorrect (2)",
            "pool": f"test rows with a non-empty text window and avg3_opportunities >= {EXAMPLE_MIN_AVG3_OPPORTUNITIES}",
            "ranking": "sha256(f'{seed}|{player_id}|{game_id}') ascending; distinct players; shortfalls reported",
        },
        "checks": {
            "selected_configurations_match_saved_models": True,
            "saved_models_reproduce_stored_validation_metrics": val_report,
            "preprocessing_equals_train_only_refit": pre_report,
        },
        "environment": environment_info(),
        "git": git_info(),
        "source_sha256": source_digests(),
        "inference_policy": {
            "device": "cpu",
            "note": "Neural checkpoints were trained on MPS (non-deterministic embedding backward). Final "
                    "evaluation loads the saved weights unchanged and runs CPU inference, as in Phase 4's "
                    "stored metrics. No retraining; no device chosen based on test performance.",
        },
        "live_demo_artifacts": LIVE_DEMO_ARTIFACTS,
    }


def _stable_artifact_view(manifest: dict) -> dict:
    return {
        "models": {k: v["sha256"] for k, v in manifest["artifacts"]["models"].items()},
        "results": {k: v["sha256"] for k, v in manifest["artifacts"]["results_files"].items()},
    }


def freeze_experiment(paths: FinalPaths | None = None, log: Callable[[str], None] = print) -> dict:
    """Write the manifest (once) or verify the existing one. Never opens the test files."""
    paths = paths or FinalPaths()
    if paths.manifest.exists():
        existing = json.loads(paths.manifest.read_text())
        check_required_artifacts(paths, include_test=False)
        current = _stable_artifact_view({"artifacts": artifact_digests(paths)})
        if current != _stable_artifact_view(existing):
            changed = [k for k in current["models"] if current["models"][k] != existing["artifacts"]["models"].get(k, {}).get("sha256")]
            changed += [k for k in current["results"] if current["results"][k] != existing["artifacts"]["results_files"].get(k, {}).get("sha256")]
            raise FrozenArtifactsChanged(
                "Saved artifacts no longer match results/final_experiment_manifest.json (changed: "
                f"{changed}). The experiment is frozen; if this change is a deliberate, documented "
                "re-run of an earlier phase, delete the manifest and final-test outputs consciously "
                "and re-freeze."
            )
        log(f"Frozen manifest verified: {_rel(paths.manifest)} (frozen {existing['frozen_at']}); all artifact hashes match.")
        return existing
    manifest = build_manifest(paths)
    write_json(manifest, paths.manifest)
    log(f"Frozen manifest written: {_rel(paths.manifest)}")
    return manifest


# ---------------------------------------------------------------------------
# Test data
# ---------------------------------------------------------------------------


def _missing_count(series: pl.Series) -> int:
    """Null values plus NaN values (NaN only exists for float columns)."""
    n = series.null_count()
    if series.dtype.is_float():
        n += int(series.is_nan().sum())
    return int(n)


def _fail(problems: list[str]) -> None:
    if problems:
        raise TestDataError("Invalid 2025 test inputs:\n  - " + "\n  - ".join(problems))


def validate_test_inputs(df: pl.DataFrame, expected_rows: int | None, seasons: Sequence[int] = TEST_SEASONS) -> dict:
    """Structural/integrity checks of the joined test frame (stats + text). Raises ``TestDataError``."""
    assert_feature_columns_safe()
    problems: list[str] = []
    needed = REQUIRED_ID_COLUMNS + LABEL_COLUMNS + FEATURE_COLUMNS + [TEXT_COLUMN]
    absent = [c for c in needed if c not in df.columns]
    if absent:
        _fail([f"missing required columns: {absent}"])

    if expected_rows is not None and df.height != expected_rows:
        problems.append(f"expected {expected_rows} rows, found {df.height}")
    got_seasons = sorted(df["season"].drop_nulls().unique().to_list())
    if got_seasons != sorted(seasons):
        problems.append(f"seasons {got_seasons} != expected {sorted(seasons)}")

    for c in REQUIRED_ID_COLUMNS + LABEL_COLUMNS:
        n = df[c].null_count()
        if n:
            problems.append(f"{n} missing values in required column '{c}'")
    if df[TEXT_COLUMN].null_count():
        problems.append("missing text windows (empty text must be '', not null)")

    for c in FEATURE_COLUMNS:
        if not df.schema[c].is_numeric():
            problems.append(f"feature '{c}' is not numeric ({df.schema[c]})")
    if problems:
        _fail(problems)

    for c in REQUIRED_FEATURES:
        n = _missing_count(df[c])
        if n:
            problems.append(f"{n} missing values in required feature '{c}'")
    for c in FEATURE_COLUMNS:
        if int(df[c].cast(pl.Float64).is_infinite().sum()):
            problems.append(f"infinite values in feature '{c}'")
    if not problems:
        neg = [c for c in ("carries", "targets", "opportunities") if int((df[c] < 0).sum())]
        if neg:
            problems.append(f"negative counts in {neg}")
        mismatch = int((df["opportunities"] != df["carries"] + df["targets"]).sum())
        if mismatch:
            problems.append(f"{mismatch} rows where opportunities != carries + targets")

    if df.select(pl.struct(KEYS).is_duplicated().any()).item():
        problems.append("duplicate (player_id, game_id) keys")
    bad_labels = sorted(set(df["role_label"].drop_nulls().to_list()) - set(LABELS))
    if bad_labels:
        problems.append(f"unknown role_label values: {bad_labels}")
    else:
        mapping = {lab: i for i, lab in enumerate(LABELS)}
        inconsistent = sum(
            1 for lab, i in zip(df["role_label"].to_list(), df["role_label_id"].to_list()) if mapping.get(lab) != i
        )
        if inconsistent:
            problems.append(f"{inconsistent} rows where role_label_id disagrees with role_label")
    if "position" in df.columns:
        bad_pos = sorted(set(df["position"].drop_nulls().to_list()) - VALID_POSITIONS)
        if bad_pos:
            problems.append(f"unexpected positions: {bad_pos}")
    if "text_empty" in df.columns:
        wrong = int(((df[TEXT_COLUMN].str.strip_chars() == "") != df["text_empty"]).sum())
        if wrong:
            problems.append(f"{wrong} rows where text_empty disagrees with the text")

    # No-future structure: audit columns are never inputs; the next game is strictly later.
    if set(FEATURE_COLUMNS) & (set(AUDIT_COLUMNS) | set(LABEL_COLUMNS)):
        problems.append("feature columns overlap audit/label columns")
    if {"next_game_week", "week", "next_game_id", "game_id"} <= set(df.columns):
        with_next = df.filter(pl.col("next_game_id").is_not_null())
        if int((with_next["next_game_week"] <= with_next["week"]).sum()):
            problems.append("rows whose next game is not later than the current game")
        if int((with_next["next_game_id"] == with_next["game_id"]).sum()):
            problems.append("rows whose next_game_id equals the current game_id")
    _fail(problems)

    optional_missing = {c: _missing_count(df[c]) for c in OPTIONAL_FEATURES}
    return {
        "rows": df.height,
        "seasons": got_seasons,
        "unique_keys": df.height,
        "label_counts": {lab: int((df["role_label"] == lab).sum()) for lab in LABELS},
        "required_columns_present": True,
        "required_values_complete": True,
        "optional_feature_missing_counts": optional_missing,
        "optional_missing_policy": "allowed; imputed by the frozen training-fitted imputers",
        "empty_text_rows": int((df[TEXT_COLUMN].str.strip_chars() == "").sum()),
        "checks_passed": [
            "row count", "season", "required identifiers/labels", "required numeric features",
            "no infinite values", "unique keys", "label/label_id consistency", "text_empty consistency",
            "audit columns are not inputs", "next game strictly later",
        ],
    }


def check_text_alignment(stats: pl.DataFrame, text: pl.DataFrame) -> None:
    """The text file must have the same keys, in the same order, and no duplicates."""
    problems = []
    absent = [c for c in KEYS + [TEXT_COLUMN] if c not in text.columns]
    if absent:
        _fail([f"text file missing columns: {absent}"])
    if text.select(pl.struct(KEYS).is_duplicated().any()).item():
        problems.append("duplicate keys in the text file")
    if text.height != stats.height:
        problems.append(f"text rows {text.height} != statistics rows {stats.height}")
    elif text.select(KEYS).rows() != stats.select(KEYS).rows():
        problems.append("text keys are not aligned (same keys, same order) with the statistics file")
    for c in ("season", "week"):
        if c in text.columns and c in stats.columns and text.height == stats.height and text[c].to_list() != stats[c].to_list():
            problems.append(f"'{c}' differs between the statistics and text files")
    _fail(problems)


def load_test_data(paths: FinalPaths, expected_rows: int | None) -> tuple[pl.DataFrame, dict]:
    """Open the 2025 files (first time in the evaluation), hash and validate them."""
    missing = [str(p) for p in (paths.test_stats, paths.test_text) if not p.exists()]
    if missing:
        raise MissingArtifactsError(_missing_message(missing_data=missing))
    stats = pl.read_parquet(paths.test_stats)
    text = pl.read_parquet(paths.test_text)
    hashes = {
        "test_statistics": {
            "path": _rel(paths.test_stats), "file_sha256": sha256_file(paths.test_stats),
            "content_sha256": dataframe_content_sha256(stats), "rows": stats.height, "columns": stats.columns,
        },
        "test_text": {
            "path": _rel(paths.test_text), "file_sha256": sha256_file(paths.test_text),
            "content_sha256": dataframe_content_sha256(text), "rows": text.height, "columns": text.columns,
        },
    }
    check_text_alignment(stats, text)
    extra = [c for c in ("text_empty", "window_n_plays", "window_games_with_text") if c in text.columns]
    joined = stats.join(text.select(KEYS + [TEXT_COLUMN] + extra), on=KEYS, how="left", maintain_order="left")
    info = validate_test_inputs(joined, expected_rows)
    info["input_hashes"] = hashes
    return joined, info


def deep_verify_against_raw(paths: FinalPaths, test: pl.DataFrame, log: Callable[[str], None] = print) -> dict:
    """Independent leakage/reproducibility audit from the cached raw nflverse data.

    Rebuilds features, labels and the 3-game text windows from raw data (re-running the
    truncation leakage tests, which include the 2025 season) and requires the saved test
    files to equal the rebuild. Read-only: nothing here feeds a model.
    """
    from src.data_loader import load_historical_player_stats, load_pbp_text_cached, load_schedules_cached
    from src.preprocessing import OUTPUT_COLUMNS, chronological_split, prepare_dataset
    from src.text_features import (
        add_window_documents, attach_text, build_player_game_documents, build_player_plays,
        verify_no_future_text,
    )

    log("  Deep audit: rebuilding 2025 features/labels/text windows from cached raw data...")
    stats = load_historical_player_stats()
    schedules = load_schedules_cached()
    full, _report, leakage = prepare_dataset(stats, schedules)
    rebuilt = chronological_split(full)["test"].select(OUTPUT_COLUMNS)
    saved = test.select(OUTPUT_COLUMNS)
    features_equal = rebuilt.equals(saved)

    pbp = load_pbp_text_cached()
    plays = build_player_plays(pbp)
    docs, _info = build_player_game_documents(plays, valid_keys=full.select(KEYS))
    windows = add_window_documents(full, docs)
    text_leak = verify_no_future_text(full, docs)
    rebuilt_text = attach_text(chronological_split(full)["test"], windows).select(KEYS + [TEXT_COLUMN])
    text_equal = rebuilt_text.equals(test.select(KEYS + [TEXT_COLUMN]))

    result = {
        "features_and_labels_identical_to_rebuild_from_raw": bool(features_equal),
        "text_windows_identical_to_rebuild_from_raw": bool(text_equal),
        "feature_truncation_leakage_check": leakage,
        "text_truncation_leakage_check": text_leak,
    }
    if not (features_equal and text_equal):
        raise TestDataError(f"Saved test files differ from a rebuild from raw data: {result}")
    return result


# ---------------------------------------------------------------------------
# Distribution diagnostics, examples
# ---------------------------------------------------------------------------


def distribution_shift(train: pl.DataFrame, valid: pl.DataFrame, test: pl.DataFrame) -> dict:
    """Descriptive train/validation/test differences (no model involved)."""
    frames = {"train": train, "validation": valid, "test": test}
    out: dict = {"label_shares": {}, "empty_text_share": {}, "median_window_tokens": {}, "position_shares": {}}
    for name, df in frames.items():
        n = df.height
        out["label_shares"][name] = {lab: float((df["role_label"] == lab).sum() / n) for lab in LABELS}
        out["empty_text_share"][name] = float((df[TEXT_COLUMN].str.strip_chars() == "").sum() / n)
        out["median_window_tokens"][name] = float(np.median([len(nnet.tokenize(t)) for t in df[TEXT_COLUMN].to_list()]))
        if "position" in df.columns:
            out["position_shares"][name] = {
                p: float((df["position"] == p).sum() / n) for p in sorted(VALID_POSITIONS)
            }
    def col_means(df: pl.DataFrame) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an all-missing optional column
            return np.nanmean(nnet.stats_matrix(df), axis=0)

    def finite(x: float):
        return float(x) if np.isfinite(x) else None

    base = nnet.stats_matrix(train)
    mean = col_means(train)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        std = np.nanstd(base, axis=0)
    std = np.where(~np.isfinite(std) | (std < 1e-12), 1.0, std)
    shifts = {}
    for name in ("validation", "test"):
        m = col_means(frames[name])
        shifts[name] = {c: finite((m[i] - mean[i]) / std[i]) for i, c in enumerate(FEATURE_COLUMNS)}
    out["feature_mean_shift_in_train_std_units"] = shifts
    out["feature_means"] = {
        name: {c: finite(v) for c, v in zip(FEATURE_COLUMNS, col_means(df))} for name, df in frames.items()
    }
    out["note"] = "Descriptive only; computed from features and labels, never used to alter any model."
    return out


def _example_rank(seed: int, player_id: str, game_id: str) -> str:
    return sha256_text(f"{seed}|{player_id}|{game_id}")


def select_examples(
    test: pl.DataFrame,
    preds: dict[str, tuple[np.ndarray, np.ndarray]],
    reference_key: str = REFERENCE_MODEL_KEY,
    history: pl.DataFrame | None = None,
    seed: int = EXAMPLE_SEED,
    per_cell: int = EXAMPLES_PER_CELL,
    min_avg3: float = EXAMPLE_MIN_AVG3_OPPORTUNITIES,
) -> dict:
    """Deterministic, non-cherry-picked examples: actual label x reference correct/incorrect.

    Rows are ranked by a seeded SHA-256 of their keys (independent of any model output
    beyond the correct/incorrect split). If a cell lacks enough qualifying rows, whatever
    exists is taken and the shortfall is reported.
    """
    ref_labels = np.asarray(preds[reference_key][0])
    actual = test["role_label"].to_numpy()
    non_empty = (test[TEXT_COLUMN].str.strip_chars() != "").to_numpy()
    enough = (test["avg3_opportunities"].fill_null(0.0) >= min_avg3).to_numpy()
    pool = non_empty & enough
    pids, gids = test["player_id"].to_list(), test["game_id"].to_list()

    cells, chosen, used_players = [], [], set()
    for label in LABELS:
        for outcome in ("correct", "incorrect"):
            want_correct = outcome == "correct"
            idx = [int(i) for i in np.flatnonzero(pool) if (ref_labels[i] == actual[i]) == want_correct and actual[i] == label]
            idx.sort(key=lambda i: _example_rank(seed, pids[i], gids[i]))
            picked = []
            for i in idx:
                if pids[i] in used_players:
                    continue
                picked.append(i)
                used_players.add(pids[i])
                if len(picked) == per_cell:
                    break
            cells.append({
                "actual_label": label, "reference_model_prediction": outcome,
                "qualifying_rows": len(idx), "requested": per_cell, "selected": len(picked),
                "shortfall": per_cell - len(picked),
            })
            chosen += [(label, outcome, i) for i in picked]

    examples = [_build_example(test, preds, i, label, outcome, history, seed) for label, outcome, i in chosen]
    return {
        "reference_model": NAME_BY_KEY[reference_key],
        "pool_size": int(pool.sum()),
        "pool_rule": f"non-empty text window and avg3_opportunities >= {min_avg3}",
        "seed": seed,
        "ranking": "sha256(f'{seed}|{player_id}|{game_id}') ascending within each cell; distinct players",
        "cells": cells,
        "shortfalls": [c for c in cells if c["shortfall"] > 0],
        "examples": examples,
    }


def _build_example(test, preds, i, label, outcome, history, seed) -> dict:
    row = test.row(i, named=True)
    recent = None
    if history is not None:
        h = (
            history.filter((pl.col("player_id") == row["player_id"]) & (pl.col("season") == row["season"])
                           & (pl.col("team_game_number") <= row["team_game_number"]))
            .sort("team_game_number", descending=True).head(3).sort("team_game_number")
        )
        recent = [
            {"week": r["week"], "game_id": r["game_id"], "carries": r["carries"], "targets": r["targets"],
             "opportunities": r["opportunities"]}
            for r in h.iter_rows(named=True)
        ]
    text = row[TEXT_COLUMN]
    excerpt = text if len(text) <= EXCERPT_CHARS else "..." + text[-EXCERPT_CHARS:]
    actual = row["role_label"]
    return {
        "selection_cell": {"actual_label": label, "reference_model_prediction": outcome},
        "selection_rank": _example_rank(seed, row["player_id"], row["game_id"]),
        "player_id": row["player_id"],
        "player_name": row.get("player_display_name"),
        "position": row.get("position"),
        "team": row["team"],
        "season": row["season"],
        "week": row["week"],
        "game_id": row["game_id"],
        "recent_games_oldest_to_current": recent,
        "avg3_opportunities": row["avg3_opportunities"],
        "role_threshold": row.get("role_threshold"),
        "next_game_id": row.get("next_game_id"),
        "next_game_week": row.get("next_game_week"),
        "actual_next_game_opportunities": row.get("next_game_opportunities"),
        "actual_label": actual,
        "predictions": {
            NAME_BY_KEY[k]: {
                "label": str(p[0][i]),
                "correct": bool(p[0][i] == actual),
                "probabilities": {lab: float(p[1][i, j]) for j, lab in enumerate(LABELS)},
            }
            for k, p in preds.items()
        },
        "text_excerpt": excerpt,
    }


# ---------------------------------------------------------------------------
# Predictions table, metrics, bootstraps
# ---------------------------------------------------------------------------

PREDICTION_META_COLUMNS = [
    "player_id", "player_display_name", "position", "team", "season", "week", "game_id",
    "opportunities", "avg3_opportunities", "role_threshold", "next_game_id", "next_game_week",
    "next_game_opportunities", "role_label",
]


def predictions_frame(test: pl.DataFrame, preds: dict[str, tuple[np.ndarray, np.ndarray]]) -> pl.DataFrame:
    cols = [c for c in PREDICTION_META_COLUMNS if c in test.columns]
    out = test.select(cols)
    extra = {}
    for key, (labels, proba) in preds.items():
        extra[f"pred_{key}"] = [str(x) for x in labels]
        for j, lab in enumerate(LABELS):
            extra[f"p_{key}_{lab}"] = proba[:, j].tolist()
    return out.with_columns([pl.Series(k, v) for k, v in extra.items()])


def prediction_digest(test: pl.DataFrame, preds: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    keys = "\n".join(f"{p}|{g}" for p, g in zip(test["player_id"].to_list(), test["game_id"].to_list()))
    per_model = {k: sha256_text("\n".join(map(str, lab))) for k, (lab, _p) in preds.items()}
    prob = {
        k: sha256_text(",".join(f"{v:.6f}" for v in np.asarray(p).ravel()))
        for k, (_l, p) in preds.items()
    }
    return {"keys_sha256": sha256_text(keys), "labels_sha256": per_model, "probabilities_rounded_1e-6_sha256": prob}


def interpret_interval(low: float, high: float) -> str:
    if low > 0:
        return "95% interval excludes 0 (first model higher in this sample)"
    if high < 0:
        return "95% interval excludes 0 (second model higher in this sample)"
    return "95% interval includes 0 (no clear difference detected)"


def run_bootstraps(
    y_true: list[str], groups: list[str], preds: dict[str, tuple[np.ndarray, np.ndarray]],
    n_boot: int, seed: int,
) -> list[dict]:
    out = []
    for label, a, b in COMPARISONS:
        res = clustered_bootstrap_difference(y_true, preds[a][0], preds[b][0], groups, LABELS, n_boot, seed)
        m = res["metrics"]["macro_f1"]
        out.append({
            "comparison": label,
            "model_a": NAME_BY_KEY[a], "model_b": NAME_BY_KEY[b],
            "difference_definition": "macro F1 of model A minus model B",
            **res,
            "interpretation": interpret_interval(m["ci95_low"], m["ci95_high"]),
        })
    return out


def per_model_cis(y_true, groups, preds, n_boot, seed) -> dict:
    return {
        NAME_BY_KEY[k]: clustered_bootstrap_metric_ci(y_true, p[0], groups, LABELS, n_boot, seed)
        for k, p in preds.items()
    }


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------


def make_graphs(doc: dict, graphs_dir: Path) -> list[Path]:
    """Draw the seven final_test_* graphs from a final-results document (saved predictions only)."""
    from src import visualization as viz

    graphs_dir.mkdir(parents=True, exist_ok=True)
    test = doc["test_metrics"]
    val = doc["validation_metrics"]
    test_ci = {n: (v["metrics"]["macro_f1"]["ci95_low"], v["metrics"]["macro_f1"]["ci95_high"])
               for n, v in doc["macro_f1_bootstrap_ci"]["test"].items()}
    val_ci = {n: (v["metrics"]["macro_f1"]["ci95_low"], v["metrics"]["macro_f1"]["ci95_high"])
              for n, v in doc["macro_f1_bootstrap_ci"]["validation"].items()}
    d = graphs_dir
    return [
        viz.plot_final_metric_bars(test, "macro_f1", "Macro F1", "Final 2025 test macro F1 (bars: player-clustered 95% bootstrap interval)",
                                   d / "final_test_macro_f1.png", ci=test_ci),
        viz.plot_final_metric_bars(test, "accuracy", "Accuracy", "Final 2025 test accuracy",
                                   d / "final_test_accuracy.png"),
        viz.plot_final_validation_vs_test(
            {n: m["macro_f1"] for n, m in val.items()}, {n: m["macro_f1"] for n, m in test.items()},
            val_ci, test_ci, d / "final_test_validation_vs_test_macro_f1.png"),
        viz.plot_confusion_matrices(test, d / "final_test_confusion_matrices.png", "Test (2025)", cols=4),
        viz.plot_per_class_f1_comparison(test, d / "final_test_per_class_f1.png",
                                         title="Per-class F1 on the 2025 test set"),
        viz.plot_increasing_precision_recall(test, d / "final_test_increasing_precision_recall.png"),
        viz.plot_predicted_label_distribution(test, d / "final_test_prediction_distribution.png",
                                              "Test (2025)", viz.FINAL_COLORS),
    ]


# ---------------------------------------------------------------------------
# The evaluation
# ---------------------------------------------------------------------------


def _history_frame(paths: FinalPaths) -> pl.DataFrame | None:
    p = paths.processed / "player_weeks_features.parquet"
    if not p.exists():
        return None
    cols = ["player_id", "season", "week", "game_id", "team_game_number", "carries", "targets", "opportunities"]
    return pl.read_parquet(p).select(cols)


def evaluate_test(
    paths: FinalPaths | None = None,
    deep_checks: bool = True,
    n_boot: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    log: Callable[[str], None] = print,
    make_plots: bool = True,
) -> dict:
    paths = paths or FinalPaths()
    check_required_artifacts(paths, include_test=True)

    # 1. Freeze / verify the manifest BEFORE the test files are opened.
    log("Step 1/6  Verifying the frozen experiment manifest (test files not opened yet)...")
    manifest = freeze_experiment(paths, log=lambda m: log("  " + m))
    baseline = json.loads(paths.baseline_results.read_text())
    neural = json.loads(paths.neural_results.read_text())
    models = load_frozen_models(paths)
    for key, fm in models.items():
        want = manifest["artifacts"]["models"][key]["sha256"]
        if sha256_file(fm.spec.artifact(paths)) != want:
            raise FrozenArtifactsChanged(f"{fm.name}: artifact hash differs from the manifest")
    train, valid = _load_split(paths, "train"), _load_split(paths, "validation")
    _val_report, val_preds = verify_validation_reproduces(models, valid, baseline, neural)
    log("  Seven saved models reproduce their stored validation metrics exactly.")

    # 2. Open the test files.
    log("Step 2/6  Loading and validating the 2025 test data...")
    expected = manifest["splits"]["test"]["expected_rows"]
    test, info = load_test_data(paths, expected)
    log(f"  {info['rows']:,} rows, season(s) {info['seasons']}, unique keys, labels consistent; "
        f"{sum(info['optional_feature_missing_counts'].values())} optional-feature values missing (imputed by frozen imputers).")
    deep = None
    if deep_checks:
        deep = deep_verify_against_raw(paths, test, log=log)
        log("  Deep audit passed: test features/labels/text identical to a rebuild from raw data; no future leakage.")

    # 3. One inference pass (CPU), weights verified unchanged.
    log("Step 3/6  Running inference with the seven frozen models (CPU, no training allowed)...")
    before = {k: fm.state_digest() for k, fm in models.items()}
    files_before = {k: sha256_file(fm.spec.artifact(paths)) for k, fm in models.items()}
    with no_training_guard(), torch.no_grad():
        preds = {key: fm.predict(test) for key, fm in models.items()}
    after = {k: fm.state_digest() for k, fm in models.items()}
    files_after = {k: sha256_file(fm.spec.artifact(paths)) for k, fm in models.items()}
    if before != after or files_before != files_after:
        raise FrozenArtifactsChanged("Model weights/files changed during evaluation")
    digest = prediction_digest(test, preds)

    # 4. Metrics, validation vs test, bootstraps.
    log("Step 4/6  Computing metrics and player-clustered bootstrap comparisons...")
    y_test = test["role_label"].to_list()
    y_val = valid["role_label"].to_list()
    test_metrics = {NAME_BY_KEY[k]: compute_metrics(y_test, p[0]) for k, p in preds.items()}
    val_metrics = {NAME_BY_KEY[k]: compute_metrics(y_val, p[0]) for k, p in val_preds.items()}
    groups_t, groups_v = test["player_id"].to_list(), valid["player_id"].to_list()
    cis = {"test": per_model_cis(y_test, groups_t, preds, n_boot, seed),
           "validation": per_model_cis(y_val, groups_v, val_preds, n_boot, seed)}
    comparisons = run_bootstraps(y_test, groups_t, preds, n_boot, seed)
    val_vs_test = []
    for k in preds:
        n = NAME_BY_KEY[k]
        v, t = val_metrics[n], test_metrics[n]
        val_vs_test.append({
            "model": n,
            "validation_macro_f1": v["macro_f1"], "test_macro_f1": t["macro_f1"],
            "macro_f1_change": t["macro_f1"] - v["macro_f1"],
            "validation_accuracy": v["accuracy"], "test_accuracy": t["accuracy"],
            "accuracy_change": t["accuracy"] - v["accuracy"],
            "validation_increasing_f1": v["per_class"]["Increasing"]["f1"],
            "test_increasing_f1": t["per_class"]["Increasing"]["f1"],
            "increasing_f1_change": t["per_class"]["Increasing"]["f1"] - v["per_class"]["Increasing"]["f1"],
        })
    shift = distribution_shift(train, valid, test)

    # 5. Examples.
    log("Step 5/6  Selecting real-player examples (deterministic procedure)...")
    examples = select_examples(test, preds, history=_history_frame(paths))

    # 6. Outputs.
    log("Step 6/6  Writing results, predictions, examples and graphs...")
    prior = json.loads(paths.final_results.read_text()) if paths.final_results.exists() else None
    history = []
    outcome = "first_evaluation"
    if prior is not None:
        same_inputs = prior["test_inputs"] == info["input_hashes"]
        same_preds = prior["prediction_digest"]["labels_sha256"] == digest["labels_sha256"] and \
            prior["prediction_digest"]["keys_sha256"] == digest["keys_sha256"]
        if not (same_inputs and same_preds):
            raise ResultsConflict(
                "results/final_test_results.json already exists and the new predictions or test-file hashes "
                "differ from it. The final evaluation is write-once: it will not overwrite earlier results. "
                "If an implementation error was found and fixed, document it in the README, then delete the "
                "old final_test_* outputs deliberately and re-run."
            )
        outcome = "reproduced_identical_predictions"
        history = prior.get("evaluation_history", [])
    history = history + [{"evaluated_at": _now(), "outcome": outcome,
                          "labels_sha256_all_models": sha256_text(json.dumps(digest["labels_sha256"], sort_keys=True))}]

    doc = {
        "experiment": "Phase 5 final holdout evaluation: seven frozen models, 2025 test set, single inference pass",
        "test_set_used_for_selection_or_tuning": False,
        "evaluated_at": _now(),
        "evaluation_history": history,
        "manifest": {
            "path": _rel(paths.manifest), "sha256": sha256_file(paths.manifest),
            "frozen_at": manifest["frozen_at"], "git": manifest["git"],
        },
        "test_inputs": info["input_hashes"],
        "test_data_checks": {k: v for k, v in info.items() if k != "input_hashes"},
        "deep_audit": deep,
        "environment": environment_info(),
        "weights_unchanged_during_evaluation": True,
        "training_forbidden_during_inference": True,
        "inference_device": "cpu",
        "models": {
            NAME_BY_KEY[e["key"]]: {k: e[k] for k in ("key", "family", "kind", "artifact", "selected_configuration")}
            for e in manifest["models"]
        },
        "prediction_digest": digest,
        "test_metrics": test_metrics,
        "validation_metrics": val_metrics,
        "validation_vs_test": val_vs_test,
        "macro_f1_bootstrap_ci": cis,
        "bootstrap_comparisons": comparisons,
        "bootstrap_settings": {"resamples": n_boot, "seed": seed, "cluster": "player_id",
                               "clusters_test": comparisons[0]["clusters"], "paired": True},
        "distribution_shift": shift,
        "descriptive_ranking_by_test_macro_f1": [
            n for n, _ in sorted(test_metrics.items(), key=lambda kv: -kv[1]["macro_f1"])
        ],
        "ranking_note": "Descriptive only. No model, hyperparameter, seed or checkpoint was chosen from test results.",
        "examples_summary": {"path": _rel(paths.examples), "count": len(examples["examples"]),
                             "shortfalls": examples["shortfalls"]},
        "live_demo_artifacts": LIVE_DEMO_ARTIFACTS,
        "outputs": {
            "results": _rel(paths.final_results), "predictions": _rel(paths.predictions),
            "examples": _rel(paths.examples), "graphs": [],
        },
    }
    pred_table = predictions_frame(test, preds)
    paths.predictions.parent.mkdir(parents=True, exist_ok=True)
    pred_table.write_csv(paths.predictions)
    doc["outputs"]["predictions_sha256"] = sha256_file(paths.predictions)
    write_json(examples, paths.examples)
    if make_plots:
        doc["outputs"]["graphs"] = [_rel(p) for p in make_graphs(doc, paths.graphs_dir)]
    write_json(doc, paths.final_results)
    return doc


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------


def format_final_report(doc: dict) -> str:
    L: list[str] = []
    t = doc["test_metrics"]
    L.append("=== Final 2025 holdout results (frozen models, single evaluation) ===")
    L.append(f"Test rows: {doc['test_data_checks']['rows']:,}  seasons: {doc['test_data_checks']['seasons']}  "
             f"evaluation: {doc['evaluation_history'][-1]['outcome']}")
    L.append(f"{'model':<30}{'macro F1':>10}{'95% CI':>18}{'accuracy':>10}{'macro P':>9}{'macro R':>9}")
    for name, m in t.items():
        ci = doc["macro_f1_bootstrap_ci"]["test"][name]["metrics"]["macro_f1"]
        ci_text = "[%.3f, %.3f]" % (ci["ci95_low"], ci["ci95_high"])
        L.append(f"{name:<30}{m['macro_f1']:>10.4f}{ci_text:>18}"
                 f"{m['accuracy']:>10.4f}{m['macro_precision']:>9.4f}{m['macro_recall']:>9.4f}")
    L.append("\nPer-class F1 (precision / recall / F1)")
    L.append(f"{'model':<30}" + "".join(f"{lab:>22}" for lab in LABELS))
    for name, m in t.items():
        L.append(f"{name:<30}" + "".join(
            f"{m['per_class'][lab]['precision']:>9.3f}/{m['per_class'][lab]['recall']:.3f}/{m['per_class'][lab]['f1']:.3f}  "
            for lab in LABELS))
    L.append("\nValidation (2024) vs test (2025)")
    L.append(f"{'model':<30}{'val F1':>9}{'test F1':>9}{'change':>9}{'val acc':>9}{'test acc':>9}{'Incr F1 chg':>13}")
    for r in doc["validation_vs_test"]:
        L.append(f"{r['model']:<30}{r['validation_macro_f1']:>9.4f}{r['test_macro_f1']:>9.4f}{r['macro_f1_change']:>+9.4f}"
                 f"{r['validation_accuracy']:>9.4f}{r['test_accuracy']:>9.4f}{r['increasing_f1_change']:>+13.4f}")
    L.append("\nConfusion matrices (rows true, columns predicted: " + ", ".join(LABELS) + ")")
    for name, m in t.items():
        L.append(f"  {name}")
        for lab, row in zip(m["labels"], m["confusion_matrix"]):
            L.append(f"    {lab:<12}" + "".join(f"{v:>8,}" for v in row))
    L.append("\nActual vs predicted distribution")
    first = next(iter(t.values()))
    L.append(f"  {'Actual':<30}" + "".join(f"{first['true_counts'][lab]:>8,}" for lab in LABELS))
    for name, m in t.items():
        L.append(f"  {name:<30}" + "".join(f"{m['predicted_counts'][lab]:>8,}" for lab in LABELS))
    L.append("\nPaired player-clustered bootstrap (macro F1 difference A - B; "
             f"{doc['bootstrap_settings']['resamples']} resamples, seed {doc['bootstrap_settings']['seed']}, "
             f"{doc['bootstrap_settings']['clusters_test']} players)")
    for c in doc["bootstrap_comparisons"]:
        m = c["metrics"]["macro_f1"]
        L.append(f"  {c['comparison']:<44} diff {m['point_difference']:+.4f}  95% CI [{m['ci95_low']:+.4f}, {m['ci95_high']:+.4f}]  "
                 f"- {c['interpretation']}")
    s = doc["examples_summary"]
    L.append(f"\nReal-player examples: {s['count']} written to {s['path']}"
             + (f"; shortfalls: {s['shortfalls']}" if s["shortfalls"] else "; no shortfalls"))
    L.append("\nOutput files")
    for k in ("results", "predictions", "examples"):
        L.append(f"  {doc['outputs'][k]}")
    L.extend(f"  {g}" for g in doc["outputs"]["graphs"])
    L.append(f"  {doc['manifest']['path']}")
    return "\n".join(L)
