"""PyTorch neural networks: statistics MLP, text embedding classifier, two-branch combined network.

Everything learned from data is fit on the TRAINING split only:
  * ``StatsScaler``   - median imputation + standardization of the 11 statistical features,
  * ``Vocabulary``    - token ids for the cleaned play-by-play windows.
Validation/test rows are only transformed. The test split is not an input to anything here.

Inputs reuse the existing project data: the 11 ``FEATURE_COLUMNS`` and the cleaned,
strictly past-only 3-game text window (``text``) produced by ``src/text_features.py``.
Labels are mapped with the project-wide ``LABELS = [Decreasing, Stable, Increasing]``.
"""

from __future__ import annotations

import copy
import random
import re
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from src.evaluation import LABELS, compute_metrics
from src.feature_engineering import FEATURE_COLUMNS, assert_feature_columns_safe
from src.text_features import TEXT_COLUMN, TFIDF_PARAMS

RANDOM_SEED = 42
SEEDS = (42, 43, 44)  # seed 42 is the primary run; 43/44 only measure stability

NN_KINDS = ["stats", "text", "combined"]
NN_NAMES = {
    "stats": "Statistics-only MLP",
    "text": "Text-only NN (embeddings)",
    "combined": "Combined NN (stats+text)",
}

PAD_ID, UNK_ID = 0, 1
MAX_LEN = 512  # keep the most recent 512 tokens (window text is oldest game first)
MIN_FREQ = 2
EMBED_DIM = 128
N_CLASSES = len(LABELS)
LABEL_TO_INDEX = {lab: i for i, lab in enumerate(LABELS)}
# Same alphabetic token definition as the TF-IDF baselines, so digits (yardage) are dropped.
TOKEN_PATTERN = re.compile(TFIDF_PARAMS["token_pattern"])

# Fixed architecture/training settings; only learning rate and class weighting are searched.
BASE_CONFIG = {
    "emb_dim": EMBED_DIM,
    "dropout": 0.2,
    "stats_hidden": [64, 32],
    "text_hidden": 64,
    "head_hidden": 32,
    "batch_size": 64,
    "weight_decay": 1e-4,
    "max_epochs": 150,  # a safety cap; early stopping (patience 8) ends every run well before it
    "patience": 8,
    "min_delta": 1e-5,
    "max_len": MAX_LEN,
    "min_freq": MIN_FREQ,
}
LR_GRID = [1e-3, 3e-4]
CLASS_WEIGHT_GRID = [None, "balanced"]


# ---------------------------------------------------------------------------
# Device and reproducibility
# ---------------------------------------------------------------------------


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def select_device(requested: str = "auto") -> torch.device:
    """``cpu`` | ``mps`` | ``auto``. Falls back to CPU if MPS is unavailable or fails a smoke test."""
    requested = (requested or "auto").lower()
    if requested not in {"auto", "cpu", "mps"}:
        raise ValueError(f"device must be one of auto/cpu/mps, got {requested!r}")
    if requested == "cpu":
        return torch.device("cpu")
    if mps_available():
        try:
            a = torch.ones(4, 4, device="mps")
            _ = (a @ a).sum().item()
            return torch.device("mps")
        except Exception as exc:  # pragma: no cover - hardware dependent
            warnings.warn(f"MPS smoke test failed ({exc!r}); using CPU.")
    elif requested == "mps":
        warnings.warn("MPS was requested but is not available; using CPU.")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch. CPU runs are reproducible; MPS may not be bit-for-bit."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    # On MPS, embedding backward has no deterministic kernel; torch warns on every step. The
    # limitation is documented in the README and recorded in the results JSON instead.
    warnings.filterwarnings("ignore", message=".*does not have a deterministic implementation.*")


# ---------------------------------------------------------------------------
# Preprocessing: scaler, vocabulary, input tensors (all fit on TRAIN only)
# ---------------------------------------------------------------------------


def stats_matrix(df: pl.DataFrame) -> np.ndarray:
    """The 11 statistical features as float64 (NaN where missing). No ids, labels or audit columns."""
    assert_feature_columns_safe()
    return np.column_stack([df[c].cast(pl.Float64).to_numpy() for c in FEATURE_COLUMNS])


class StatsScaler:
    """Median imputation followed by standardization (population std, like scikit-learn)."""

    def __init__(self) -> None:
        self.median: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StatsScaler":
        X = np.asarray(X, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-missing column
            med = np.nanmedian(X, axis=0)
        self.median = np.where(np.isnan(med), 0.0, med)
        filled = np.where(np.isnan(X), self.median, X)
        self.mean = filled.mean(axis=0)
        std = filled.std(axis=0)
        self.scale = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.median is None:
            raise RuntimeError("StatsScaler must be fit before transform")
        X = np.asarray(X, dtype=np.float64)
        filled = np.where(np.isnan(X), self.median, X)
        return ((filled - self.mean) / self.scale).astype(np.float32)

    def to_dict(self) -> dict:
        return {"median": self.median.tolist(), "mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "StatsScaler":
        s = cls()
        s.median, s.mean, s.scale = (np.asarray(d[k], dtype=np.float64) for k in ("median", "mean", "scale"))
        return s


def tokenize(text: str | None) -> list[str]:
    """Alphabetic lowercase tokens of an already-cleaned description window (digits dropped)."""
    return TOKEN_PATTERN.findall((text or "").lower())


class Vocabulary:
    """Token -> id map. Id 0 is padding, id 1 is the unknown-token representation."""

    def __init__(self, itos: Sequence[str]) -> None:
        self.itos = list(itos)
        if self.itos[:2] != ["<pad>", "<unk>"]:
            raise ValueError("vocabulary must start with <pad>, <unk>")
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def fit(cls, texts: Sequence[str], min_freq: int = MIN_FREQ) -> "Vocabulary":
        """Build from the given (TRAINING) documents only; deterministic order."""
        counts: Counter = Counter()
        for t in texts:
            counts.update(tokenize(t))
        kept = sorted((w for w, c in counts.items() if c >= min_freq), key=lambda w: (-counts[w], w))
        return cls(["<pad>", "<unk>"] + kept)

    def encode(self, texts: Sequence[str], max_len: int = MAX_LEN) -> np.ndarray:
        """Right-padded int64 ids (N, L). Keeps the most recent ``max_len`` tokens.

        Empty documents become all-padding rows (kept, never dropped).
        """
        rows = [[self.stoi.get(w, UNK_ID) for w in tokenize(t)][-max_len:] for t in texts]
        width = max(1, max((len(r) for r in rows), default=1))
        out = np.full((len(rows), width), PAD_ID, dtype=np.int64)
        for i, r in enumerate(rows):
            if r:
                out[i, : len(r)] = r
        return out


@dataclass
class NeuralInputs:
    stats: torch.Tensor  # (N, 11) float32, standardized
    ids: torch.Tensor  # (N, L) int64
    y: torch.Tensor | None  # (N,) int64 class indices, or None
    n: int = field(init=False)

    def __post_init__(self) -> None:
        self.n = int(self.stats.shape[0])
        assert self.ids.shape[0] == self.n and (self.y is None or self.y.shape[0] == self.n), "misaligned inputs"

    def to(self, device: torch.device) -> "NeuralInputs":
        return NeuralInputs(self.stats.to(device), self.ids.to(device), None if self.y is None else self.y.to(device))


def labels_to_indices(labels: Sequence[str]) -> np.ndarray:
    return np.array([LABEL_TO_INDEX[v] for v in labels], dtype=np.int64)


def indices_to_labels(idx: Sequence[int]) -> np.ndarray:
    return np.array([LABELS[int(i)] for i in idx])


class Preprocessor:
    """Training-fit scaler + vocabulary; ``transform`` aligns stats, text and labels row by row."""

    def __init__(self, scaler: StatsScaler, vocab: Vocabulary, max_len: int = MAX_LEN) -> None:
        self.scaler, self.vocab, self.max_len = scaler, vocab, max_len

    @classmethod
    def fit(cls, train: pl.DataFrame, max_len: int = MAX_LEN, min_freq: int = MIN_FREQ) -> "Preprocessor":
        return cls(
            StatsScaler().fit(stats_matrix(train)),
            Vocabulary.fit(train[TEXT_COLUMN].to_list(), min_freq=min_freq),
            max_len,
        )

    def transform(self, df: pl.DataFrame, label_col: str | None = "role_label") -> NeuralInputs:
        stats = torch.from_numpy(self.scaler.transform(stats_matrix(df)))
        ids = torch.from_numpy(self.vocab.encode(df[TEXT_COLUMN].to_list(), self.max_len))
        y = None
        if label_col and label_col in df.columns:
            y = torch.from_numpy(labels_to_indices(df[label_col].to_list()))
        return NeuralInputs(stats, ids, y)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def masked_mean(emb: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average of token embeddings over real (non-pad) positions. All-pad rows give zeros."""
    m = mask.unsqueeze(-1).to(emb.dtype)
    return (emb * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


class StatsMLP(nn.Module):
    """11 -> 64 (ReLU, dropout) -> 32 (ReLU) -> 3. Text input is ignored."""

    def __init__(self, n_stats: int, config: dict) -> None:
        super().__init__()
        h1, h2 = config["stats_hidden"]
        self.net = nn.Sequential(
            nn.Linear(n_stats, h1), nn.ReLU(), nn.Dropout(config["dropout"]),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, N_CLASSES),
        )

    def forward(self, stats: torch.Tensor, ids: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(stats)


class _TextEncoder(nn.Module):
    """Embedding -> dropout -> masked mean pooling -> Linear + ReLU + dropout."""

    def __init__(self, vocab_size: int, config: dict) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, config["emb_dim"], padding_idx=PAD_ID)
        self.emb_dropout = nn.Dropout(config["dropout"])
        self.dense = nn.Sequential(nn.Linear(config["emb_dim"], config["text_hidden"]), nn.ReLU(), nn.Dropout(config["dropout"]))
        self.out_dim = config["text_hidden"]

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.emb_dropout(self.embedding(ids))
        return self.dense(masked_mean(emb, ids != PAD_ID))


class TextNet(nn.Module):
    """Embedding -> masked mean pooling -> dense(64) -> 3. Statistical input is ignored."""

    def __init__(self, vocab_size: int, config: dict) -> None:
        super().__init__()
        self.encoder = _TextEncoder(vocab_size, config)
        self.classifier = nn.Linear(self.encoder.out_dim, N_CLASSES)

    def forward(self, stats: torch.Tensor | None, ids: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(ids))


class CombinedNet(nn.Module):
    """Two learned branches trained jointly end to end, concatenated, then a small head.

    Statistical branch: 11 -> 64 -> 32. Text branch: embedding -> masked mean -> 64.
    Head: concat(32 + 64) -> 32 (ReLU, dropout) -> 3. A single loss updates both branches,
    so this is a genuine joint network, not an average of two models' predictions.
    """

    def __init__(self, n_stats: int, vocab_size: int, config: dict) -> None:
        super().__init__()
        h1, h2 = config["stats_hidden"]
        self.stats_branch = nn.Sequential(
            nn.Linear(n_stats, h1), nn.ReLU(), nn.Dropout(config["dropout"]), nn.Linear(h1, h2), nn.ReLU()
        )
        self.text_branch = _TextEncoder(vocab_size, config)
        self.head = nn.Sequential(
            nn.Linear(h2 + self.text_branch.out_dim, config["head_hidden"]), nn.ReLU(), nn.Dropout(config["dropout"]),
            nn.Linear(config["head_hidden"], N_CLASSES),
        )

    def forward(self, stats: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.stats_branch(stats), self.text_branch(ids)], dim=1))


def build_model(kind: str, n_stats: int, vocab_size: int, config: dict) -> nn.Module:
    if kind == "stats":
        return StatsMLP(n_stats, config)
    if kind == "text":
        return TextNet(vocab_size, config)
    if kind == "combined":
        return CombinedNet(n_stats, vocab_size, config)
    raise ValueError(f"Unknown neural model kind {kind!r}; expected one of {NN_KINDS}")


# ---------------------------------------------------------------------------
# Loss, class weights
# ---------------------------------------------------------------------------


def class_weights(y: np.ndarray, mode: str | None, n_classes: int = N_CLASSES) -> torch.Tensor | None:
    """``None`` -> no weighting; ``"balanced"`` -> n / (k * count_c) from TRAINING labels."""
    if mode is None:
        return None
    if mode != "balanced":
        raise ValueError(f"class_weight must be None or 'balanced', got {mode!r}")
    counts = np.bincount(np.asarray(y), minlength=n_classes).astype(np.float64)
    w = len(y) / (n_classes * np.maximum(counts, 1.0))
    return torch.tensor(w, dtype=torch.float32)


def loss_sum_and_norm(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None):
    """(sum of weighted losses, normalizer); ``sum / norm`` equals ``F.cross_entropy(weight=...)``."""
    total = F.cross_entropy(logits, y, weight=weight, reduction="sum")
    norm = weight[y].sum() if weight is not None else torch.tensor(float(len(y)), device=logits.device)
    return total, norm


def weighted_cross_entropy(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    total, norm = loss_sum_and_norm(logits, y, weight)
    return total / norm


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    kind: str
    config: dict
    seed: int
    model: nn.Module  # best-validation-loss weights, on CPU, eval mode
    history: list[dict]
    best_epoch: int
    best_val_loss: float
    epochs_run: int
    device_used: str
    device_requested: str
    fallback_reason: str | None
    seconds: float
    valid_pred: np.ndarray  # class indices from the returned CPU model
    metrics: dict  # compute_metrics on those exact predictions


@torch.no_grad()
def predict_proba(model: nn.Module, inputs: NeuralInputs, batch_size: int = 512) -> np.ndarray:
    """Class probabilities (N, 3), computed in eval mode on the model's current device."""
    model.eval()
    device = next(model.parameters()).device
    out = []
    for start in range(0, inputs.n, batch_size):
        sl = slice(start, start + batch_size)
        logits = model(inputs.stats[sl].to(device), inputs.ids[sl].to(device))
        out.append(torch.softmax(logits, dim=1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, N_CLASSES), dtype=np.float32)


@torch.no_grad()
def _evaluate(model: nn.Module, data: NeuralInputs, weight, batch_size: int = 512):
    model.eval()
    tot, norm, preds = 0.0, 0.0, []
    for start in range(0, data.n, batch_size):
        sl = slice(start, start + batch_size)
        logits = model(data.stats[sl], data.ids[sl])
        s, n = loss_sum_and_norm(logits, data.y[sl], weight)
        tot += float(s)
        norm += float(n)
        preds.append(logits.argmax(1).cpu())
    return tot / norm, torch.cat(preds).numpy()


def _train_once(
    kind: str, train: NeuralInputs, valid: NeuralInputs, vocab_size: int, config: dict, seed: int, device: torch.device
) -> dict:
    set_seed(seed)
    model = build_model(kind, train.stats.shape[1], vocab_size, config).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    weight = class_weights(train.y.numpy(), config.get("class_weight"))
    w_dev = None if weight is None else weight.to(device)
    tr, va = train.to(device), valid.to(device)
    gen = torch.Generator().manual_seed(seed)
    y_valid_np = valid.y.numpy()

    history: list[dict] = []
    best_loss, best_epoch, best_state, bad = float("inf"), 0, None, 0
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(tr.n, generator=gen).to(device)
        tot, norm = 0.0, 0.0
        for start in range(0, tr.n, config["batch_size"]):
            idx = perm[start : start + config["batch_size"]]
            logits = model(tr.stats[idx], tr.ids[idx])
            s, n = loss_sum_and_norm(logits, tr.y[idx], w_dev)
            loss = s / n
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            tot += float(s.detach())
            norm += float(n.detach())
        val_loss, val_pred = _evaluate(model, va, w_dev)
        if not np.isfinite(val_loss) or not np.isfinite(tot):
            raise RuntimeError(f"non-finite loss at epoch {epoch}")
        history.append(
            {
                "epoch": epoch,
                "train_loss": tot / norm,  # running average in train mode (dropout on)
                "val_loss": val_loss,
                "val_macro_f1": float(f1_score(y_valid_np, val_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
                "val_accuracy": float(accuracy_score(y_valid_np, val_pred)),
            }
        )
        if val_loss < best_loss - config["min_delta"]:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= config["patience"]:
                break
    model = build_model(kind, train.stats.shape[1], vocab_size, config)
    model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "history": history, "best_epoch": best_epoch, "best_loss": best_loss}


def train_run(
    kind: str,
    train: NeuralInputs,
    valid: NeuralInputs,
    vocab_size: int,
    config: dict,
    seed: int = RANDOM_SEED,
    device: torch.device | None = None,
) -> RunResult:
    """Train one network with early stopping on validation loss.

    If any error occurs on an accelerator (e.g. an unsupported MPS op), the whole run is
    discarded and restarted from scratch on the CPU with the same seed - training never
    switches devices part-way through. The returned model, its validation predictions and
    its metrics are always computed on the CPU from the restored best weights.
    """
    device = device or torch.device("cpu")
    t0 = time.time()
    fallback = None
    used = device
    try:
        out = _train_once(kind, train, valid, vocab_size, config, seed, device)
    except (RuntimeError, NotImplementedError) as exc:
        if device.type == "cpu":
            raise
        fallback = f"{type(exc).__name__}: {exc}"
        warnings.warn(f"{kind} run failed on {device.type} ({fallback}); restarting cleanly on CPU.")
        used = torch.device("cpu")
        out = _train_once(kind, train, valid, vocab_size, config, seed, used)
    model = out["model"]
    probs = predict_proba(model, valid)
    pred = probs.argmax(1)
    metrics = compute_metrics(indices_to_labels(valid.y.numpy()), indices_to_labels(pred))
    return RunResult(
        kind=kind, config=dict(config), seed=seed, model=model, history=out["history"],
        best_epoch=out["best_epoch"], best_val_loss=float(out["best_loss"]), epochs_run=len(out["history"]),
        device_used=used.type, device_requested=device.type, fallback_reason=fallback,
        seconds=time.time() - t0, valid_pred=pred, metrics=metrics,
    )


def select_best_neural(entries: list[dict]) -> dict:
    """Highest validation macro F1; deterministic tie-break: lower lr, then no class weights."""
    if not entries:
        raise ValueError("Empty grid")
    return sorted(entries, key=lambda e: (-e["macro_f1"], e["lr"], 0 if e["class_weight"] is None else 1))[0]


def config_grid() -> list[dict]:
    return [{**BASE_CONFIG, "lr": lr, "class_weight": cw} for lr in LR_GRID for cw in CLASS_WEIGHT_GRID]


# ---------------------------------------------------------------------------
# Checkpoints and inference
# ---------------------------------------------------------------------------

CHECKPOINT_VERSION = 1


def save_checkpoint(
    path: Path, run: RunResult, pre: Preprocessor, metrics: dict | None = None, extra: dict | None = None
) -> Path:
    """Self-contained checkpoint (weights, architecture/config, label mapping, preprocessing).

    Stored with plain Python/tensor types only so it loads with ``weights_only=True``.
    ``metrics`` default to the metrics of the exact predictions of ``run.model``.
    """
    kind = run.kind
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CHECKPOINT_VERSION,
        "kind": kind,
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in run.config.items()},
        "n_stats": len(FEATURE_COLUMNS),
        "feature_columns": list(FEATURE_COLUMNS),
        "vocab": pre.vocab.itos if kind in ("text", "combined") else None,
        "scaler": pre.scaler.to_dict() if kind in ("stats", "combined") else None,
        "labels": list(LABELS),
        "seed": run.seed,
        "device_used": run.device_used,
        "best_epoch": run.best_epoch,
        "validation_metrics": metrics if metrics is not None else run.metrics,
        "extra": extra or {},
        "state_dict": {k: v.detach().cpu() for k, v in run.model.state_dict().items()},
    }
    torch.save(payload, path)
    return path


class LoadedModel:
    """A checkpoint restored for inference without retraining."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.kind = payload["kind"]
        self.labels = list(payload["labels"])
        self.config = payload["config"]
        self.vocab = Vocabulary(payload["vocab"]) if payload["vocab"] is not None else None
        self.scaler = StatsScaler.from_dict(payload["scaler"]) if payload["scaler"] is not None else None
        self.model = build_model(
            self.kind, payload["n_stats"], len(self.vocab) if self.vocab else 2, self.config
        )
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

    def prepare(self, df: pl.DataFrame) -> NeuralInputs:
        n = df.height
        stats = (
            torch.from_numpy(self.scaler.transform(stats_matrix(df)))
            if self.scaler is not None
            else torch.zeros((n, self.payload["n_stats"]))
        )
        ids = (
            torch.from_numpy(self.vocab.encode(df[TEXT_COLUMN].to_list(), self.config["max_len"]))
            if self.vocab is not None
            else torch.zeros((n, 1), dtype=torch.int64)
        )
        return NeuralInputs(stats, ids, None)

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        return predict_proba(self.model, self.prepare(df))

    def predict_labels(self, df: pl.DataFrame) -> np.ndarray:
        return np.array([self.labels[i] for i in self.predict_proba(df).argmax(1)])


def load_checkpoint(path: Path) -> LoadedModel:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported checkpoint version {payload.get('version')!r}")
    if list(payload["labels"]) != LABELS:
        raise ValueError("Checkpoint label order differs from the project's LABELS")
    return LoadedModel(payload)
