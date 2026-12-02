"""Case study: Kareem Hunt (KC RB), 2025 test season.

READ-ONLY analysis. It reads saved project artifacts and writes only into case_study/.
It does not import or change any training code and trains nothing.

    python case_study/hunt_case_study.py

Inputs : results/final_test_predictions.csv  (frozen-model predictions, already evaluated once)
         data/raw/player_stats_week_2025.parquet (raw weekly stats for the full 2025 season)
Outputs: case_study/hunt_predictions_by_week.csv, case_study/hunt_case_study.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
PLAYER_ID = "00-0033923"  # Kareem Hunt (GSIS id)
MODELS = [
    ("baseline_stats", "Stats LR"),
    ("baseline_text", "Text LR"),
    ("baseline_combined", "Combined LR"),
    ("neural_stats", "Stats MLP"),
    ("neural_text", "Text NN"),
    ("neural_combined", "Combined NN"),
]
ABBR = {"Decreasing": "Dec", "Stable": "Stb", "Increasing": "Inc"}
LABELS = ["Decreasing", "Stable", "Increasing"]

pred = pl.read_csv(ROOT / "results" / "final_test_predictions.csv").filter(pl.col("player_id") == PLAYER_ID).sort("week")
raw = (
    pl.read_parquet(ROOT / "data" / "raw" / "player_stats_week_2025.parquet")
    .filter((pl.col("player_id") == PLAYER_ID) & (pl.col("season_type") == "REG"))
    .select("week", "carries", "targets")
    .sort("week")
)

# tidy per-week export (one row per prediction)
rows = []
for r in pred.iter_rows(named=True):
    d = {k: r[k] for k in ["week", "opportunities", "avg3_opportunities", "role_threshold", "next_game_week",
                           "next_game_opportunities", "role_label"]}
    for key, name in MODELS:
        d[f"{name} pred"] = r[f"pred_{key}"]
        d[f"{name} conf"] = round(r[f"p_{key}_{r[f'pred_{key}']}"], 3)
        d[f"{name} correct"] = r[f"pred_{key}"] == r["role_label"]
    rows.append(d)
pl.DataFrame(rows).write_csv(OUT / "hunt_predictions_by_week.csv")

# ---------------------------------------------------------------- figure
fig, (ax, ax2) = plt.subplots(
    2, 1, figsize=(13, 8.4), gridspec_kw={"height_ratios": [3.1, 1.7], "hspace": 0.12}, sharex=True
)
weeks = raw["week"].to_list()
ax.bar(weeks, raw["carries"], color="#8da0cb", label="Carries", width=0.7)
ax.bar(weeks, raw["targets"], bottom=raw["carries"], color="#fc8d62", label="Targets", width=0.7)
# model-ready predictions start with week 3 (needs 3 games of history)
ax.axvspan(0.5, 2.5, color="#eeeeee", zorder=0)
ax.text(1.5, 35.2, "not enough\nhistory", ha="center", va="top", fontsize=8, color="#666")
ax.plot(pred["week"], pred["avg3_opportunities"], "o-", color="black", lw=1.6, ms=4,
        label="3-game average (the baseline the model sees)", zorder=5)
for r in pred.iter_rows(named=True):
    w2 = r["next_game_week"]
    lo, hi = r["avg3_opportunities"] - r["role_threshold"], r["avg3_opportunities"] + r["role_threshold"]
    ax.vlines(w2 + 0.0, lo, hi, color="#2ca02c", lw=7, alpha=0.35, zorder=3)
    col = {"Increasing": "#d62728", "Decreasing": "#1f77b4", "Stable": "#2ca02c"}[r["role_label"]]
    ax.plot(w2, r["next_game_opportunities"], marker="D", color=col, mec="black", ms=7, zorder=6, ls="none")
ax.text(10, 1.0, "bye", ha="center", fontsize=9, color="#666")
ax.set_ylim(0, 36)
ax.set_ylabel("Opportunities per game (carries + targets)")
ax.set_title("Kareem Hunt (RB, KC) - 2025: usage, the 'Stable' band, and what actually happened", fontsize=13, loc="left")
handles, _ = ax.get_legend_handles_labels()
handles += [
    Patch(color="#2ca02c", alpha=0.35, label="'Stable' band for the NEXT game (average +/- threshold)"),
    plt.Line2D([], [], marker="D", color="w", mfc="#d62728", mec="black", ms=7, label="Next game: actual (red = Increasing)"),
    plt.Line2D([], [], marker="D", color="w", mfc="#1f77b4", mec="black", ms=7, label="(blue = Decreasing)"),
    plt.Line2D([], [], marker="D", color="w", mfc="#2ca02c", mec="black", ms=7, label="(green = Stable)"),
]
ax.legend(handles=handles, loc="upper left", fontsize=8, ncol=2, framealpha=0.95)
ax.annotate("After week 11: avg 12.7 -> next game 33\n(Increasing; 5 of 6 models said Inc)",
            xy=(12.15, 33), xytext=(13.0, 31.5), fontsize=8.5, va="center",
            arrowprops=dict(arrowstyle="->", color="black"))
ax.set_xlim(0.5, 18.5)

# model strip, aligned to the GAME being predicted
ax2.set_yticks(range(len(MODELS)))
ax2.set_yticklabels([n for _, n in MODELS], fontsize=9)
ax2.set_ylim(len(MODELS) - 0.5, -1.5)
for r in pred.iter_rows(named=True):
    x = r["next_game_week"]
    ax2.text(x, -1.0, ABBR[r["role_label"]], ha="center", va="center", fontsize=8, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.2", fc="#dddddd", ec="black", lw=0.8))
    for i, (key, _) in enumerate(MODELS):
        ok = r[f"pred_{key}"] == r["role_label"]
        conf = r[f"p_{key}_{r[f'pred_{key}']}"]
        ax2.add_patch(plt.Rectangle((x - 0.46, i - 0.42), 0.92, 0.84, fc="#b7e4b0" if ok else "#f4b6b6", ec="white"))
        ax2.text(x, i, f"{ABBR[r[f'pred_{key}']]}\n{conf:.2f}", ha="center", va="center", fontsize=6.3)
ax2.text(0.6, -1.0, "ACTUAL", fontsize=8, fontweight="bold", va="center")
ax2.set_xticks(range(1, 19))
ax2.set_xlabel("Week of the game being predicted (each prediction is made after the previous game)")
ax2.set_title("Prediction per model (top = predicted label, bottom = model's probability for it; green = correct)",
              fontsize=9, loc="left")
for s in ("top", "right", "left", "bottom"):
    ax2.spines[s].set_visible(False)
ax2.tick_params(length=0)
fig.savefig(OUT / "hunt_case_study.png", dpi=170, bbox_inches="tight")
print("wrote", OUT / "hunt_case_study.png", OUT / "hunt_predictions_by_week.csv")
