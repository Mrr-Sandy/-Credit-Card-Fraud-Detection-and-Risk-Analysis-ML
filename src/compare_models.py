"""Compare every algorithm on the test set and pick a leader by majority of metric wins.

For each algorithm one figure is saved (scores, confusion matrix, ROC and PR curves).
Then one scoreboard figure compares all of them, and the leader is the model that wins
the most metrics. Nothing here changes which model the app serves: that is a separate choice.

Outputs (reports/):
  figures/model_<name>.png        one figure per algorithm
  figures/model_scoreboard.png    all models side by side plus the win count
  model_scores.csv                every metric for every model
  model_ranking.csv               wins, mean rank and F1 range for every model
  model_conclusion.md             the conclusion in words
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from evaluate import load_models, load_test

FIG_DIR = "reports/figures"
METRICS = ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "MCC", "Balanced accuracy"]
COLORS = {"Logistic Regression": "#4c78a8", "Decision Tree": "#e8903d", "Random Forest": "#3f9b6c"}
INK, MUTED, RULE = "#1b1a17", "#6a665c", "#d8d3c6"


def slug(name):
    return name.lower().replace(" ", "_")


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=RULE, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def score_model(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    scores = {
        "Precision": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
        "PR-AUC": average_precision_score(y, proba),
        "MCC": matthews_corrcoef(y, pred),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
    }
    return scores, pred, proba


def f1_range(y, pred, rounds=500, seed=0):
    # resample the test set to see how much F1 could move by luck alone
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    values = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        values.append(f1_score(y[idx], pred[idx], zero_division=0))
    return np.percentile(values, [2.5, 97.5])


def plot_one(name, scores, pred, proba, y, color, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    fig.suptitle(f"{name}", x=0.06, y=0.993, ha="left", fontsize=17, color=INK, fontweight="bold")
    fig.text(0.06, 0.925, f"Test set: {len(y)} transactions, {int(y.sum())} fraud. Predictions use a 0.5 cut-off.",
             fontsize=10, color=MUTED)

    # scores
    ax = axes[0, 0]
    vals = [scores[m] for m in METRICS][::-1]
    labels = METRICS[::-1]
    bars = ax.barh(labels, vals, color=color, height=0.62)
    for b, v in zip(bars, vals):
        ax.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1.16)
    ax.set_title("Scores", loc="left", fontsize=11, color=INK)
    style_axes(ax)
    ax.grid(axis="y", visible=False)

    # confusion matrix (drawn by hand so the four cells look equal)
    ax = axes[0, 1]
    cm = confusion_matrix(y, pred)
    cells = [[("correct", True), ("false alarms", False)], [("missed", False), ("caught", True)]]
    for i in range(2):
        for j in range(2):
            label, good = cells[i][j]
            tint = color if good else ("#c0301c" if cm[i, j] > 0 else "#9a968a")
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=tint, alpha=0.22 if (good or cm[i, j] > 0) else 0.10,
                                       edgecolor="white", linewidth=3))
            ax.text(j + 0.5, i + 0.45, f"{cm[i, j]}", ha="center", va="center", fontsize=22, color=INK, fontweight="bold")
            ax.text(j + 0.5, i + 0.72, label, ha="center", va="center", fontsize=9, color=MUTED)
    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5], ["Predicted normal", "Predicted fraud"], fontsize=9)
    ax.set_yticks([0.5, 1.5], ["Actual\nnormal", "Actual\nfraud"], fontsize=9)
    ax.set_title("Confusion matrix", loc="left", fontsize=11, color=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, colors=MUTED)

    # ROC
    ax = axes[1, 0]
    fpr, tpr, _ = roc_curve(y, proba)
    ax.plot(fpr, tpr, color=color, linewidth=2.2, label=f"AUC = {scores['ROC-AUC']:.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1, label="Random guess")
    ax.set_xlabel("False positive rate", fontsize=9, color=MUTED)
    ax.set_ylabel("True positive rate", fontsize=9, color=MUTED)
    ax.set_title("ROC curve", loc="left", fontsize=11, color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    style_axes(ax)

    # PR
    ax = axes[1, 1]
    precision, recall, _ = precision_recall_curve(y, proba)
    ax.plot(recall, precision, color=color, linewidth=2.2, label=f"AP = {scores['PR-AUC']:.3f}")
    ax.axhline(y.mean(), color=MUTED, linestyle="--", linewidth=1, label=f"Random guess ({y.mean():.2f})")
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Recall", fontsize=9, color=MUTED)
    ax.set_ylabel("Precision", fontsize=9, color=MUTED)
    ax.set_title("Precision-recall curve", loc="left", fontsize=11, color=INK)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.32), frameon=False, fontsize=9)
    style_axes(ax)

    fig.tight_layout(rect=(0.02, 0, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def count_wins(table):
    # the best score on each metric wins it; a tie gives every tied model the win
    wins = {name: [] for name in table.index}
    for metric in METRICS:
        best = table[metric].round(3).max()
        for name in table.index:
            if round(table.loc[name, metric], 3) == best:
                wins[name].append(metric)
    return wins


def plot_scoreboard(table, wins, leader, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [2.6, 1]})
    names = list(table.index)
    width = 0.8 / len(names)
    x = np.arange(len(METRICS))
    for i, name in enumerate(names):
        vals = [table.loc[name, m] for m in METRICS]
        left.bar(x + i * width - 0.4 + width / 2, vals, width * 0.92, color=COLORS.get(name, MUTED), label=name)
    left.set_xticks(x, [m.replace(" ", "\n") for m in METRICS], fontsize=9)
    left.set_ylim(0, 1.08)
    left.set_title("Every metric, every algorithm", loc="left", fontsize=12, color=INK, fontweight="bold")
    left.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    style_axes(left)
    left.grid(axis="x", visible=False)

    order = sorted(names, key=lambda n: len(wins[n]))  # fewest first, so the leader is drawn on top
    counts = [len(wins[n]) for n in order]
    bars = right.barh(order, counts, color=[COLORS.get(n, MUTED) for n in order], height=0.55)
    for bar, n in zip(bars, order):
        suffix = "  leader" if n == leader else ""
        right.text(bar.get_width() + 0.12, bar.get_y() + bar.get_height() / 2, f"{int(bar.get_width())} of {len(METRICS)}{suffix}",
                   va="center", fontsize=10, color=INK, fontweight="bold" if n == leader else "normal")
    right.set_xlim(0, len(METRICS) + 3)
    right.set_xticks(range(len(METRICS) + 1))
    right.set_title("Metrics won", loc="left", fontsize=12, color=INK, fontweight="bold")
    style_axes(right)
    right.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_conclusion(table, wins, ranking, leader, tie_note, path):
    rows = ranking.sort_values(["wins", "mean_rank"], ascending=[False, True])
    lines = [
        "# Model comparison: conclusion",
        "",
        f"All {len(table)} algorithms were scored on the same held-out test set with {len(METRICS)} metrics. "
        "The model that wins the most metrics leads.",
        "",
        "| Model | Metrics won | Mean rank | F1 | F1 range (95%) |",
        "|---|---|---|---|---|",
    ]
    for name, r in rows.iterrows():
        lines.append(f"| {name} | {int(r['wins'])} of {len(METRICS)} | {r['mean_rank']:.2f} | "
                     f"{table.loc[name, 'F1']:.3f} | {r['f1_low']:.3f} to {r['f1_high']:.3f} |")
    lines += ["", f"**Leader by majority: {leader}.** {tie_note}", ""]
    for name in rows.index:
        won = ", ".join(wins[name]) if wins[name] else "none"
        lines.append(f"- {name} wins: {won}.")
    lead_row = ranking.loc[leader]
    overlaps = [n for n in ranking.index if n != leader
                and ranking.loc[n, "f1_high"] >= lead_row["f1_low"] and ranking.loc[n, "f1_low"] <= lead_row["f1_high"]]
    lines += ["", "## How much to trust this", ""]
    if overlaps:
        lines.append(f"The F1 range of {leader} overlaps with {' and '.join(overlaps)}. "
                     "With only 50 fraud cases in the test set, part of the gap can be luck, "
                     "so the lead is a hint and not proof.")
    else:
        lines.append(f"The F1 range of {leader} does not overlap with the others, so its lead is unlikely to be luck.")
    lines += ["", "The final choice is yours. This script does not change the model used by the app.", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    X, y = load_test()
    models = load_models()

    scores, preds, probas = {}, {}, {}
    for name, model in models.items():
        scores[name], preds[name], probas[name] = score_model(model, X, y)
        plot_one(name, scores[name], preds[name], probas[name], y, COLORS.get(name, MUTED),
                 f"{FIG_DIR}/model_{slug(name)}.png")
        print(f"saved {FIG_DIR}/model_{slug(name)}.png")

    table = pd.DataFrame(scores).T[METRICS]
    wins = count_wins(table)
    ranks = table.rank(ascending=False, method="min")
    ranking = pd.DataFrame({
        "wins": {n: len(w) for n, w in wins.items()},
        "mean_rank": ranks.mean(axis=1),
    })
    ranges = {n: f1_range(y, preds[n]) for n in models}
    ranking["f1_low"] = {n: r[0] for n, r in ranges.items()}
    ranking["f1_high"] = {n: r[1] for n, r in ranges.items()}

    top = ranking["wins"].max()
    tied = ranking[ranking["wins"] == top].index.tolist()
    if len(tied) == 1:
        leader, tie_note = tied[0], f"It wins {top} of {len(METRICS)} metrics."
    else:
        leader = max(tied, key=lambda n: (table.loc[n, "F1"], table.loc[n, "PR-AUC"]))
        tie_note = (f"{', '.join(tied)} tied on {top} wins, so the tie was broken by F1, then PR-AUC.")

    plot_scoreboard(table, wins, leader, f"{FIG_DIR}/model_scoreboard.png")
    table.round(3).to_csv("reports/model_scores.csv")
    ranking.round(3).to_csv("reports/model_ranking.csv")
    write_conclusion(table, wins, ranking, leader, tie_note, "reports/model_conclusion.md")

    print()
    print(table.round(3).to_string())
    print()
    for n in models:
        print(f"{n}: wins {len(wins[n])} of {len(METRICS)} -> {', '.join(wins[n]) or 'none'}")
    print(f"\nLeader by majority: {leader}. {tie_note}")
