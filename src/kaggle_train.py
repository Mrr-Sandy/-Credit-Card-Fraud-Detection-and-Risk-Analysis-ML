"""Train and compare the three algorithms on the real Kaggle credit card fraud dataset.

Dataset: "Credit Card Fraud Detection" (ULB), 284,807 card payments made by European
card holders over two days, 492 of them fraud. Columns V1 to V28 are PCA components
(the original details are hidden for privacy), plus Time, Amount and Class.
Put the file at data/kaggle/creditcard.csv first.

The steps follow the synthetic pipeline: remove duplicate rows, stratified 80/20 split,
scale with the train set's mean and std, oversample fraud in the train set only,
then score every model on the untouched test set with the same 7 metrics and the
same majority-of-wins rule as compare_models.py.

Outputs:
  models/kaggle/*.joblib, models/kaggle/scaler_values.csv
  reports/kaggle/model_scores.csv, model_ranking.csv, model_conclusion.md
  reports/kaggle/figures/model_<name>.png, model_scoreboard.png
"""
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from compare_models import COLORS, METRICS, MUTED, count_wins, f1_range, plot_one, plot_scoreboard, score_model, slug

DATA = "data/kaggle/creditcard.csv"
MODEL_DIR = "models/kaggle"
REPORT_DIR = "reports/kaggle"
FIG_DIR = f"{REPORT_DIR}/figures"
SCALED = ["log_amount", "hour"]


def load(path=DATA):
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Download creditcard.csv from Kaggle (mlg-ulb/creditcardfraud) first.")
    return pd.read_csv(path)


def add_features(df):
    out = df.drop(columns=["Time", "Amount"]).copy()
    out["log_amount"] = np.log1p(df["Amount"])
    out["hour"] = (df["Time"] // 3600) % 24  # hours since the first payment, folded into a day
    return out


def split(df, seed=42):
    df = df.drop_duplicates()
    X, y = add_features(df.drop(columns="Class")), df["Class"]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)


def fit_scaler(X_train):
    return pd.DataFrame({"mean": X_train[SCALED].mean(), "std": X_train[SCALED].std()})


def apply_scaler(X, scaler):
    X = X.copy()
    for col in SCALED:
        X[col] = (X[col] - scaler.loc[col, "mean"]) / scaler.loc[col, "std"]
    return X


def oversample(X, y, seed=42):
    # repeat fraud rows (train set only) until both classes have the same count
    fraud = np.flatnonzero(y.values == 1)
    extra = np.random.default_rng(seed).choice(fraud, size=(y == 0).sum() - len(fraud), replace=True)
    idx = np.concatenate([np.arange(len(y)), extra])
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)


def build_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
    }


def write_conclusion(table, wins, ranking, leader, confusions, info, path):
    rows = ranking.sort_values(["wins", "mean_rank"], ascending=[False, True])
    n = len(METRICS)
    lines = [
        "# Kaggle dataset: model comparison",
        "",
        f"Data: {info['rows']:,} payments after removing {info['dupes']:,} duplicate rows, "
        f"{info['fraud']} of them fraud ({info['rate']:.3f}%).",
        f"Test set: {info['test_rows']:,} payments with {info['test_fraud']} fraud, never seen in training.",
        "",
        "| Model | Metrics won | Mean rank | F1 | F1 range (95%) | Caught | Missed | False alarms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.iterrows():
        c = confusions[name]
        lines.append(f"| {name} | {int(r.wins)} of {n} | {r.mean_rank:.2f} | {table.loc[name, 'F1']:.3f} | "
                     f"{r.f1_low:.3f} to {r.f1_high:.3f} | {c['tp']} | {c['fn']} | {c['fp']} |")
    lines += ["", f"**Leader by majority: {leader}.** It wins {len(wins[leader])} of {n} metrics.", ""]
    for name in rows.index:
        lines.append(f"- {name} wins: {', '.join(wins[name]) or 'none'}.")
    lines += [
        "",
        "## Reading the numbers",
        "",
        "Fraud is under 0.2% of payments here, so accuracy would be above 99.8% even for a model that never flags "
        "anything. Precision, recall, PR-AUC and MCC are the numbers that matter.",
        "",
        "All models use a 0.5 cut-off. A lower cut-off catches more fraud and raises more false alarms.",
        "",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    raw = load()
    dupes = int(raw.duplicated().sum())
    X_train, X_test, y_train, y_test = split(raw)
    scaler = fit_scaler(X_train)
    X_train, X_test = apply_scaler(X_train, scaler), apply_scaler(X_test, scaler)
    scaler.to_csv(f"{MODEL_DIR}/scaler_values.csv")
    X_bal, y_bal = oversample(X_train, y_train)
    info = {"rows": len(raw) - dupes, "dupes": dupes, "fraud": int(y_train.sum() + y_test.sum()),
            "rate": (y_train.sum() + y_test.sum()) / (len(raw) - dupes) * 100,
            "test_rows": len(y_test), "test_fraud": int(y_test.sum())}
    print(f"rows {info['rows']:,} (removed {dupes:,} duplicates), fraud {info['fraud']} ({info['rate']:.3f}%)")
    print(f"train {len(y_train):,} -> {len(y_bal):,} after oversampling, test {len(y_test):,} with {info['test_fraud']} fraud")

    scores, preds, confusions = {}, {}, {}
    for name, model in build_models().items():
        t0 = time.time()
        model.fit(X_bal, y_bal)
        joblib.dump(model, f"{MODEL_DIR}/{slug(name)}.joblib")
        scores[name], preds[name], proba = score_model(model, X_test, y_test)
        tn, fp, fn, tp = confusion_matrix(y_test, preds[name]).ravel()
        confusions[name] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        plot_one(name, scores[name], preds[name], proba, y_test, COLORS.get(name, MUTED), f"{FIG_DIR}/model_{slug(name)}.png")
        print(f"{name}: trained in {time.time() - t0:.0f}s, caught {tp} of {tp + fn}, {fp} false alarms")

    table = pd.DataFrame(scores).T[METRICS]
    wins = count_wins(table)
    ranking = pd.DataFrame({"wins": {n: len(w) for n, w in wins.items()},
                            "mean_rank": table.rank(ascending=False, method="min").mean(axis=1)})
    ranges = {n: f1_range(y_test, preds[n]) for n in scores}
    ranking["f1_low"] = {n: r[0] for n, r in ranges.items()}
    ranking["f1_high"] = {n: r[1] for n, r in ranges.items()}
    leader = max(scores, key=lambda n: (len(wins[n]), table.loc[n, "F1"], table.loc[n, "PR-AUC"]))

    plot_scoreboard(table, wins, leader, f"{FIG_DIR}/model_scoreboard.png")
    table.round(3).to_csv(f"{REPORT_DIR}/model_scores.csv")
    ranking.round(3).to_csv(f"{REPORT_DIR}/model_ranking.csv")
    write_conclusion(table, wins, ranking, leader, confusions, info, f"{REPORT_DIR}/model_conclusion.md")

    print()
    print(table.round(3).to_string())
    print()
    for n in scores:
        print(f"{n}: wins {len(wins[n])} of {len(METRICS)} -> {', '.join(wins[n]) or 'none'}")
    print(f"\nLeader by majority: {leader}")
