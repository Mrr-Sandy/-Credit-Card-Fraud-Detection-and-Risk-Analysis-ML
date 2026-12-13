"""SHAP summary of what drives the Random Forest, for the synthetic and the Kaggle model.

Each dot is one test payment. Its position shows how much that feature pushed the
fraud probability up (right) or down (left); its colour shows whether the feature's
value was high (red) or low (blue).

Outputs:
  reports/figures/shap_summary.png          synthetic model, 1,000 test payments
  reports/shap_importance.csv               mean |SHAP| per feature
  reports/kaggle/figures/shap_summary.png   Kaggle model, a sample of test payments
  reports/kaggle/shap_importance.csv
"""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from evaluate import load_test
from predict import load_model


def fraud_shap(model, X):
    values = shap.TreeExplainer(model).shap_values(X)
    return values[:, :, 1] if values.ndim == 3 else values[1]


def save(values, X, title, png, csv):
    os.makedirs(os.path.dirname(png), exist_ok=True)
    importance = pd.Series(np.abs(values).mean(0), index=X.columns).sort_values(ascending=False)
    importance.round(4).rename("mean_abs_shap").to_csv(csv)
    shap.summary_plot(values, X, show=False, max_display=12, plot_size=(8, 5.5))
    plt.title(title, loc="left", fontsize=12)
    plt.xlabel("effect on fraud probability (SHAP value)")
    plt.tight_layout()
    plt.savefig(png, dpi=130)
    plt.close()
    print(f"saved {png}")
    print(importance.head(6).round(4).to_string())
    print()


def synthetic():
    X, _ = load_test()
    values = fraud_shap(load_model(), X)
    save(values, X, "Synthetic data: what pushes the fraud score",
         "reports/figures/shap_summary.png", "reports/shap_importance.csv")


def kaggle(sample=3000, seed=0):
    import kaggle_train as kt

    if not os.path.exists(kt.DATA) or not os.path.exists(f"{kt.MODEL_DIR}/random_forest.joblib"):
        print("Kaggle data or model not found, run src/kaggle_train.py first. Skipping.")
        return
    _, X_test, _, y_test = kt.split(kt.load())
    X_test = kt.apply_scaler(X_test, pd.read_csv(f"{kt.MODEL_DIR}/scaler_values.csv", index_col=0))
    # every fraud case plus a random sample of normal payments, so fraud is visible in the plot
    fraud = X_test[y_test.values == 1]
    normal = X_test[y_test.values == 0].sample(sample - len(fraud), random_state=seed)
    X = pd.concat([fraud, normal])
    values = fraud_shap(joblib.load(f"{kt.MODEL_DIR}/random_forest.joblib"), X)
    save(values, X, f"Kaggle data: what pushes the fraud score ({len(fraud)} fraud + {len(normal):,} normal)",
         "reports/kaggle/figures/shap_summary.png", "reports/kaggle/shap_importance.csv")


if __name__ == "__main__":
    synthetic()
    kaggle()
