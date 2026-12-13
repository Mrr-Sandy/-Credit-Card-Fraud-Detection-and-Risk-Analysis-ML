import argparse

import joblib
import pandas as pd

from features import build_features

# probability below LOW_LIMIT is Low, from HIGH_LIMIT upwards is High, the rest is Medium
LOW_LIMIT = 0.30
HIGH_LIMIT = 0.70
MODEL_PATH = "models/random_forest.joblib"
SCALER_PATH = "models/scaler_values.csv"


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def load_scaler(path=SCALER_PATH):
    # mean and std that were saved from the train set in preprocess.py
    return pd.read_csv(path, index_col=0)


def prepare_input(transaction, model):
    # one raw transaction (dict) -> same feature columns the model was trained on
    df = build_features(pd.DataFrame([transaction]))
    # a single row only creates one type_* column, so add the missing ones as 0
    return df.reindex(columns=model.feature_names_in_, fill_value=0)


def scale_input(df, scaler):
    # use the train mean/std, never recompute them on new data
    df = df.copy()
    cols = list(scaler.index)
    df[cols] = (df[cols] - scaler["mean"]) / scaler["std"]
    return df


def fraud_probability(transaction, model, scaler):
    X = scale_input(prepare_input(transaction, model), scaler)
    return float(model.predict_proba(X)[0, 1])


def risk_level(probability):
    if probability < LOW_LIMIT:
        return "Low"
    if probability < HIGH_LIMIT:
        return "Medium"
    return "High"


def predict_transaction(transaction, model=None, scaler=None):
    # main function: raw transaction in, probability and risk level out
    model = model or load_model()
    scaler = scaler if scaler is not None else load_scaler()
    prob = fraud_probability(transaction, model, scaler)
    return {"fraud_probability": round(prob, 3), "risk_level": risk_level(prob)}


# SHAP values add up, so related columns are summed into one plain-language part
# (same groups as dashboard/api/_shap.js)
GROUPS = {
    "Amount vs usual spending": ["amount_ratio"],
    "Amount": ["amount"],
    "Card's usual spending": ["avg_spending"],
    "Time of day": ["hour", "is_night"],
    "Payments in the last hour": ["txn_count_1h"],
    "Location": ["new_location"],
    "Payment type": ["type_atm", "type_online", "type_pos"],
}


def explain_transaction(transaction, model=None, scaler=None):
    # how much each part of the payment moved the fraud probability away from the model's average
    import shap  # only needed here, so predicting works without it

    model = model or load_model()
    scaler = scaler if scaler is not None else load_scaler()
    X = scale_input(prepare_input(transaction, model), scaler)
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    values = values[0, :, 1] if values.ndim == 3 else values[1][0]
    by_name = dict(zip(model.feature_names_in_, values))
    parts = {label: round(float(sum(by_name.get(c, 0.0) for c in cols)), 4) for label, cols in GROUPS.items()}
    base = explainer.expected_value
    base = float(base[1] if hasattr(base, "__len__") else base)
    return {"base": round(base, 4),
            "parts": dict(sorted(parts.items(), key=lambda kv: -abs(kv[1])))}


EXAMPLES = {
    "usual daytime purchase": {"amount": 450, "hour": 14, "txn_count_1h": 1, "avg_spending": 700,
                               "new_location": 0, "txn_type": "pos"},
    "big amount, but daytime and usual place": {"amount": 9000, "hour": 15, "txn_count_1h": 1,
                                                "avg_spending": 800, "new_location": 0, "txn_type": "online"},
    "big amount, night, new place, many txns": {"amount": 35000, "hour": 2, "txn_count_1h": 6,
                                                "avg_spending": 600, "new_location": 1, "txn_type": "online"},
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Score one transaction. Run without arguments to see three examples.")
    parser.add_argument("--amount", type=float, help="transaction amount in rupees")
    parser.add_argument("--avg-spending", type=float, help="amount the card usually spends")
    parser.add_argument("--hour", type=int, choices=range(24), metavar="0-23", help="hour of the day")
    parser.add_argument("--txn-count", type=int, default=1, help="transactions by the card in the last hour")
    parser.add_argument("--new-location", action="store_true", help="the transaction is from a new location")
    parser.add_argument("--type", dest="txn_type", choices=["online", "pos", "atm"], default="online")
    parser.add_argument("--explain", action="store_true", help="also show what pushed the score up or down (SHAP)")
    args = parser.parse_args(argv)
    given = [args.amount, args.avg_spending, args.hour]
    if any(v is not None for v in given) and any(v is None for v in given):
        parser.error("--amount, --avg-spending and --hour must be given together")
    if args.amount is not None and (args.amount <= 0 or args.avg_spending <= 0):
        parser.error("--amount and --avg-spending must be above 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    model, scaler = load_model(), load_scaler()
    if args.amount is None:
        for name, txn in EXAMPLES.items():
            print(f"{name}: {predict_transaction(txn, model, scaler)}")
            if args.explain:
                print_explanation(explain_transaction(txn, model, scaler))
        return
    txn = {"amount": args.amount, "hour": args.hour, "txn_count_1h": args.txn_count,
           "avg_spending": args.avg_spending, "new_location": int(args.new_location),
           "txn_type": args.txn_type}
    print(predict_transaction(txn, model, scaler))
    if args.explain:
        print_explanation(explain_transaction(txn, model, scaler))


def print_explanation(exp):
    print(f"  model's average {exp['base'] * 100:5.1f}%")
    for label, effect in exp["parts"].items():
        print(f"  {effect * 100:+6.1f} pts  {label}")
    total = exp["base"] + sum(exp["parts"].values())
    print(f"  = {total * 100:5.1f}%")


if __name__ == "__main__":
    main()
