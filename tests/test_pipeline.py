import json
import shutil
import subprocess

import pandas as pd
import pytest

from features import build_features
from compare_models import METRICS, count_wins
from predict import (HIGH_LIMIT, LOW_LIMIT, explain_transaction, load_model, load_scaler,
                     parse_args, predict_transaction, prepare_input, risk_level, scale_input)

USUAL = {"amount": 450, "hour": 14, "txn_count_1h": 1, "avg_spending": 700,
         "new_location": 0, "txn_type": "pos"}
NIGHT_BURST = {"amount": 35000, "hour": 2, "txn_count_1h": 6, "avg_spending": 600,
               "new_location": 1, "txn_type": "online"}


# ---- data ----
def test_dataset_shape_and_fraud_share():
    df = pd.read_csv("data/transactions.csv")
    assert df.shape == (5000, 7)
    assert df["is_fraud"].mean() == pytest.approx(0.05)
    assert df.isnull().sum().sum() == 0


def test_train_is_balanced_and_test_is_not():
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    assert train["is_fraud"].mean() == pytest.approx(0.5)
    assert test["is_fraud"].mean() == pytest.approx(0.05)


def test_test_set_keeps_original_fraud_count():
    # oversampling must only touch train, so test must keep its original fraud count
    assert pd.read_csv("data/test.csv")["is_fraud"].sum() == 50


# ---- features ----
def test_build_features_values():
    out = build_features(pd.DataFrame([{**NIGHT_BURST}]))
    assert out.loc[0, "amount_ratio"] == pytest.approx(58.333)
    assert out.loc[0, "is_night"] == 1
    assert out.loc[0, "type_online"] == 1


@pytest.mark.parametrize("hour,expected", [(22, 0), (23, 1), (0, 1), (4, 1), (5, 0), (14, 0)])
def test_is_night_boundaries(hour, expected):
    row = {**USUAL, "hour": hour}
    assert build_features(pd.DataFrame([row])).loc[0, "is_night"] == expected


# ---- risk levels ----
@pytest.mark.parametrize("p,level", [
    (0.0, "Low"), (LOW_LIMIT - 0.001, "Low"), (LOW_LIMIT, "Medium"),
    (HIGH_LIMIT - 0.001, "Medium"), (HIGH_LIMIT, "High"), (1.0, "High"),
])
def test_risk_level_boundaries(p, level):
    assert risk_level(p) == level


# ---- prediction ----
def test_predict_transaction_output():
    out = predict_transaction(USUAL)
    assert set(out) == {"fraud_probability", "risk_level"}
    assert 0 <= out["fraud_probability"] <= 1


def test_usual_is_low_and_night_burst_is_high():
    assert predict_transaction(USUAL)["risk_level"] == "Low"
    assert predict_transaction(NIGHT_BURST)["risk_level"] == "High"


def test_probability_goes_up_with_riskier_inputs():
    model, scaler = load_model(), load_scaler()
    low = predict_transaction(USUAL, model, scaler)["fraud_probability"]
    high = predict_transaction(NIGHT_BURST, model, scaler)["fraud_probability"]
    assert high > low


# ---- command line ----
def test_cli_requires_amount_avg_and_hour_together():
    with pytest.raises(SystemExit):
        parse_args(["--amount", "500"])


def test_cli_rejects_bad_hour():
    with pytest.raises(SystemExit):
        parse_args(["--amount", "500", "--avg-spending", "400", "--hour", "30"])


def test_cli_parses_a_full_transaction():
    args = parse_args(["--amount", "500", "--avg-spending", "400", "--hour", "3",
                       "--txn-count", "5", "--new-location", "--type", "atm"])
    assert (args.amount, args.hour, args.txn_count, args.new_location, args.txn_type) == (500, 3, 5, True, "atm")


# ---- the web dashboard must give the same answers as the Python model ----
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_dashboard_api_matches_python_model():
    # every row, unrounded: a value close to a split must go down the same branch in both
    raw = pd.read_csv("data/transactions.csv").drop(columns="is_fraud")
    rows = raw.to_dict("records")
    js = ("const L=require('./dashboard/api/_lib.js');"
          "const rows=JSON.parse(require('fs').readFileSync(0,'utf8'));"
          "console.log(JSON.stringify(rows.map(r=>L.fraudProbability(r))));")
    out = subprocess.run(["node", "-e", js], input=json.dumps(rows), capture_output=True, text=True, check=True)
    js_probs = json.loads(out.stdout)
    model, scaler = load_model(), load_scaler()
    X = pd.concat([scale_input(prepare_input(r, model), scaler) for r in rows])
    py_probs = model.predict_proba(X)[:, 1]
    assert max(abs(a - b) for a, b in zip(js_probs, py_probs)) < 1e-6


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_dashboard_shap_matches_shap_library():
    shap = pytest.importorskip("shap")
    raw = pd.read_csv("data/transactions.csv").drop(columns="is_fraud").sample(80, random_state=11)
    rows = raw.to_dict("records")
    js = ("const L=require('./dashboard/api/_lib.js'),S=require('./dashboard/api/_shap.js');"
          "const rows=JSON.parse(require('fs').readFileSync(0,'utf8'));"
          "console.log(JSON.stringify({base:S.baseValue(),phi:rows.map(r=>S.shapValues(L.scaled(L.buildFeatures(r))))}));")
    out = json.loads(subprocess.run(["node", "-e", js], input=json.dumps(rows), capture_output=True, text=True, check=True).stdout)
    model, scaler = load_model(), load_scaler()
    X = pd.concat([scale_input(prepare_input(r, model), scaler) for r in rows])
    expected = shap.TreeExplainer(model).shap_values(X)[:, :, 1]
    assert abs(out["base"] - shap.TreeExplainer(model).expected_value[1]) < 1e-9
    assert max(abs(a - b) for row_a, row_b in zip(out["phi"], expected) for a, b in zip(row_a, row_b)) < 1e-6


def test_explanation_adds_up_to_the_probability():
    pytest.importorskip("shap")
    txn = {"amount": 8000, "hour": 23, "txn_count_1h": 1, "avg_spending": 800, "new_location": 1, "txn_type": "pos"}
    exp = explain_transaction(txn)
    prob = predict_transaction(txn)["fraud_probability"]
    assert abs(exp["base"] + sum(exp["parts"].values()) - prob) < 0.002
    assert set(exp["parts"]) == {"Amount vs usual spending", "Amount", "Card's usual spending", "Time of day",
                                 "Payments in the last hour", "Location", "Payment type"}


# ---- model comparison ----
def test_count_wins_gives_every_tied_model_the_win():
    table = pd.DataFrame(
        {m: [0.9, 0.9, 0.5] for m in METRICS}, index=["A", "B", "C"])
    table.loc["A", "F1"] = 0.95
    wins = count_wins(table)
    assert "F1" in wins["A"] and "F1" not in wins["B"]
    assert "Recall" in wins["A"] and "Recall" in wins["B"]  # tie
    assert wins["C"] == []


def test_every_metric_has_a_winner():
    table = pd.DataFrame({m: [0.4, 0.8] for m in METRICS}, index=["A", "B"])
    wins = count_wins(table)
    assert sum(len(w) for w in wins.values()) == len(METRICS)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_dashboard_otp_flow():
    # Low passes, Medium needs an OTP, High needs a yes first; 3 wrong OTPs block the card
    js = r"""
const L = require('./dashboard/api/_lib.js'), O = require('./dashboard/api/_otp.js');
const cfg = L.settings();
const pay = (t) => { const { txn } = L.validate(t, cfg); const p = L.fraudProbability(txn); return O.start(txn, p, L.riskLevel(p, cfg)); };
const low = pay({ amount: 450, avg_spending: 700, hour: 14, txn_count_1h: 1, new_location: 0, txn_type: 'pos' });
const med = pay({ amount: 8000, avg_spending: 800, hour: 23, txn_count_1h: 1, new_location: 1, txn_type: 'pos' });
const otp = med.sms.slice(0, 6);
const wrong = otp === '000000' ? '111111' : '000000';
const right = O.step({ token: med.token, otp }).out.status;
let tk = med.token, seen = [];
for (let i = 0; i < 3; i++) { const r = O.step({ token: tk, otp: wrong }).out; seen.push(r.status); tk = r.token; }
const high = pay({ amount: 35000, avg_spending: 600, hour: 2, txn_count_1h: 6, new_location: 1, txn_type: 'online' });
const no = O.step({ token: high.token, answer: 'no' }).out.status;
const yes = O.step({ token: high.token, answer: 'yes' }).out.status;
const forged = O.step({ token: med.token.slice(0, -3) + 'abc', otp }).out.status;
console.log(JSON.stringify({ low: low.status, med: med.status, right, seen, high: high.status, no, yes, forged }));
"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["low"] == "approved"
    assert out["med"] == "otp_required" and out["right"] == "approved"
    assert out["seen"] == ["wrong_otp", "wrong_otp", "blocked"]
    assert out["high"] == "confirm_required" and out["no"] == "blocked" and out["yes"] == "otp_required"
    assert out["forged"] == "error"


def test_dashboard_alert():
    # Low risk sends nothing; High risk sends a bank-style message with the top reasons
    js = r"""
const h = require('./dashboard/api/alert.js');
const call = (method, body) => { let out = {}; const res = { setHeader() {}, status(c) { out.code = c; return this; }, json(b) { out.body = b; } }; h({ method, body }, res); return out; };
console.log(JSON.stringify({
  low: call('POST', { amount: 450, avg_spending: 700, hour: 14, txn_count_1h: 1, new_location: 0, txn_type: 'pos' }),
  high: call('POST', { amount: 35000, avg_spending: 600, hour: 2, txn_count_1h: 6, new_location: 1, txn_type: 'online' }),
  get: call('GET'),
}));
"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["low"]["code"] == 200 and out["low"]["body"]["sent"] is False
    high = out["high"]["body"]
    assert high["sent"] is True and high["risk_level"] == "High"
    assert "If this was you, ignore this message" in high["message"]
    assert 1 <= len(high["reasons"]) <= 2
    assert out["get"]["code"] == 405
