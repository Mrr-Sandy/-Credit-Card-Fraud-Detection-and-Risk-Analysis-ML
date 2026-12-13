// The fraud alert a bank texts to the card holder when a payment looks risky.
// The reasons come from the SHAP explanation: the parts that pushed the score up the most.
const { explain } = require("./_shap");
const { buildFeatures, scaled } = require("./_lib");

function reasonText(part, txn, f) {
  switch (part.key) {
    case "ratio": return `the amount is ${f.amount_ratio.toFixed(1)}× your usual spending`;
    case "amount": return "it is a large amount";
    case "time": return f.is_night ? "it was made late at night" : "it was made at an unusual time";
    case "count": return `there were ${txn.txn_count_1h} payments in the last hour`;
    case "location": return "it came from a new location";
    case "type": return `it is ${txn.txn_type === "atm" ? "an ATM withdrawal" : txn.txn_type === "pos" ? "a card machine payment" : "an online payment"}`;
    case "usual": return "your card usually spends very little";
    default: return null;
  }
}

function hourText(h) {
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `${h12}:00 ${h < 12 ? "AM" : "PM"}`;
}

function buildAlert(txn, p, level) {
  const f = buildFeatures(txn);
  const exp = explain(txn, f, scaled(f));
  const reasons = exp.parts.filter((x) => x.effect > 0.01).slice(0, 2).map((x) => reasonText(x, txn, f)).filter(Boolean);
  const amount = "Rs " + Math.round(txn.amount).toLocaleString("en-IN");
  const why = reasons.length ? ` It looks unusual because ${reasons.join(" and ")}.` : "";
  const message = `Fraud alert: a payment of ${amount} on your card at ${hourText(txn.hour)} may be risky.${why} ` +
    "If this was you, ignore this message. If not, reply NO to block your card.";
  return { message, reasons, risk_level: level, fraud_probability: Math.round(p * 1000) / 1000 };
}

module.exports = { buildAlert };
