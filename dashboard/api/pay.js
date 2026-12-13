const { settings, validate, fraudProbability, riskLevel } = require("./_lib");
const { start } = require("./_otp");

// Score a payment and decide what happens next: approve, ask for an OTP, or ask to confirm first.
module.exports = (req, res) => {
  const cfg = settings();
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "Use POST with a JSON body" });
  }
  const { errors, txn } = validate(req.body, cfg);
  if (errors.length) return res.status(400).json({ error: "Invalid input", details: errors });
  const p = fraudProbability(txn);
  const level = riskLevel(p, cfg);
  res.status(200).json({ fraud_probability: Math.round(p * 1000) / 1000, risk_level: level, ...start(txn, p, level) });
};
