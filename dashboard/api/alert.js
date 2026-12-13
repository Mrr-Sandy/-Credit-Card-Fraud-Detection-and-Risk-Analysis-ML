const { settings, validate, fraudProbability, riskLevel } = require("./_lib");
const { buildAlert } = require("./_alert");

// The analyst sends a fraud alert to the card holder. Only Medium and High risk payments get one.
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
  if (level === "Low") {
    return res.status(200).json({ sent: false, risk_level: level, fraud_probability: Math.round(p * 1000) / 1000,
      reason: "Low risk, so no alert is sent." });
  }
  res.status(200).json({ sent: true, sent_at: new Date().toISOString(), ...buildAlert(txn, p, level) });
};
