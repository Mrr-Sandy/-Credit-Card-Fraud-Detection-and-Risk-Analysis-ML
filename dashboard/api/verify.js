const { step } = require("./_otp");

// Answer the "did you make this payment?" question, or check an OTP.
module.exports = (req, res) => {
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "Use POST with a JSON body" });
  }
  const { code, out } = step(req.body || {});
  res.status(code).json(out);
};
