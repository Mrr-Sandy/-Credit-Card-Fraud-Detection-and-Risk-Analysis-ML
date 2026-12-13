// Step-up check for risky payments: Low goes through, Medium needs an OTP,
// High needs the card holder to confirm first and then an OTP.
// There is no database, so the state travels in a signed token.
const crypto = require("crypto");

const OTP_TTL = 120;        // seconds an OTP stays valid
const CONFIRM_TTL = 300;    // seconds to answer "did you make this payment?"
const MAX_TRIES = 3;        // wrong OTPs before the card is blocked

function secret() {
  // set OTP_SECRET in the Vercel project for a fixed key; the fallback is fine for the demo
  return process.env.OTP_SECRET || process.env.VERCEL_DEPLOYMENT_ID || "fraud-radar-local";
}

const b64 = (s) => Buffer.from(s).toString("base64url");
const sign = (body) => crypto.createHmac("sha256", secret()).update(body).digest("base64url");
const hashOtp = (otp, nonce) => crypto.createHash("sha256").update(`${nonce}:${otp}`).digest("hex");

function makeToken(state) {
  const body = b64(JSON.stringify(state));
  return `${body}.${sign(body)}`;
}

function readToken(token) {
  if (typeof token !== "string" || !token.includes(".")) return null;
  const [body, sig] = token.split(".");
  const want = sign(body);
  if (!sig || sig.length !== want.length || !crypto.timingSafeEqual(Buffer.from(sig), Buffer.from(want))) return null;
  try { return JSON.parse(Buffer.from(body, "base64url").toString()); } catch (e) { return null; }
}

const now = () => Math.floor(Date.now() / 1000);

function newOtp(base) {
  const otp = String(crypto.randomInt(0, 1000000)).padStart(6, "0");
  const nonce = crypto.randomBytes(8).toString("hex");
  const state = { ...base, stage: "otp", nonce, h: hashOtp(otp, nonce), exp: now() + OTP_TTL, left: MAX_TRIES };
  return { otp, state };
}

function smsText(otp, amount) {
  return `${otp} is your OTP for a payment of Rs ${Number(amount).toLocaleString("en-IN")}. It is valid for 2 minutes. Do not share it with anyone.`;
}

// first step, called with the scored payment
function start(txn, p, level) {
  const base = { amount: Math.round(txn.amount), p: Math.round(p * 1000) / 1000, level };
  if (level === "Low") return { status: "approved", reason: "Low risk, no extra check needed" };
  if (level === "High") {
    const state = { ...base, stage: "confirm", exp: now() + CONFIRM_TTL };
    return { status: "confirm_required", token: makeToken(state), expires_in: CONFIRM_TTL };
  }
  const { otp, state } = newOtp(base);
  return { status: "otp_required", token: makeToken(state), expires_in: OTP_TTL, left: MAX_TRIES, sms: smsText(otp, base.amount) };
}

// later steps: { token, answer: "yes" | "no" } or { token, otp }
function step(body) {
  const s = readToken(body && body.token);
  if (!s) return { code: 400, out: { status: "error", error: "This check is not valid. Start the payment again." } };
  if (now() > s.exp) return { code: 410, out: { status: "expired", error: "Time ran out. Start the payment again." } };

  if (s.stage === "confirm") {
    if (body.answer === "no") return { code: 200, out: { status: "blocked", reason: "You said you did not make this payment, so the card is blocked." } };
    if (body.answer !== "yes") return { code: 400, out: { status: "error", error: "Answer yes or no." } };
    const { otp, state } = newOtp({ amount: s.amount, p: s.p, level: s.level });
    return { code: 200, out: { status: "otp_required", token: makeToken(state), expires_in: OTP_TTL, left: MAX_TRIES, sms: smsText(otp, s.amount) } };
  }

  if (s.stage === "otp") {
    const otp = String((body && body.otp) || "").trim();
    if (!/^\d{6}$/.test(otp)) return { code: 400, out: { status: "error", error: "Enter the 6-digit OTP." } };
    if (hashOtp(otp, s.nonce) === s.h) return { code: 200, out: { status: "approved", reason: "OTP matched, payment approved" } };
    const left = s.left - 1;
    if (left <= 0) return { code: 200, out: { status: "blocked", reason: `Wrong OTP ${MAX_TRIES} times, so the card is blocked.` } };
    return { code: 200, out: { status: "wrong_otp", token: makeToken({ ...s, left }), left, expires_in: s.exp - now() } };
  }
  return { code: 400, out: { status: "error", error: "This check is not valid. Start the payment again." } };
}

module.exports = { start, step, readToken, MAX_TRIES };
