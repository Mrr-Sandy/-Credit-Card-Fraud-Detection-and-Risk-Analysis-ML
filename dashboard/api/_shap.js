// TreeSHAP (Lundberg et al., 2018): how much each feature moved this payment's fraud
// probability away from the model's average. Exact for tree models, and the parts add
// up: base + sum of contributions = the model's probability.
const model = require("./_model.json");

// path arrays are shared buffers; each recursion level works on its own slice, as in shap's pytree.py
function extend(fi, zf, of, pw, d, zero, one, feature) {
  fi[d] = feature; zf[d] = zero; of[d] = one; pw[d] = d === 0 ? 1 : 0;
  for (let i = d - 1; i >= 0; i--) {
    pw[i + 1] += (one * pw[i] * (i + 1)) / (d + 1);
    pw[i] = (zero * pw[i] * (d - i)) / (d + 1);
  }
}

function unwind(fi, zf, of, pw, d, k) {
  const one = of[k], zero = zf[k];
  let next = pw[d];
  for (let i = d - 1; i >= 0; i--) {
    if (one !== 0) {
      const tmp = pw[i];
      pw[i] = (next * (d + 1)) / ((i + 1) * one);
      next = tmp - (pw[i] * zero * (d - i)) / (d + 1);
    } else {
      pw[i] = (pw[i] * (d + 1)) / (zero * (d - i));
    }
  }
  for (let i = k; i < d; i++) { fi[i] = fi[i + 1]; zf[i] = zf[i + 1]; of[i] = of[i + 1]; }
}

function unwoundSum(zf, of, pw, d, k) {
  const one = of[k], zero = zf[k];
  let next = pw[d], total = 0;
  for (let i = d - 1; i >= 0; i--) {
    if (one !== 0) {
      const tmp = (next * (d + 1)) / ((i + 1) * one);
      total += tmp;
      next = pw[i] - tmp * zero * ((d - i) / (d + 1));
    } else {
      total += pw[i] / zero / ((d - i) / (d + 1));
    }
  }
  return total;
}

// P = { fi, zf, of, pw } are the parent's views; the child's views start at offset d + 1
function recurse(tree, x, phi, node, P, d, zero, one, feature) {
  const sub = (a) => { const v = a.subarray(d + 1); v.set(a.subarray(0, d + 1)); return v; };
  const fi = sub(P.fi), zf = sub(P.zf), of = sub(P.of), pw = sub(P.pw);
  extend(fi, zf, of, pw, d, zero, one, feature);
  const f = tree.f[node];
  if (f === -1) {
    for (let i = 1; i <= d; i++) phi[fi[i]] += unwoundSum(zf, of, pw, d, i) * (of[i] - zf[i]) * tree.t[node];
    return;
  }
  const hot = x[f] <= tree.t[node] ? tree.l[node] : tree.r[node];
  const cold = hot === tree.l[node] ? tree.r[node] : tree.l[node];
  let inZero = 1, inOne = 1, k = 0;
  while (k <= d && fi[k] !== f) k++;
  if (k !== d + 1) {
    inZero = zf[k]; inOne = of[k];
    unwind(fi, zf, of, pw, d, k);
    d -= 1;
  }
  const w = tree.c[node], me = { fi, zf, of, pw };
  recurse(tree, x, phi, hot, me, d + 1, (tree.c[hot] / w) * inZero, inOne, f);
  recurse(tree, x, phi, cold, me, d + 1, (tree.c[cold] / w) * inZero, 0, f);
}

function depthOf(tree, n = 0) {
  return tree.f[n] === -1 ? 0 : 1 + Math.max(depthOf(tree, tree.l[n]), depthOf(tree, tree.r[n]));
}

function treeShap(tree, x, phi) {
  const D = depthOf(tree) + 2, size = 4000; // room for every level's slice
  const P = { fi: new Int32Array(size).fill(-1), zf: new Float64Array(size), of: new Float64Array(size), pw: new Float64Array(size) };
  recurse(tree, x, phi, 0, P, 0, 1, 1, -1);
}

function expected(tree) {
  let sum = 0;
  for (let n = 0; n < tree.f.length; n++) if (tree.f[n] === -1) sum += tree.t[n] * tree.c[n];
  return sum / tree.c[0];
}

let BASE = null;
function baseValue() {
  if (BASE === null) BASE = model.trees.reduce((a, t) => a + expected(t), 0) / model.trees.length;
  return BASE;
}

// x: scaled feature vector in model.features order
function shapValues(x) {
  const phi = new Array(model.features.length).fill(0);
  for (const tree of model.trees) treeShap(tree, x, phi);
  return phi.map((v) => v / model.trees.length);
}

module.exports = { shapValues, baseValue };

// Plain-language groups: SHAP values add up, so related columns can be summed.
const GROUPS = [
  { key: "ratio", label: "Amount vs usual spending", cols: ["amount_ratio"] },
  { key: "amount", label: "Amount", cols: ["amount"] },
  { key: "usual", label: "Card's usual spending", cols: ["avg_spending"] },
  { key: "time", label: "Time of day", cols: ["hour", "is_night"] },
  { key: "count", label: "Payments in the last hour", cols: ["txn_count_1h"] },
  { key: "location", label: "Location", cols: ["new_location"] },
  { key: "type", label: "Payment type", cols: ["type_atm", "type_online", "type_pos"] },
];

function shown(key, txn, f) {
  const rs = (n) => "₹" + Math.round(n).toLocaleString("en-IN");
  const h = txn.hour, h12 = h % 12 === 0 ? 12 : h % 12;
  return {
    ratio: `${f.amount_ratio.toFixed(1)}×`,
    amount: rs(txn.amount),
    usual: rs(txn.avg_spending),
    time: `${h12} ${h < 12 ? "AM" : "PM"}${f.is_night ? ", late night" : ""}`,
    count: String(txn.txn_count_1h),
    location: txn.new_location ? "New" : "Usual",
    type: { online: "Online", pos: "Card machine", atm: "ATM" }[txn.txn_type],
  }[key];
}

// txn: validated payment, features: buildFeatures(txn), x: scaled(features)
function explain(txn, features, x) {
  const phi = shapValues(x);
  const byName = Object.fromEntries(model.features.map((n, i) => [n, phi[i]]));
  const parts = GROUPS.map((g) => ({
    key: g.key,
    label: g.label,
    value: shown(g.key, txn, features),
    effect: Math.round(g.cols.reduce((a, c) => a + (byName[c] || 0), 0) * 10000) / 10000,
  })).sort((a, b) => Math.abs(b.effect) - Math.abs(a.effect));
  return { base: Math.round(baseValue() * 10000) / 10000, parts };
}

module.exports.explain = explain;
module.exports.GROUPS = GROUPS;
