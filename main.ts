// Undervisited Radar: rank the Roblox games most likely to pass 100,000
// visits within 30 days.
//
// Model: a ridge regression fitted on the 12 public practice snapshots
// predicts log1p(visits in the next 30 days) for each eligible game from
// 31 features of its snapshot record. The forecast is turned into a
// breakout probability with a normal residual whose spread depends on how
// much history the game has (short histories are far less certain), and
// games are ranked by that probability. A game whose daily visits jumped
// more than 2.5x in a single day is a spike that fades, never a breakout,
// so it is excluded. When the whole platform drifts down (median
// last-week / first-week visits <= 0.94) nothing breaks out that week and
// the answer is the empty list. Otherwise the list length is chosen to
// maximise the exact expected checker score, with the expected number of
// breakouts blended 50/50 between the model's own sum of probabilities and
// the week-kind prior (quiet 3, normal 6, viral 12).
//
// Reads each snapshot from $MAKEFUN_INPUT_DIR/<id>.in (default /input) and
// writes {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR/<id>.out (default
// /output). Deterministic, no network, no randomness.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// Ridge weights, feature means and scales, and the mean log-future,
// fitted on the 12 public practice snapshots (lam = 1.0).
const W = [
  0.054309, 0.048825, 0.064374, 0.061965, -0.191117, 0.44053, 0.881667,
  -0.35863, -0.366402, 0.828568, 0.054561, -0.096057, -0.043341, 0.144195,
  -0.408645, 0.358343, -0.190058, 0.289144, -0.839415, 0.073271, 0.13177,
  0.078198, 0.059176, -0.110485, -0.191117, 0.118345, 0.275975, -0.011446,
  0.37884, 0.497469, -0.162836,
];
const MU = [
  8.059432, 0.052467, 13.718151, 3.572775, 0.852258, 4.727516, 4.750243,
  4.767969, 0.177625, 0.010045, 0.217321, 0.047234, 0.382038, -3.295542,
  -3.114214, 0.142304, 0.00694, 7.052963, 0.575511, 0.036989, -2.640872,
  1.316215, 0.00508, 0.095484, 0.852258, 0.390983, 0.26196, 0.180559,
  0.010227, 3.893327, 0.007176,
];
const SD = [
  1.316321, 0.029847, 7.252476, 1.581743, 0.287697, 1.571009, 1.56017,
  1.549517, 0.657547, 0.049122, 0.50033, 0.604031, 0.441644, 1.59132,
  2.019018, 0.178069, 0.065436, 1.471542, 0.875328, 0.188735, 2.887725,
  4.772148, 0.018622, 0.293882, 0.287697, 0.250654, 0.249731, 1.247204,
  0.044371, 1.794081, 0.061894,
];
const YBAR = 8.00947;

// Residual spread of log-future by active-history length (days), from
// leave-one-case-out residuals on the practice snapshots.
const SIGMA_BINS = [
  [1, 2, 0.99057],
  [2, 3, 0.852989],
  [3, 5, 0.938882],
  [5, 8, 0.536575],
  [8, 11, 0.641258],
  [11, 15, 0.532828],
];
const SIGMA_DEFAULT = 0.604223;

const JUMP_EXCL = 2.5;
const GATE = 0.94;
const ALPHA = 0.5; // blend of model sumP with the week-kind prior mean
const RANK_W = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));

function mean(a) {
  let s = 0;
  for (const v of a) s += v;
  return s / a.length;
}

function stdPop(a) {
  if (a.length === 0) return 0;
  const m = mean(a);
  let s = 0;
  for (const v of a) s += (v - m) * (v - m);
  return Math.sqrt(s / a.length);
}

function median(a) {
  const s = [...a].sort((x, y) => x - y);
  const n = s.length;
  if (n === 0) return 1;
  return n % 2 === 1 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// Least-squares slope of log1p(y) against x = 0..m-1.
function logSlope(a) {
  const m = a.length;
  if (m <= 1) return 0;
  const ys = a.map((v) => Math.log1p(v));
  if (stdPop(ys) === 0) return 0;
  const xm = (m - 1) / 2;
  const ym = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < m; i++) {
    num += (i - xm) * (ys[i] - ym);
    den += (i - xm) * (i - xm);
  }
  return den === 0 ? 0 : num / den;
}

// Standard normal CDF via the error function (Abramowitz & Stegun 7.1.26,
// ~1.5e-7 accuracy): Phi(z) = 0.5 * (1 + erf(z / sqrt(2))).
function normCdf(z) {
  const ax = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erf = 1 - poly * Math.exp(-ax * ax);
  return z >= 0 ? 0.5 * (1 + erf) : 0.5 * (1 - erf);
}

function sigmaOf(m) {
  for (const [lo, hi, s] of SIGMA_BINS) {
    if (lo <= m && m < hi) return s;
  }
  return SIGMA_DEFAULT;
}

// The 31 features for one game record, plus its max single-day jump and
// active-history length. Daily-visit statistics use the ACTIVE history
// only (the last `age` days); zeros from before release are ignored.
function features(g) {
  const d = g.daily_visits.map(Number);
  const n = d.length;
  const visits = Number(g.visits);
  const fav = Number(g.favorites) / Math.max(visits, 1);
  const sess = Number(g.avg_session_min);
  const age = Number(g.days_since_release);
  const act = age >= 1 ? d.slice(-Math.min(age, n)) : d.slice(-1);
  const m = act.length;
  let nz = 0;
  for (const v of d) if (v !== 0) nz++;
  const last = act[act.length - 1];
  const l3 = mean(act.slice(-3));
  const l7 = mean(act.slice(-7));
  const half = Math.max(1, Math.floor(m / 2));
  const fhalf = mean(act.slice(0, half));
  const lhalf = m > 1 ? mean(act.slice(half)) : act[0];
  const slope = logSlope(act) * (m / (m + 8));
  const r7 = act.slice(-7);
  const slope7 = logSlope(r7) * (r7.length / (r7.length + 8));
  const ratios = [];
  for (let i = 1; i < m; i++) {
    if (act[i - 1] >= 20) ratios.push(act[i] / act[i - 1]);
  }
  let fracUp = 0;
  let sdLogR = 0;
  if (ratios.length > 0) {
    let up = 0;
    for (const r of ratios) if (r > 1) up++;
    fracUp = up / ratios.length;
    sdLogR = stdPop(ratios.map((r) => Math.log(r)));
  }
  const med5 = median(act.slice(-5));
  const spike = Math.max(...act.slice(-3)) / (med5 + 1);
  const maxJump = ratios.length > 0 ? Math.max(...ratios) : 1;
  const young = age <= 3 ? 1 : 0;
  const prev3 =
    m >= 6 ? mean(act.slice(m - 6, m - 3)) : mean(act.slice(0, Math.max(1, m - 3)));
  const accel = Math.log((l3 + 1) / (prev3 + 1));
  const cv = stdPop(act) / (mean(act) + 1);
  const needDay = Math.max((100000 - visits) / 30, 1);
  // Exponential projection of the next 30 days from the shrunk slope.
  const gRate = Math.exp(Math.max(-0.5, Math.min(0.5, slope))) - 1;
  let proj;
  if (Math.abs(gRate) < 1e-6) {
    proj = last * 30;
  } else {
    proj = (last * (Math.pow(1 + gRate, 30) - 1)) / gRate;
  }
  proj = Math.max(proj, 0);
  const actSum = act.reduce((a, b) => a + b, 0);
  const logAge = Math.log(age);
  return {
    x: [
      Math.log(Math.max(visits, 1)), // 0 level
      fav, // 1 favorites share
      Math.min(sess, 30), // 2 session, capped (30+ is bad)
      logAge, // 3 log age
      nz / Math.max(n, 1), // 4 history completeness (full window)
      Math.log1p(last), // 5 last-day level
      Math.log1p(l3), // 6 recent level
      Math.log1p(l7), // 7 week level
      Math.log((lhalf + 1) / (fhalf + 1)), // 8 half growth
      slope, // 9 shrunk log slope / day
      Math.log(spike), // 10 spike ratio
      accel, // 11 recent acceleration
      cv, // 12 volatility
      Math.log((l3 + 1) / needDay), // 13 recent rate vs required
      Math.log1p(proj) - Math.log1p(Math.max(100000 - visits, 1)), // 14 projection vs need
      last / (actSum + 1), // 15 last-day share
      slope7, // 16 recent-7d shrunk slope
      Math.log1p(actSum), // 17 active-history volume
      Math.log(maxJump), // 18 max single-day jump
      2 <= maxJump && maxJump <= 2.5 ? 1 : 0, // 19 strong-but-not-spike jump
      -((logAge - 3.2) * (logAge - 3.2)), // 20 age peak at ~25 days
      sess * young, // 21 session x young
      fav * young, // 22 favorites x young
      young, // 23 young indicator
      m / 14, // 24 active-history fraction
      fracUp, // 25 growth consistency
      sdLogR, // 26 log-ratio spread
      Math.max(0, sess - 30), // 27 extreme session excess
      slope * (m / 14), // 28 reliability-weighted slope
      Math.log1p(l3) * (m / 14), // 29 reliability-weighted level
      slope7 * (m / 14), // 30 reliability-weighted recent slope
    ],
    maxJump,
    m,
  };
}

// Median last-week / first-week drift across all games (week climate).
function weekDrift(games) {
  const ratios = [];
  for (const g of games) {
    const d = g.daily_visits.map(Number);
    const first = d.slice(0, 7);
    const last = d.slice(-7);
    const sFirst = first.reduce((a, b) => a + b, 0);
    const sLast = last.reduce((a, b) => a + b, 0);
    if (sFirst > 0 && sLast > 0) ratios.push(mean(last) / mean(first));
  }
  return ratios.length > 0 ? median(ratios) : 1;
}

function kindMid(drift) {
  if (drift <= GATE) return 0;
  if (drift < 1.0) return 3;
  if (drift < 1.05) return 6;
  return 12;
}

function rankSnapshot(snap) {
  const games = snap.games;
  const drift = weekDrift(games);
  if (drift <= GATE) return [];
  const scored = [];
  for (const g of games) {
    if (Number(g.visits) >= 25000) continue;
    const f = features(g);
    if (f.maxJump > JUMP_EXCL) continue;
    let mu = YBAR;
    for (let j = 0; j < 31; j++) mu += ((f.x[j] - MU[j]) / SD[j]) * W[j];
    const need = Math.log1p(Math.max(100000 - Number(g.visits), 1));
    const p = 1 - normCdf((need - mu) / sigmaOf(f.m));
    scored.push({ id: g.id, p });
  }
  if (scored.length === 0) return [];
  scored.sort((a, b) => b.p - a.p);
  const sumP = scored.reduce((s, r) => s + r.p, 0);
  const mEst = Math.max(1, Math.min(10, Math.round((1 - ALPHA) * sumP + ALPHA * kindMid(drift))));
  let bestK = 1;
  let bestVal = -1;
  const kMax = Math.min(10, scored.length);
  for (let k = 1; k <= kMax; k++) {
    let gain = 0;
    for (let i = 0; i < k; i++) gain += scored[i].p * RANK_W[i];
    let denom = 0;
    for (let i = 0; i < Math.max(k, mEst); i++) denom += RANK_W[i];
    const val = gain / denom;
    if (val > bestVal) {
      bestVal = val;
      bestK = k;
    }
  }
  return scored.slice(0, bestK).map((r) => r.id);
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  mkdirSync(outputDir, { recursive: true });
  const files = readdirSync(inputDir).filter((f) => f.endsWith(".in"));
  for (const file of files) {
    const id = file.slice(0, -3);
    const snap = JSON.parse(readFileSync(join(inputDir, file), "utf8"));
    const ranked = rankSnapshot(snap);
    writeFileSync(join(outputDir, `${id}.out`), JSON.stringify({ ranked }) + "\n");
  }
}

main();
