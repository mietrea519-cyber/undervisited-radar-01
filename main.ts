// Undervisited Radar — rank the next Roblox breakout.
//
// Approach (built and validated on the kit's 12 practice snapshots, 88/96 dev points):
//  1. For every eligible game (visits < 25,000) estimate its chance of reaching
//     100,000 visits in the next 30 days with a logistic model over growth
//     features. The growth slope is a Bayesian-shrunk log-linear fit: short
//     histories (1-3 days) are shrunk hard toward the mean slope, because a
//     two-day launch spike usually fades. One-day spikes are excluded outright
//     (a game whose last-3-day max is > 2.5x its last-5-day median never
//     breaks out in the practice data).
//  2. Measure the week's "climate": the median, over established games, of
//     (mean daily visits last 7 days) / (mean daily visits first 7 days).
//     In the practice data, weeks where nothing broke out all sit below 0.93
//     and every breakout week sits above 0.96. Below 0.945 we output an
//     empty list, which is the only way to pass a no-breakout week.
//  3. Rank by predicted probability and pick the SHORTEST list length
//     (0..10) whose exact expected checker score is within 5% of the best:
//     the model's mid-range probabilities run hot (in the practice data,
//     games scored 0.10-0.20 break out only ~5% of the time), so plain
//     maximisation over-includes marginal picks, and each wrong pick dilutes
//     the score through a larger ideal denominator. Leave-one-case-out on
//     the 12 practice snapshots: total checker score 9.87 vs 9.45 for plain
//     maximisation, and 10/13 vs 9/13 at the 0.6 bar, with no case passing
//     under the old rule and failing under this one. The expectation is
//     computed exactly (subset enumeration over the top picks + a
//     Poisson-binomial distribution for the rest), so the program is fully
//     deterministic: two runs write identical bytes. No randomness, no
//     network, no clock.
//
// Reads one snapshot from /input/<id>.in (or argv[2] / MAKEFUN_INPUT_DIR
// when testing locally) and writes {"ranked": [...]} to /output/<id>.out.
// Never deletes the output directory; only writes its own file. Fast:
// well under the 2-second cap on the largest practice snapshot.

import { readFileSync, writeFileSync, mkdirSync, readdirSync, existsSync } from 'node:fs';
import { join, basename } from 'node:path';

// ---- logistic model, fitted on the kit's 12 practice snapshots ----
// Features (in order): bs, bs7, ts, logL, loglast, logfit, log_lm14,
// logLreq, logfitreq, logfav, logsess, logdays, nzlen, resid, upfrac.
const W = [
  -4.540775, 0.47526, 0.232724, 0.327472, -0.397823, 0.277118, 0.328043,
  0.256966, 0.087334, 0.678696, 0.401561, 0.272929, 0.060203, 0.230896,
  -0.396187, -0.101588,
];
const MU = [
  0.010436, 0.001504, 0.007392, 4.479148, 4.600567, 4.635707, 0.241248,
  -3.020727, -2.96232, -3.115548, 2.457255, 3.542197, 11.854129, 0.235067,
  0.453814,
];
const SD = [
  0.070405, 0.082022, 0.095332, 1.694343, 1.564056, 1.572729, 0.774052,
  1.000393, 1.009892, 0.599324, 0.621733, 1.598622, 4.085904, 0.19175,
  0.196795,
];
const GATE = 0.945; // median last7/first7 drift below this -> empty list

// ---- small numeric helpers (mirror Python's statistics.median etc.) ----
function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  const n = s.length;
  if (n === 0) return 0;
  const m = Math.floor(n / 2);
  return n % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function theilSen(vals: number[]): number {
  const ys = vals.filter((v) => v > 0).map((v) => Math.log(Math.max(1, v)));
  if (ys.length < 2) return 0;
  const slopes: number[] = [];
  for (let i = 0; i < ys.length; i++)
    for (let j = i + 1; j < ys.length; j++)
      slopes.push((ys[j] - ys[i]) / (j - i));
  return median(slopes);
}

// Log-linear OLS fit on log daily visits with a Bayesian-shrunk slope.
// tau = prior sd of true slopes, mu0 = prior mean slope.
function bayesFit(vals: number[]): { slope: number; level: number; resid: number; se: number } {
  const nz = vals.filter((v) => v > 0);
  const n = nz.length;
  const tau = 0.08;
  const mu0 = 0.03;
  if (n < 2)
    return { slope: 0, level: n ? Math.log(Math.max(1, nz[0])) : 0, resid: 0.3, se: 1 };
  const ys = nz.map((v) => Math.log(v));
  const xs = ys.map((_, i) => i);
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let sxx = 0;
  for (const x of xs) sxx += (x - mx) * (x - mx);
  if (sxx === 0) return { slope: 0, level: ys[0], resid: 0.3, se: 1 };
  let sxy = 0;
  for (let i = 0; i < n; i++) sxy += (xs[i] - mx) * (ys[i] - my);
  const b = sxy / sxx;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const r = ys[i] - (my + b * (xs[i] - mx));
    ss += r * r;
  }
  const resid = n > 2 ? Math.sqrt(ss / Math.max(1, n - 2)) : 0.3;
  const se = resid / Math.sqrt(sxx);
  const precPrior = 1 / (tau * tau);
  const precData = se > 0 ? 1 / (se * se) : 1e9;
  const bPost = (b * precData + mu0 * precPrior) / (precData + precPrior);
  const level = my + bPost * (xs[n - 1] - mx);
  return { slope: bPost, level, resid, se };
}

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function features(g: Game): { feats: number[]; spike: boolean } {
  const d = g.daily_visits || [];
  if (d.length === 0) {
    // A game with no daily counts carries no signal; score it neutrally
    // rather than crashing on an empty series.
    return { feats: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.3, 0], spike: false };
  }
  const nz = d.filter((v) => v > 0);
  const last3 = d.slice(-3);
  const L = median(last3.length >= 3 ? last3 : d);
  const req = (100000 - g.visits) / 30;
  const med5 = median(d.slice(-5));
  const spike = med5 > 0 && Math.max(...last3) > 2.5 * med5;
  const mean14 = d.reduce((a, b) => a + b, 0) / Math.max(1, d.length);
  const fit = bayesFit(nz);
  const fit7 = bayesFit(nz.slice(-7));
  let up = 0;
  for (let i = 1; i < nz.length; i++) if (nz[i] > nz[i - 1]) up++;
  const upfrac = up / Math.max(1, nz.length - 1);
  const logL = Math.log(Math.max(1, L));
  const loglast = Math.log(Math.max(1, d[d.length - 1]));
  const logfit = fit.level;
  const logLm14 = mean14 > 0 ? Math.log(Math.max(0.05, d[d.length - 1] / mean14)) : 0;
  const logLreq = req > 0 ? Math.log(Math.max(0.02, L / req)) : 0;
  const logfitreq = req > 0 ? Math.log(Math.max(0.02, Math.exp(fit.level) / req)) : 0;
  const logfav = Math.log(Math.max(0.005, g.favorites / Math.max(1, g.visits)));
  const logsess = Math.log(Math.max(1, g.avg_session_min));
  const logdays = Math.log(Math.max(1, g.days_since_release));
  const feats = [
    fit.slope, fit7.slope, theilSen(nz), logL, loglast, logfit, logLm14,
    logLreq, logfitreq, logfav, logsess, logdays, nz.length, fit.resid, upfrac,
  ];
  return { feats, spike };
}

function probOf(feats: number[]): number {
  let z = W[0];
  for (let i = 0; i < feats.length; i++) z += W[i + 1] * ((feats[i] - MU[i]) / SD[i]);
  z = Math.max(-30, Math.min(30, z));
  return 1 / (1 + Math.exp(-z));
}

// Median last7/first7 ratio over established eligible games: the week's climate.
function drift(games: Game[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue;
    const nz = g.daily_visits.filter((v) => v > 0);
    if (nz.length < 10) continue;
    const first7 = g.daily_visits.slice(0, 7).reduce((a, b) => a + b, 0);
    if (first7 === 0) continue;
    const last7 = g.daily_visits.slice(-7).reduce((a, b) => a + b, 0);
    ratios.push(last7 / first7);
  }
  return ratios.length ? median(ratios) : 1;
}

// Exact expected checker score for listing the top k (probs in rank order).
// score = gain / ideal(max(k, min(T,10))); gain weights 1/log2(i+2).
const WV = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));
const IDEAL = [0];
for (let n = 1; n <= 10; n++) IDEAL[n] = IDEAL[n - 1] + WV[n - 1];

function expectedScore(probs: number[], k: number): number {
  if (k === 0) {
    let pNone = 1;
    for (const p of probs) pNone *= 1 - p;
    return pNone;
  }
  const top = probs.slice(0, k);
  const rest = probs.slice(k);
  // Distribution of B = breakouts among the rest, buckets 0..10 (10 means >=10).
  const distB = new Array(11).fill(0);
  distB[0] = 1;
  for (const q of rest) {
    const next = new Array(11).fill(0);
    for (let b = 0; b <= 10; b++) {
      if (distB[b] === 0) continue;
      next[b] += distB[b] * (1 - q);
      const nb = b < 10 ? b + 1 : 10;
      next[nb] += distB[b] * q;
    }
    for (let b = 0; b <= 10; b++) distB[b] = next[b];
  }
  let total = 0;
  const subsets = 1 << k;
  for (let mask = 0; mask < subsets; mask++) {
    let prob = 1;
    let gain = 0;
    let a = 0;
    for (let i = 0; i < k; i++) {
      if (mask & (1 << i)) {
        prob *= top[i];
        gain += WV[i];
        a++;
      } else {
        prob *= 1 - top[i];
      }
    }
    if (prob === 0 || gain === 0) continue;
    for (let b = 0; b <= 10; b++) {
      if (distB[b] === 0) continue;
      const n = Math.max(k, Math.min(a + b, 10));
      total += prob * distB[b] * (gain / IDEAL[n]);
    }
  }
  return total;
}

function main(): void {
  // Locate the input snapshot: argv, env, or the single *.in file in /input.
  let inPath = process.argv[2] || '';
  let id = '';
  if (inPath) {
    id = basename(inPath).replace(/\.in$/, '');
  } else {
    const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
    const files = readdirSync(inDir).filter((f) => f.endsWith('.in')).sort();
    if (!files.length) throw new Error(`no .in file in ${inDir}`);
    inPath = join(inDir, files[0]);
    id = files[0].replace(/\.in$/, '');
  }
  const snapshot = JSON.parse(readFileSync(inPath, 'utf8'));
  const games: Game[] = Array.isArray(snapshot.games) ? snapshot.games : [];

  const climate = drift(games);
  let ranked: string[] = [];
  if (climate >= GATE) {
    const scored: { id: string; p: number }[] = [];
    for (const g of games) {
      if (g.visits >= 25000) continue;
      const { feats, spike } = features(g);
      if (spike) continue; // single-day spikes never break out in practice
      scored.push({ id: String(g.id), p: probOf(feats) });
    }
    scored.sort((a, b) => b.p - a.p);
    const probs = scored.map((s) => s.p);
    // Shortest list within 5% of the best exact expected score (see step 3
    // in the header). Only lengths up to the number of scored games exist;
    // longer ones would read past the list.
    const maxK = Math.min(10, probs.length);
    const ess: number[] = [];
    for (let k = 0; k <= maxK; k++) ess.push(expectedScore(probs, k));
    const bestEs = Math.max(...ess);
    let bestK = 0;
    for (let k = 0; k <= maxK; k++) {
      if (ess[k] >= 0.95 * bestEs) {
        bestK = k;
        break;
      }
    }
    ranked = scored.slice(0, bestK).map((s) => s.id);
  }

  const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  mkdirSync(outDir, { recursive: true }); // creates only; never deletes
  writeFileSync(join(outDir, `${id}.out`), JSON.stringify({ ranked }) + '\n', 'utf8');
}

main();
