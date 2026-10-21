// Synthetic but calibrated morning-peak demand for Bengaluru's commute corridors.
// Gravity model (homes -> jobs) + work-start-time mixture -> 15-minute departure cohorts.

import { candidateRoutes, metroJourney } from './paths.js';

export const DAY_START = 6 * 60; // 06:00, model clock zero
export const BIN = 15; // minutes per time bin
export const N_BINS = 36; // 06:00 - 15:00 (loading horizon)
export const FIRST_DEP_BIN = 2; // 06:30
export const LAST_DEP_BIN = 22; // 11:30

// Destinations where tech-park style work-start times apply.
const TECH_HUBS = new Set(['manyata', 'whitefield', 'bellandur', 'ecity', 'sarjapur', 'marathahalli', 'krpuram']);

export const DEFAULT_DEMAND = {
  totalCommuters: 160000, // modelled peak-period vehicle trips on the corridor skeleton
  distanceDecayMin: 38, // gravity decay (minutes of free-flow time)
  minOdShare: 0.0015,
  backgroundShare: 0.22, // buses, goods, cabs and through-traffic as share of capacity
};

const fmt = (m) => `${String(Math.floor(m / 60)).padStart(2, '0')}:${String(Math.round(m % 60)).padStart(2, '0')}`;
export const clockOf = (modelMin) => fmt(DAY_START + modelMin);
export const binStart = (b) => b * BIN;
export const binLabel = (b) => clockOf(binStart(b));

function normCdf(x) {
  // Abramowitz-Stegun approximation
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989423 * Math.exp((-x * x) / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return x > 0 ? 1 - p : p;
}

/** Share of work-start times (minutes of day) falling in [a, b). */
function startTimeMass(isTech, a, b) {
  const mix = isTech
    ? [[540, 25, 0.33], [570, 25, 0.37], [600, 25, 0.22], [480, 20, 0.08]]
    : [[570, 30, 0.45], [600, 30, 0.4], [480, 20, 0.15]];
  return mix.reduce((s, [mu, sd, w]) => s + w * (normCdf((b - mu) / sd) - normCdf((a - mu) / sd)), 0);
}

/** Free-flow minutes of a route. */
const routeT0 = (net, r) => r.reduce((s, lid) => s + net.links[lid].t0, 0);

export function buildDemand(net, options = {}) {
  const cfg = { ...DEFAULT_DEMAND, ...options };
  const ods = [];
  // Gravity weights
  const origins = net.nodes.filter((n) => n.res > 0);
  const totalRes = origins.reduce((s, n) => s + n.res, 0);
  for (const o of origins) {
    const cands = [];
    for (const d of net.nodes) {
      if (d.id === o.id || d.emp <= 0) continue;
      const routes = candidateRoutes(net, o.id, d.id);
      if (!routes.length) continue;
      const t0 = routeT0(net, routes[0]);
      cands.push({ d, routes, t0, w: d.emp * Math.exp(-t0 / cfg.distanceDecayMin) });
    }
    const sumW = cands.reduce((s, c) => s + c.w, 0);
    for (const c of cands) {
      const share = (o.res / totalRes) * (c.w / sumW);
      ods.push({ o: o.id, d: c.d.id, routes: c.routes, t0: c.t0, share });
    }
  }
  const kept = ods.filter((x) => x.share >= cfg.minOdShare);
  const keptShare = kept.reduce((s, x) => s + x.share, 0);
  const cohorts = [];
  for (const od of kept) {
    od.trips = (cfg.totalCommuters * od.share) / keptShare;
    od.metro = metroJourney(net, od.o, od.d);
    od.metroFuture = metroJourney(net, od.o, od.d, { includeFuture: true });
    const isTech = TECH_HUBS.has(od.d);
    // People leave early enough to absorb the congestion they expect.
    const habitual = od.t0 * 2.1 + 6;
    for (let b = FIRST_DEP_BIN; b <= LAST_DEP_BIN; b++) {
      const depA = DAY_START + binStart(b);
      const mass = startTimeMass(isTech, depA + habitual, depA + BIN + habitual);
      const n = od.trips * mass;
      if (n >= cfg.totalCommuters * 1.25e-5) cohorts.push({ od, o: od.o, d: od.d, bin: b, n });
    }
  }
  // Re-scale so dropped tails don't lose commuters.
  const sumN = cohorts.reduce((s, c) => s + c.n, 0);
  if (sumN > 0) for (const c of cohorts) c.n *= cfg.totalCommuters / sumN;

  // Background traffic per link-bin (vehicles per bin).
  const background = net.links.map((l) => {
    const arr = new Float64Array(N_BINS);
    for (let b = 0; b < N_BINS; b++) {
      const mid = binStart(b) + BIN / 2;
      const shape = 0.75 + 0.35 * Math.exp(-(((mid - 195) / 80) ** 2) / 2);
      arr[b] = cfg.backgroundShare * (l.cap * BIN) / 60 * shape;
    }
    return arr;
  });
  return { ods: kept, cohorts, background, config: cfg };
}

/**
 * Employer / policy what-if: stagger work start at selected hubs.
 * earlyPct move ~1h earlier, latePct ~1h later, wfhPct stay home.
 */
export function applyStagger(demand, { hubs = [], earlyPct = 0, latePct = 0, wfhPct = 0, shiftBins = 4 } = {}) {
  if (!hubs.length || (!earlyPct && !latePct && !wfhPct)) return demand;
  const hubSet = new Set(hubs);
  const cohorts = [];
  for (const c of demand.cohorts) {
    if (!hubSet.has(c.d)) {
      cohorts.push(c);
      continue;
    }
    const stay = 1 - earlyPct - latePct - wfhPct;
    if (stay > 0) cohorts.push({ ...c, n: c.n * stay });
    if (earlyPct > 0) cohorts.push({ ...c, bin: Math.max(0, c.bin - shiftBins), n: c.n * earlyPct, staggered: 'early' });
    if (latePct > 0) cohorts.push({ ...c, bin: Math.min(LAST_DEP_BIN + shiftBins, c.bin + shiftBins), n: c.n * latePct, staggered: 'late' });
  }
  return { ...demand, cohorts };
}
