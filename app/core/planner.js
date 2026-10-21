// Commute Copilot planner: books one commuter into the coordinated plan.
// Scores every (departure time x route x mode) in the commuter's window by
// marginal social cost = own travel time + delay imposed on others + inconvenience.

import { BIN, N_BINS, LAST_DEP_BIN, clockOf } from './demand.js';
import { candidateRoutes, metroJourney, routeLabel } from './paths.js';
import { evalOption, MODEL, OPTION_TYPES } from './simulator.js';

const { CAR, POOL, METRO } = OPTION_TYPES;
const STEP = 5;
const routeCache = new Map();

function routesFor(net, o, d) {
  const k = `${o}>${d}`;
  if (!routeCache.has(k)) routeCache.set(k, candidateRoutes(net, o, d));
  return routeCache.get(k);
}

function closedLinesAt(settings, engine, bin) {
  const closed = new Set();
  for (const id of settings.disruptions || []) {
    const d = engine.lookup(id);
    if (d?.metroLines && bin >= d.fromBin && bin <= d.toBin) d.metroLines.forEach((x) => closed.add(x));
  }
  return closed;
}

export const toModelMin = (h, m = 0) => h * 60 + m - 6 * 60;

/**
 * req: { origin, destination, departAt?, arriveBy? (model minutes), flexMin?, metroOk?, poolOk?, lang? }
 * scenario: result of engine.run(settings)
 */
export function planTrip(engine, scenario, req) {
  const { net } = engine;
  const { state } = scenario.res;
  const settings = scenario.settings;
  const origin = req.origin;
  const dest = req.destination;
  if (!origin || !dest || origin === dest) return { error: 'need-two-places' };
  const routes = routesFor(net, origin, dest);
  if (!routes.length) return { error: 'no-route' };
  const flex = Math.max(0, Math.min(90, req.flexMin ?? 30));
  const maxDep = (LAST_DEP_BIN + 2) * BIN;

  const roadOption = (dep, ri, type) => {
    const o = { type, dep, route: routes[ri], w: type === POOL ? MODEL.poolVehicleWeight : 1, fixed: 0 };
    const { tt, ext } = evalOption(o, state, true);
    return { mode: type === POOL ? 'pool' : 'car', dep, ri, tt, ext, arr: dep + tt, route: routeLabel(net, routes[ri], req.lang || 'en') };
  };
  const fastestAt = (dep) => routes.map((_, ri) => roadOption(dep, ri, CAR)).reduce((a, b) => (b.tt < a.tt ? b : a));

  let usualDep;
  if (req.departAt != null) usualDep = req.departAt;
  else if (req.arriveBy != null) {
    usualDep = 0;
    for (let dep = Math.floor((req.arriveBy - 10) / STEP) * STEP; dep >= 0; dep -= STEP) {
      if (fastestAt(dep).arr <= req.arriveBy) {
        usualDep = dep;
        break;
      }
    }
  } else usualDep = toModelMin(8, 30);
  usualDep = Math.max(0, Math.min(maxDep, usualDep));
  const usual = fastestAt(usualDep);

  const mjBase = metroJourney(net, origin, dest, { includeFuture: settings.includeFuture });
  const lo = Math.max(0, usualDep - flex);
  const hi = Math.min(maxDep, usualDep + flex);
  const options = [];
  for (let dep = lo; dep <= hi; dep += STEP) {
    const shift = dep - usualDep;
    const shiftCost = shift < 0 ? -shift * MODEL.shiftCostEarly : shift * MODEL.shiftCostLate;
    routes.forEach((_, ri) => {
      const car = roadOption(dep, ri, CAR);
      options.push({ ...car, shift, cost: car.tt + car.ext + shiftCost });
      if (req.poolOk) {
        // Carpool: ~6 min pickup detour, plus a small coordination cost.
        const pool = roadOption(dep, ri, POOL);
        const tt = pool.tt + 6;
        options.push({ ...pool, shift, tt, arr: dep + tt, cost: tt + pool.ext + shiftCost + 2 });
      }
    });
    if (req.metroOk && mjBase) {
      const bin = Math.min(N_BINS - 1, Math.floor(dep / BIN));
      const closed = closedLinesAt(settings, engine, bin);
      if (!mjBase.lines.some((x) => closed.has(x))) {
        const load = state.metroLoad[bin] / MODEL.metroSpare;
        const crowd = MODEL.metroCrowdCost * load * load;
        options.push({ mode: 'metro', dep, shift, tt: mjBase.minutes, ext: 0, arr: dep + mjBase.minutes, legs: mjBase.legs, lines: mjBase.lines, crowd, cost: mjBase.minutes + crowd + shiftCost + MODEL.metroInertia * 0.5 });
      }
    }
  }
  // Arriving far too early is a cost too (schedule delay, Small 1982): 0.5 min per minute beyond a 10 min buffer.
  if (req.arriveBy != null) for (const o of options) o.cost += 0.5 * Math.max(0, req.arriveBy - o.arr - 10);
  const feasible = options.filter((o) => req.arriveBy == null || o.arr <= req.arriveBy + 2);
  const pool = feasible.length ? feasible : options;
  const recommended = pool.reduce((a, b) => (b.cost < a.cost ? b : a));
  const pickBest = (pred) => pool.filter(pred).reduce((a, b) => (!a || b.cost < a.cost ? b : a), null);
  const alternatives = [];
  const fastestForYou = pool.filter((o) => o.mode !== 'metro').reduce((a, b) => (b.tt < a.tt ? b : a), pool[0]);
  if (fastestForYou && fastestForYou !== recommended) alternatives.push({ ...fastestForYou, label: 'fastest' });
  if (recommended.mode !== 'metro') {
    // Only offer the metro when it is a realistic alternative to the usual drive.
    const m = pickBest((o) => o.mode === 'metro' && o.tt <= usual.tt + 15);
    if (m) alternatives.push({ ...m, label: 'metro' });
  }
  if (recommended.mode !== 'pool') {
    const p = pickBest((o) => o.mode === 'pool');
    if (p) alternatives.push({ ...p, label: 'pool' });
  }
  const othersSaved = Math.max(0, usual.ext - recommended.ext);
  const credits = Math.round(othersSaved / 4) + (recommended.mode === 'metro' ? 10 : recommended.mode === 'pool' ? 6 : 0);
  return {
    origin,
    destination: dest,
    flexMin: flex,
    arriveBy: req.arriveBy ?? null,
    usual: { ...usual, depClock: clockOf(usual.dep), arrClock: clockOf(usual.arr) },
    recommended: { ...recommended, depClock: clockOf(recommended.dep), arrClock: clockOf(recommended.arr) },
    alternatives: alternatives.slice(0, 3).map((a) => ({ ...a, depClock: clockOf(a.dep), arrClock: clockOf(a.arr) })),
    minutesSaved: usual.tt - recommended.tt,
    othersDelayAvoided: othersSaved,
    credits,
    meetsArriveBy: req.arriveBy == null || recommended.arr <= req.arriveBy + 2,
  };
}

/** Corridor / hub status at a given model minute. */
export function hubStatus(engine, scenario, nodeId, atMin = toModelMin(9, 0)) {
  const { net } = engine;
  const { state } = scenario.res;
  const bin = Math.max(0, Math.min(N_BINS - 1, Math.floor(atMin / BIN)));
  const links = net.links.filter((l) => l.from === nodeId || l.to === nodeId);
  const rows = links.map((l) => {
    const idx = l.id * N_BINS + bin;
    const ratio = state.T[idx] / l.t0;
    return { name: l.name, from: l.from, to: l.to, ratio, speed: l.speed / ratio, queue: state.Q[idx], vc: state.A[idx] / state.cap[idx] };
  });
  // Best nearby departure window: the bin with the lowest average delay ratio between 06:30 and 11:30.
  let bestBin = bin;
  let bestAvg = Infinity;
  for (let b = 2; b <= LAST_DEP_BIN; b++) {
    const avg = links.reduce((s, l) => s + state.T[l.id * N_BINS + b] / l.t0, 0) / links.length;
    if (avg < bestAvg - 0.05 && Math.abs(b - bin) <= 8) {
      bestAvg = avg;
      bestBin = b;
    }
  }
  const worst = rows.reduce((a, b) => (b.ratio > a.ratio ? b : a), rows[0]);
  const avgRatio = rows.reduce((s, r) => s + r.ratio, 0) / rows.length;
  return { node: nodeId, atClock: clockOf(bin * BIN), level: avgRatio > 3 ? 'severe' : avgRatio > 1.8 ? 'heavy' : avgRatio > 1.25 ? 'moderate' : 'free', avgRatio, worst, rows, bestClock: clockOf(bestBin * BIN), bestRatio: bestAvg };
}
