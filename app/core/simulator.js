// NammaFlow simulation engine.
//
// Quasi-dynamic traffic assignment on 15-minute time bins:
//  * Each road link is a point queue (vehicles above capacity wait and spill
//    into later bins) plus a BPR running-time curve for the uncongested part.
//  * Ordinary drivers ("navigation-app" behaviour) keep their habitual departure
//    time and pick the fastest route for themselves (user equilibrium).
//  * NammaFlow participants share a flexibility window. The orchestrator assigns
//    them a departure slot, route and mode using *marginal social cost*:
//    their own travel time + the delay their vehicle adds to everyone behind it.
//  * Both groups are solved together with the Method of Successive Averages.

import { BIN, N_BINS, LAST_DEP_BIN } from './demand.js';

export const MODEL = {
  alpha: 0.6, // BPR running-time multiplier at capacity
  beta: 4,
  iterations: 40,
  shiftCostEarly: 0.25, // generalised minutes per minute of leaving earlier
  shiftCostLate: 0.4, // ... per minute of leaving later
  metroInertia: 10, // reluctance to switch mode (minutes)
  poolInertia: 8, // pickup / coordination cost for carpools (minutes)
  poolVehicleWeight: 0.5, // two commuters share one vehicle
  metroSpare: 2600, // spare metro seats per 15 min for newly shifted riders
  metroCrowdCost: 12,
};

// Participant flexibility profiles (shares sum to 1).
export const PROFILES = [
  { id: 'flex30', share: 0.5, window: 2, metro: false, pool: false },
  { id: 'flex60metro', share: 0.25, window: 4, metro: true, pool: false },
  { id: 'flex30pool', share: 0.25, window: 2, metro: false, pool: true },
];

const CAR = 0;
const POOL = 1;
const METRO = 2;

/** Capacity per link-bin, after applying disruptions. */
function buildCapacity(net, disruptions = []) {
  const cap = new Float64Array(net.links.length * N_BINS);
  for (const l of net.links) {
    for (let b = 0; b < N_BINS; b++) cap[l.id * N_BINS + b] = (l.cap * BIN) / 60;
  }
  for (const d of disruptions) {
    for (const lid of d.linkIds || []) {
      for (let b = d.fromBin; b <= d.toBin && b < N_BINS; b++) cap[lid * N_BINS + b] *= d.factor;
    }
  }
  return cap;
}

function metroClosedAt(disruptions, bin) {
  const closed = new Set();
  for (const d of disruptions) {
    if (d.metroLines && bin >= d.fromBin && bin <= d.toBin) d.metroLines.forEach((x) => closed.add(x));
  }
  return closed;
}

/** Builds decision groups (who chooses what) and their options. */
function buildGroups(demand, settings) {
  const p = Math.max(0, Math.min(1, settings.participation || 0));
  const groups = [];
  const disruptions = settings.disruptions || [];
  demand.cohorts.forEach((c, ci) => {
    const baseDep = c.bin * BIN + BIN / 2;
    const npN = c.n * (1 - p);
    if (npN > 1e-6) {
      const opts = c.od.routes.map((r, ri) => ({ type: CAR, dep: baseDep, shift: 0, route: r, ri, w: 1, fixed: 0 }));
      groups.push({ ci, participant: false, profile: null, n: npN, opts });
    }
    if (p <= 0) return;
    for (const prof of PROFILES) {
      const n = c.n * p * prof.share;
      if (n < 1e-6) continue;
      const opts = [];
      for (let s = -prof.window; s <= prof.window; s++) {
        const bin = c.bin + s;
        if (bin < 0 || bin > LAST_DEP_BIN + prof.window) continue;
        const dep = bin * BIN + BIN / 2;
        const shiftMin = s * BIN;
        const fixed = s < 0 ? -shiftMin * MODEL.shiftCostEarly : shiftMin * MODEL.shiftCostLate;
        c.od.routes.forEach((r, ri) => {
          opts.push({ type: CAR, dep, shift: shiftMin, route: r, ri, w: 1, fixed });
          if (prof.pool) opts.push({ type: POOL, dep, shift: shiftMin, route: r, ri, w: MODEL.poolVehicleWeight, fixed: fixed + MODEL.poolInertia });
        });
        if (prof.metro) {
          const mj = settings.includeFuture ? c.od.metroFuture : c.od.metro;
          if (mj) {
            const closed = metroClosedAt(disruptions, bin);
            if (!mj.lines.some((x) => closed.has(x))) {
              opts.push({ type: METRO, dep, shift: shiftMin, route: null, ri: -1, w: 0, fixed: fixed + MODEL.metroInertia, metroMin: mj.minutes, bin });
            }
          }
        }
      }
      // Habitual choice first (no shift, fastest free-flow route, car)
      opts.sort((a, b) => (a.shift === 0 && a.type === CAR && a.ri === 0 ? -1 : 0) - (b.shift === 0 && b.type === CAR && b.ri === 0 ? -1 : 0));
      groups.push({ ci, participant: true, profile: prof.id, n, opts });
    }
  });
  for (const g of groups) {
    g.flow = new Float64Array(g.opts.length);
    g.flow[0] = g.n;
  }
  return groups;
}

/** Loads all flows on the network and updates link times, queues and externalities. */
function loadNetwork(net, state, groups) {
  const { A, T, Q, EXT, cap, background, metroLoad } = state;
  const L = net.links.length;
  for (let l = 0; l < L; l++) for (let b = 0; b < N_BINS; b++) A[l * N_BINS + b] = background[l][b];
  metroLoad.fill(0);
  const Tprev = state.Tprev;
  Tprev.set(T);
  for (const g of groups) {
    const opts = g.opts;
    for (let i = 0; i < opts.length; i++) {
      const f = g.flow[i];
      if (f < 1e-9) continue;
      const o = opts[i];
      if (o.type === METRO) {
        metroLoad[o.bin] += f;
        continue;
      }
      let t = o.dep;
      const r = o.route;
      for (let k = 0; k < r.length; k++) {
        const b = Math.min(N_BINS - 1, (t / BIN) | 0);
        const idx = r[k] * N_BINS + b;
        A[idx] += f * o.w;
        t += Tprev[idx];
      }
    }
  }
  const { alpha, beta } = MODEL;
  const D = state.D;
  for (let l = 0; l < L; l++) {
    const t0 = net.links[l].t0;
    let qPrev = 0;
    for (let b = 0; b < N_BINS; b++) {
      const idx = l * N_BINS + b;
      const C = cap[idx];
      const a = A[idx];
      const q = Math.max(0, qPrev + a - C);
      const x = Math.min(a / C, 1);
      const xb = x ** beta;
      const wait = ((qPrev + q) / 2) / (C / BIN);
      T[idx] = t0 * (1 + alpha * xb) + wait;
      EXT[idx] = t0 * alpha * beta * xb; // running-time externality
      Q[idx] = q;
      qPrev = q;
    }
    // Queue externality: one more vehicle in a standing queue delays everyone
    // who joins that queue until it clears.
    let next = 0;
    for (let b = N_BINS - 1; b >= 0; b--) {
      const idx = l * N_BINS + b;
      if (Q[idx] > 0) {
        const own = (A[idx] * BIN) / cap[idx];
        D[idx] = own + next;
        EXT[idx] += own / 2 + next;
      } else D[idx] = 0;
      next = D[idx];
    }
  }
}

function evalOption(o, state, participant) {
  if (o.type === METRO) {
    const load = state.metroLoad[o.bin] / MODEL.metroSpare;
    const crowd = MODEL.metroCrowdCost * load * load;
    return { tt: o.metroMin, cost: o.metroMin + crowd + o.fixed, ext: 0 };
  }
  const { T, EXT } = state;
  let t = o.dep;
  let ext = 0;
  const r = o.route;
  for (let k = 0; k < r.length; k++) {
    const b = Math.min(N_BINS - 1, (t / BIN) | 0);
    const idx = r[k] * N_BINS + b;
    t += T[idx];
    ext += EXT[idx];
  }
  const tt = t - o.dep;
  ext *= o.w;
  return { tt, ext, cost: tt + o.fixed + (participant ? ext : 0) };
}

export function newState(net, demand, settings = {}) {
  const size = net.links.length * N_BINS;
  const T = new Float64Array(size);
  for (const l of net.links) for (let b = 0; b < N_BINS; b++) T[l.id * N_BINS + b] = l.t0;
  return {
    A: new Float64Array(size),
    T,
    Tprev: new Float64Array(size),
    Q: new Float64Array(size),
    EXT: new Float64Array(size),
    D: new Float64Array(size),
    cap: buildCapacity(net, settings.disruptions),
    background: demand.background,
    metroLoad: new Float64Array(N_BINS),
  };
}

/**
 * Runs one scenario to equilibrium.
 * settings: { participation: 0..1, disruptions: [...resolved], includeFuture: bool, iterations }
 */
export function simulate(net, demand, settings = {}) {
  const iterations = settings.iterations ?? MODEL.iterations;
  const groups = buildGroups(demand, settings);
  const state = newState(net, demand, settings);
  let gap = 1;
  for (let k = 1; k <= iterations; k++) {
    loadNetwork(net, state, groups);
    const step = 1 / (k + 1);
    let totalCost = 0;
    let bestCost = 0;
    for (const g of groups) {
      let best = 0;
      let bestC = Infinity;
      const costs = g.costs || (g.costs = new Float64Array(g.opts.length));
      for (let i = 0; i < g.opts.length; i++) {
        const c = evalOption(g.opts[i], state, g.participant).cost;
        costs[i] = c;
        if (c < bestC) {
          bestC = c;
          best = i;
        }
      }
      for (let i = 0; i < g.opts.length; i++) totalCost += g.flow[i] * costs[i];
      bestCost += g.n * bestC;
      for (let i = 0; i < g.opts.length; i++) {
        const target = i === best ? g.n : 0;
        g.flow[i] += (target - g.flow[i]) * step;
      }
    }
    gap = totalCost > 0 ? (totalCost - bestCost) / totalCost : 0;
  }
  loadNetwork(net, state, groups);
  loadNetwork(net, state, groups); // settle times on final flows
  return { settings, state, groups, gap, demand };
}

export const OPTION_TYPES = { CAR, POOL, METRO };
export { evalOption };
