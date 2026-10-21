// Turns raw simulation state into commuter, corridor and city-level indicators.

import { BIN, N_BINS, FIRST_DEP_BIN, LAST_DEP_BIN, binLabel } from './demand.js';
import { CORRIDORS } from './network.js';
import { evalOption, OPTION_TYPES } from './simulator.js';

// Assumptions for environmental impact (documented in docs/IMPACT.md).
export const IMPACT_ASSUMPTIONS = {
  fuelLitresPerVehicleHourDelay: 0.42, // blended 2W/car idling + stop-go fuel burn
  co2KgPerLitre: 2.31, // petrol
  workingDaysPerYear: 250,
  valueOfTimeRsPerHour: 120,
};

export function summarize(net, res) {
  const { state, groups, demand } = res;
  const nc = demand.cohorts.length;
  const cohortTT = new Float64Array(nc);
  const cohortN = new Float64Array(nc);
  const binAgg = Array.from({ length: N_BINS }, () => ({ n: 0, tt: 0, nNp: 0, ttNp: 0, nP: 0, ttP: 0 }));
  const hubAgg = new Map();
  const tot = { n: 0, tt: 0, ff: 0, nNp: 0, ttNp: 0, nP: 0, ttP: 0, car: 0, pool: 0, metro: 0, shifted: 0, shiftAbs: 0, earlier: 0, later: 0 };
  for (const g of groups) {
    const c = demand.cohorts[g.ci];
    for (let i = 0; i < g.opts.length; i++) {
      const f = g.flow[i];
      if (f < 1e-6) continue;
      const o = g.opts[i];
      const { tt } = evalOption(o, state, false);
      const ff = o.type === OPTION_TYPES.METRO ? o.metroMin : o.route.reduce((s, lid) => s + net.links[lid].t0, 0);
      tot.n += f;
      tot.tt += f * tt;
      tot.ff += f * ff;
      cohortTT[g.ci] += f * tt;
      cohortN[g.ci] += f;
      const ba = binAgg[c.bin];
      ba.n += f;
      ba.tt += f * tt;
      if (g.participant) {
        tot.nP += f;
        tot.ttP += f * tt;
        ba.nP += f;
        ba.ttP += f * tt;
        if (o.shift !== 0) {
          tot.shifted += f;
          tot.shiftAbs += f * Math.abs(o.shift);
          if (o.shift < 0) tot.earlier += f;
          else tot.later += f;
        }
      } else {
        tot.nNp += f;
        tot.ttNp += f * tt;
        ba.nNp += f;
        ba.ttNp += f * tt;
      }
      if (o.type === OPTION_TYPES.METRO) tot.metro += f;
      else if (o.type === OPTION_TYPES.POOL) tot.pool += f;
      else tot.car += f;
      const h = hubAgg.get(c.d) || { n: 0, tt: 0 };
      h.n += f;
      h.tt += f * tt;
      hubAgg.set(c.d, h);
    }
  }
  for (let i = 0; i < nc; i++) cohortTT[i] = cohortN[i] ? cohortTT[i] / cohortN[i] : 0;

  // Link-level indicators (include background traffic: buses, goods, cabs).
  const L = net.links.length;
  let vehDelayHours = 0;
  const queueByBin = new Float64Array(N_BINS);
  const linkStats = [];
  for (let l = 0; l < L; l++) {
    const link = net.links[l];
    let delay = 0;
    let peakRatio = 0;
    let peakBin = 0;
    let peakVc = 0;
    let maxQ = 0;
    let firstBad = -1;
    let lastBad = -1;
    let jamBins = 0;
    for (let b = 0; b < N_BINS; b++) {
      const idx = l * N_BINS + b;
      const ratio = state.T[idx] / link.t0;
      delay += (state.A[idx] * (state.T[idx] - link.t0)) / 60;
      queueByBin[b] += state.Q[idx];
      const vc = state.A[idx] / state.cap[idx];
      if (ratio > peakRatio) {
        peakRatio = ratio;
        peakBin = b;
      }
      if (vc > peakVc) peakVc = vc;
      if (state.Q[idx] > maxQ) maxQ = state.Q[idx];
      if (ratio > 2) {
        if (firstBad < 0) firstBad = b;
        lastBad = b;
        jamBins++;
      }
    }
    vehDelayHours += delay;
    linkStats.push({ id: l, name: link.name, from: link.from, to: link.to, corridor: link.corridor, delayHours: delay, peakRatio, peakBin, peakVc, maxQ, badFrom: firstBad, badTo: lastBad, jamMin: jamBins * BIN });
  }
  const corridors = Object.entries(CORRIDORS).map(([key, label]) => {
    const ls = linkStats.filter((s) => s.corridor === key);
    const worst = ls.reduce((a, b) => (b.peakRatio > (a?.peakRatio ?? 0) ? b : a), null);
    return {
      key,
      label,
      delayHours: ls.reduce((s, x) => s + x.delayHours, 0),
      peakRatio: worst?.peakRatio ?? 1,
      peakBin: worst?.peakBin ?? 0,
      peakSpeed: worst ? net.links[worst.id].speed / worst.peakRatio : 0,
      jamMin: ls.reduce((m, x) => Math.max(m, x.jamMin), 0), // longest time any link runs at under half its free-flow speed
    };
  });
  const hotspots = [...linkStats].sort((a, b) => b.delayHours - a.delayHours).slice(0, 8);

  const byBin = [];
  for (let b = FIRST_DEP_BIN; b <= LAST_DEP_BIN; b++) {
    const x = binAgg[b];
    byBin.push({ bin: b, label: binLabel(b), n: x.n, avgTT: x.n ? x.tt / x.n : null, avgTTnp: x.nNp ? x.ttNp / x.nNp : null, avgTTp: x.nP ? x.ttP / x.nP : null });
  }
  const hubs = [...hubAgg.entries()].map(([id, h]) => ({ id, n: h.n, avgTT: h.tt / h.n }));
  const peak = byBin.filter((x) => x.bin >= 8 && x.bin <= 14); // 08:00-09:45 departures
  const peakN = peak.reduce((s, x) => s + x.n, 0);
  return {
    commuters: tot.n,
    avgTT: tot.tt / tot.n,
    avgFreeFlow: tot.ff / tot.n,
    avgTTnonParticipants: tot.nNp ? tot.ttNp / tot.nNp : null,
    avgTTparticipants: tot.nP ? tot.ttP / tot.nP : null,
    participants: tot.nP,
    peakAvgTT: peak.reduce((s, x) => s + (x.avgTT || 0) * x.n, 0) / (peakN || 1),
    personHours: tot.tt / 60,
    vehDelayHours,
    modes: { car: tot.car, pool: tot.pool, metro: tot.metro },
    shifted: tot.shifted,
    shiftedEarlier: tot.earlier,
    shiftedLater: tot.later,
    avgShiftMin: tot.shifted ? tot.shiftAbs / tot.shifted : 0,
    queueByBin: Array.from(queueByBin),
    byBin,
    corridors,
    hotspots,
    linkStats,
    hubs,
    cohortTT,
    gap: res.gap,
  };
}

/** Compares a scenario with its baseline (same demand, no / fewer participants). */
export function compare(base, scen, groupsScen) {
  const a = IMPACT_ASSUMPTIONS;
  // What participants experienced before (their cohorts' baseline average).
  let pN = 0;
  let pBase = 0;
  for (const g of groupsScen) {
    if (!g.participant) continue;
    pN += g.n;
    pBase += g.n * base.cohortTT[g.ci];
  }
  const npBaseAvg = (() => {
    let n = 0;
    let s = 0;
    for (const g of groupsScen) {
      if (g.participant) continue;
      n += g.n;
      s += g.n * base.cohortTT[g.ci];
    }
    return n ? s / n : base.avgTT;
  })();
  const personHoursSaved = base.personHours - scen.personHours;
  const vehHoursSaved = base.vehDelayHours - scen.vehDelayHours;
  const fuelL = vehHoursSaved * a.fuelLitresPerVehicleHourDelay;
  const co2TonnesYear = (fuelL * a.co2KgPerLitre * a.workingDaysPerYear) / 1000;
  return {
    personHoursSavedPerDay: personHoursSaved,
    minutesSavedPerCommuter: base.avgTT - scen.avgTT,
    avgTTBase: base.avgTT,
    avgTTScen: scen.avgTT,
    peakAvgTTBase: base.peakAvgTT,
    peakAvgTTScen: scen.peakAvgTT,
    participantsBeforeAvg: pN ? pBase / pN : null,
    participantsAfterAvg: scen.avgTTparticipants,
    nonParticipantsBeforeAvg: npBaseAvg,
    nonParticipantsAfterAvg: scen.avgTTnonParticipants,
    vehDelayHoursSaved: vehHoursSaved,
    fuelLitresSavedPerDay: fuelL,
    co2TonnesPerYear: co2TonnesYear,
    valueRsCrorePerYear: (personHoursSaved * a.valueOfTimeRsPerHour * a.workingDaysPerYear) / 1e7,
    delayReductionPct: (1 - scen.vehDelayHours / base.vehDelayHours) * 100,
  };
}

export const fmtMin = (m) => (m == null ? '–' : `${Math.round(m)} min`);
