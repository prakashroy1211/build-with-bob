// High-level engine: one shared network + demand, cached scenario runs.

import { buildNetwork } from './network.js';
import { buildDemand, applyStagger } from './demand.js';
import { simulate } from './simulator.js';
import { summarize, compare } from './metrics.js';
import { DISRUPTIONS, resolveDisruptions } from './disruptions.js';

export const DEFAULT_SETTINGS = {
  participation: 0.15,
  disruptions: [],
  includeFuture: false,
  stagger: null, // { hubs: ['manyata'], earlyPct, latePct, wfhPct }
};

export function createEngine({ demandOptions, cacheSize = 24 } = {}) {
  const net = buildNetwork();
  const demand = buildDemand(net, demandOptions);
  const incidents = new Map(); // approved ad-hoc incidents by id
  const cache = new Map();

  const lookup = (id) => DISRUPTIONS.find((d) => d.id === id) || incidents.get(id);

  function normalize(s = {}) {
    const st = s.stagger && s.stagger.hubs?.length ? s.stagger : null;
    return {
      participation: Math.round(Math.max(0, Math.min(0.6, s.participation ?? DEFAULT_SETTINGS.participation)) * 100) / 100,
      disruptions: [...new Set(s.disruptions || [])].filter(lookup).sort(),
      includeFuture: !!s.includeFuture,
      stagger: st && {
        hubs: [...st.hubs].sort(),
        earlyPct: +(st.earlyPct || 0).toFixed(2),
        latePct: +(st.latePct || 0).toFixed(2),
        wfhPct: +(st.wfhPct || 0).toFixed(2),
      },
    };
  }

  function run(settings) {
    const s = normalize(settings);
    const key = JSON.stringify(s);
    if (cache.has(key)) {
      const hit = cache.get(key);
      cache.delete(key);
      cache.set(key, hit);
      return hit;
    }
    const d = s.stagger ? applyStagger(demand, s.stagger) : demand;
    const resolved = resolveDisruptions(net, s.disruptions.map(lookup));
    const res = simulate(net, d, { participation: s.participation, disruptions: resolved, includeFuture: s.includeFuture });
    const out = { settings: s, res, summary: summarize(net, res) };
    cache.set(key, out);
    if (cache.size > cacheSize) cache.delete(cache.keys().next().value);
    return out;
  }

  /** Scenario vs the same conditions without NammaFlow participants. */
  function compareRun(settings) {
    const s = normalize(settings);
    const scen = run(s);
    const base = run({ ...s, participation: 0 });
    return { base, scen, cmp: compare(base.summary, scen.summary, scen.res.groups) };
  }

  function addIncident(incident) {
    incidents.set(incident.id, incident);
    return incident.id;
  }

  return { net, demand, run, compareRun, normalize, addIncident, incidents, lookup };
}
