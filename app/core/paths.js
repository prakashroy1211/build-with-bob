// Route candidates (road) and metro journeys.

/** Dijkstra over directed links with a per-link cost function. Returns link ids. */
export function shortestPath(net, origin, dest, cost) {
  const dist = new Map([[origin, 0]]);
  const prev = new Map();
  const done = new Set();
  const queue = [[0, origin]];
  while (queue.length) {
    queue.sort((a, b) => a[0] - b[0]);
    const [d, u] = queue.shift();
    if (done.has(u)) continue;
    done.add(u);
    if (u === dest) break;
    for (const lid of net.out.get(u)) {
      const l = net.links[lid];
      const nd = d + cost(l);
      if (nd < (dist.get(l.to) ?? Infinity)) {
        dist.set(l.to, nd);
        prev.set(l.to, lid);
        queue.push([nd, l.to]);
      }
    }
  }
  if (!prev.has(dest) && origin !== dest) return null;
  const path = [];
  let cur = dest;
  while (cur !== origin) {
    const lid = prev.get(cur);
    path.unshift(lid);
    cur = net.links[lid].from;
  }
  return path;
}

const pathTime = (net, p) => p.reduce((s, lid) => s + net.links[lid].t0, 0);

/**
 * Up to k distinct, reasonable routes between two hubs (link-penalty method).
 * Routes slower than `maxRatio` x the fastest free-flow route are dropped.
 */
export function candidateRoutes(net, origin, dest, k = 3, maxRatio = 1.6) {
  const penalty = new Map();
  const routes = [];
  const seen = new Set();
  const best = shortestPath(net, origin, dest, (l) => l.t0);
  if (!best) return [];
  const bestT = pathTime(net, best);
  for (let i = 0; i < k * 3 && routes.length < k; i++) {
    const p = shortestPath(net, origin, dest, (l) => l.t0 * (penalty.get(l.name) ?? 1));
    if (!p) break;
    const key = p.join('-');
    if (!seen.has(key)) {
      seen.add(key);
      if (pathTime(net, p) <= bestT * maxRatio) routes.push(p);
    }
    for (const lid of p) {
      const name = net.links[lid].name;
      penalty.set(name, (penalty.get(name) ?? 1) * 1.6);
    }
  }
  return routes;
}

export function routeLabel(net, route, lang = 'en') {
  // "Koramangala · MG Road / CBD · Hebbal" (intermediate hubs, localised)
  const vias = route.slice(0, -1).map((lid) => net.links[lid].to);
  if (!vias.length) return { en: 'direct', kn: 'ನೇರ ಮಾರ್ಗ', hi: 'सीधा रास्ता' }[lang] || 'direct';
  const names = vias.map((id) => {
    const n = net.nodes.find((x) => x.id === id);
    return (n && (n[lang] || n.en)) || id;
  });
  return names.join(' · ');
}

/**
 * Fastest metro journey between two hubs: access + wait + ride + transfers + egress.
 * `closed` is a Set of line ids that are unavailable (disruption).
 * Returns null when either end has no metro access.
 */
export function metroJourney(net, origin, dest, { includeFuture = false, closed = new Set() } = {}) {
  const lines = net.metroLines.filter((l) => (includeFuture || !l.future) && !closed.has(l.id));
  const served = new Set(lines.flatMap((l) => l.stops));
  const acc = (net.metroAccess[origin] || []).filter(([s]) => served.has(s));
  const egr = (net.metroAccess[dest] || []).filter(([s]) => served.has(s));
  if (!acc.length || !egr.length) return null;
  // State = station@line. Edges: ride along line, transfer (6 min) between lines at same station.
  const TRANSFER = 6;
  const key = (s, line) => `${s}@${line}`;
  const dist = new Map();
  const prev = new Map();
  const queue = [];
  for (const [station, walk] of acc) {
    for (const line of lines) {
      if (!line.stops.includes(station)) continue;
      const k = key(station, line.id);
      const d = walk + line.headway / 2;
      if (d < (dist.get(k) ?? Infinity)) {
        dist.set(k, d);
        prev.set(k, null);
        queue.push([d, station, line.id]);
      }
    }
  }
  const done = new Set();
  while (queue.length) {
    queue.sort((a, b) => a[0] - b[0]);
    const [d, s, lineId] = queue.shift();
    const k = key(s, lineId);
    if (done.has(k)) continue;
    done.add(k);
    const line = lines.find((l) => l.id === lineId);
    const i = line.stops.indexOf(s);
    const relax = (ns, nl, nd) => {
      const nk = key(ns, nl);
      if (nd < (dist.get(nk) ?? Infinity)) {
        dist.set(nk, nd);
        prev.set(nk, k);
        queue.push([nd, ns, nl]);
      }
    };
    if (i > 0) relax(line.stops[i - 1], lineId, d + line.minutes[i - 1]);
    if (i < line.stops.length - 1) relax(line.stops[i + 1], lineId, d + line.minutes[i]);
    for (const other of lines) {
      if (other.id !== lineId && other.stops.includes(s)) relax(s, other.id, d + TRANSFER + other.headway / 2);
    }
  }
  let best = null;
  for (const [station, walk] of egr) {
    for (const line of lines) {
      const k = key(station, line.id);
      if (!dist.has(k)) continue;
      const total = dist.get(k) + walk;
      if (!best || total < best.minutes) best = { minutes: total, endKey: k };
    }
  }
  if (!best) return null;
  const legs = [];
  let cur = best.endKey;
  while (cur) {
    const [s, l] = cur.split('@');
    if (!legs.length || legs[0].line !== l) legs.unshift({ line: l, to: s, from: s });
    else legs[0].from = s;
    cur = prev.get(cur);
  }
  return { minutes: Math.round(best.minutes * 10) / 10, legs, lines: [...new Set(legs.map((x) => x.line))] };
}
