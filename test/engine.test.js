import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildNetwork } from '../app/core/network.js';
import { buildDemand } from '../app/core/demand.js';
import { simulate } from '../app/core/simulator.js';
import { summarize, compare } from '../app/core/metrics.js';
import { metroJourney, shortestPath } from '../app/core/paths.js';
import { createEngine } from '../app/core/engine.js';

const net = buildNetwork();
const engine = createEngine();

test('network: every hub reaches every other hub', () => {
  assert.equal(net.nodes.length, 23);
  assert.equal(net.links.length, 82);
  for (const a of net.nodes) for (const b of net.nodes) if (a !== b) assert.ok(shortestPath(net, a.id, b.id, (l) => l.t0), `${a.id}->${b.id}`);
});

test('demand: total commuters preserved and every OD has a route', () => {
  const d = buildDemand(net);
  const total = d.cohorts.reduce((s, c) => s + c.n, 0);
  assert.ok(Math.abs(total - d.config.totalCommuters) < 1);
  for (const od of d.ods) assert.ok(od.routes.length >= 1);
});

test('simulator: light traffic moves at free-flow speed', () => {
  const d = buildDemand(net, { totalCommuters: 500, backgroundShare: 0 });
  const s = summarize(net, simulate(net, d, { participation: 0, iterations: 10 }));
  assert.ok(s.avgTT / s.avgFreeFlow < 1.05, `ratio ${s.avgTT / s.avgFreeFlow}`);
});

test('simulator: baseline peak is congested like Bengaluru (14-20 km/h average)', () => {
  const s = engine.run({ participation: 0 }).summary;
  assert.ok(s.avgTT / s.avgFreeFlow > 1.6, 'congested');
  const avgKmh = (s.avgFreeFlow / 60) * 37 / (s.avgTT / 60); // free-flow ~37 km/h on the skeleton
  assert.ok(avgKmh > 12 && avgKmh < 22, `avg speed ${avgKmh}`);
});

test('NammaFlow participation cuts delay for participants AND everyone else', () => {
  const { cmp } = engine.compareRun({ participation: 0.15 });
  assert.ok(cmp.delayReductionPct > 10, `delay -${cmp.delayReductionPct}%`);
  assert.ok(cmp.participantsAfterAvg < cmp.participantsBeforeAvg);
  assert.ok(cmp.nonParticipantsAfterAvg < cmp.nonParticipantsBeforeAvg, 'non-participants benefit too');
  assert.ok(cmp.co2TonnesPerYear > 0);
});

test('more participation helps more (monotone)', () => {
  const a = engine.compareRun({ participation: 0.05 }).cmp.delayReductionPct;
  const b = engine.compareRun({ participation: 0.25 }).cmp.delayReductionPct;
  assert.ok(b > a, `${a} < ${b}`);
});

test('disruptions increase delay; NammaFlow absorbs part of it', () => {
  const normal = engine.compareRun({ participation: 0.15 });
  const rain = engine.compareRun({ participation: 0.15, disruptions: ['rainSilkBoard'] });
  assert.ok(rain.base.summary.vehDelayHours > normal.base.summary.vehDelayHours);
  assert.ok(rain.scen.summary.vehDelayHours < rain.base.summary.vehDelayHours);
});

test('employer staggering shortens that hub\'s commutes', () => {
  const base = engine.run({ participation: 0 });
  const pol = engine.run({ participation: 0, stagger: { hubs: ['manyata'], earlyPct: 0.2, latePct: 0.2, wfhPct: 0 } });
  const h0 = base.summary.hubs.find((h) => h.id === 'manyata').avgTT;
  const h1 = pol.summary.hubs.find((h) => h.id === 'manyata').avgTT;
  assert.ok(h1 < h0, `${h1} < ${h0}`);
});

test('metro journeys use the right lines', () => {
  assert.deepEqual(metroJourney(net, 'jayanagar', 'ecity').lines, ['yellow']);
  assert.deepEqual(metroJourney(net, 'banashankari', 'mgroad').lines.sort(), ['green', 'purple']);
  assert.equal(metroJourney(net, 'hsr', 'manyata'), null, 'no ORR metro today');
  assert.ok(metroJourney(net, 'hsr', 'manyata', { includeFuture: true }), 'Blue Line connects ORR');
  assert.equal(metroJourney(net, 'whitefield', 'mgroad', { closed: new Set(['purple']) }), null);
});

test('engine normalises unsafe settings', () => {
  const s = engine.normalize({ participation: 9, disruptions: ['nope', 'rainSilkBoard'] });
  assert.equal(s.participation, 0.6);
  assert.deepEqual(s.disruptions, ['rainSilkBoard']);
});
