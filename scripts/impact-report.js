// Reproduces every headline number in the README and pitch deck.
// Usage: node scripts/impact-report.js [--json]

import { createEngine } from '../app/core/engine.js';
import { executeTool } from '../app/core/agent.js';

const engine = createEngine();
const r1 = (x) => Math.round(x * 10) / 10;
const int = (x) => Math.round(x).toLocaleString('en-IN');

const rows = [];
for (const p of [0.05, 0.1, 0.15, 0.2, 0.3]) {
  const { cmp, scen } = engine.compareRun({ participation: p });
  rows.push({
    participation: `${p * 100}%`,
    delayCut: `${r1(cmp.delayReductionPct)}%`,
    minSavedPerTrip: r1(cmp.minutesSavedPerCommuter),
    avgCommute: `${r1(cmp.avgTTBase)} → ${r1(cmp.avgTTScen)}`,
    peakCommute: `${r1(cmp.peakAvgTTBase)} → ${r1(cmp.peakAvgTTScen)}`,
    users: `${r1(cmp.participantsBeforeAvg)} → ${r1(cmp.participantsAfterAvg)}`,
    others: `${r1(cmp.nonParticipantsBeforeAvg)} → ${r1(cmp.nonParticipantsAfterAvg)}`,
    personHoursDay: int(cmp.personHoursSavedPerDay),
    co2TonnesYear: int(cmp.co2TonnesPerYear),
    metro: int(scen.summary.modes.metro),
    carpool: int(scen.summary.modes.pool),
  });
}

const incidents = [];
for (const id of ['rainSilkBoard', 'hebbalBreakdown', 'purpleOutage', 'orrRoadworks']) {
  const normal = engine.compareRun({ participation: 0.15 });
  const hit = engine.compareRun({ participation: 0.15, disruptions: [id] });
  incidents.push({
    disruption: engine.lookup(id).en,
    addedDelayToday: int(hit.base.summary.vehDelayHours - normal.base.summary.vehDelayHours),
    addedDelayNammaFlow: int(hit.scen.summary.vehDelayHours - normal.scen.summary.vehDelayHours),
  });
}

const settings = engine.normalize({ participation: 0 });
const policies = ['manyata', 'bellandur', 'whitefield', 'ecity'].map((hub) => {
  const r = executeTool('employer_policy', { hub, early_pct: 20, late_pct: 20 }, { engine, settings });
  return { hub: engine.net.nodes.find((n) => n.id === hub).en, employeeMinutesSaved: r1(r.minutesSavedPerTrip), cityDelayCut: `${r1(r.cityDelayReductionPct)}%` };
});
const blue = engine.compareRun({ participation: 0.15, includeFuture: true });

const base = engine.run({ participation: 0 }).summary;
const out = {
  baseline: { commuters: int(base.commuters), avgCommuteMin: r1(base.avgTT), freeFlowMin: r1(base.avgFreeFlow), peakAvgCommuteMin: r1(base.peakAvgTT), vehicleDelayHoursPerDay: int(base.vehDelayHours) },
  participation: rows,
  incidents,
  employerStagger20x20: policies,
  blueLinePlusNammaFlow15: { delayCut: `${r1(blue.cmp.delayReductionPct)}%`, metroRiders: int(blue.scen.summary.modes.metro) },
};

if (process.argv.includes('--json')) {
  console.log(JSON.stringify(out, null, 2));
} else {
  const table = (list) => {
    const keys = Object.keys(list[0]);
    return [`| ${keys.join(' | ')} |`, `| ${keys.map(() => '---').join(' | ')} |`, ...list.map((r) => `| ${keys.map((k) => r[k]).join(' | ')} |`)].join('\n');
  };
  console.log('## Baseline (today, no coordination)\n');
  console.log(table([out.baseline]));
  console.log('\n## NammaFlow participation sweep (minutes per trip)\n');
  console.log(table(rows));
  console.log('\n## Disruptions: extra vehicle-hours of delay per day\n');
  console.log(table(incidents));
  console.log('\n## Employer stagger (20% one hour earlier, 20% one hour later)\n');
  console.log(table(policies));
  console.log(`\nBlue Line open + 15% NammaFlow: delay cut ${out.blueLinePlusNammaFlow15.delayCut}, ${out.blueLinePlusNammaFlow15.metroRiders} participants shift to metro.`);
}
