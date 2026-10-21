// Policy Lab: Employer Shift Advisor what-ifs (no app adoption needed).

import { h, $, fmtInt, fmt1 } from './dom.js';
import { pairedBars } from './charts.js';
import { nodeName } from '../core/network.js';

const GROUPS = {
  orr: { label: 'All ORR tech parks (Bellandur, Marathahalli, Sarjapur Rd, KR Puram)', hubs: ['bellandur', 'marathahalli', 'sarjapur', 'krpuram'] },
};

export function initPolicy(app) {
  const { engine } = app;
  const sel = $('#hubSel');
  const hubs = engine.net.nodes.filter((n) => n.emp >= 6).sort((a, b) => b.emp - a.emp);
  sel.replaceChildren(...hubs.map((n) => h('option', { value: n.id }, n.en)), ...Object.entries(GROUPS).map(([k, g]) => h('option', { value: k }, g.label)));
  const ranges = [['earlyR', 'earlyOut'], ['lateR', 'lateOut'], ['wfhR', 'wfhOut']];
  for (const [r, o] of ranges) $(`#${r}`).addEventListener('input', (e) => ($(`#${o}`).textContent = `${e.target.value}%`));

  function weightedAvg(list) {
    const n = list.reduce((s, x) => s + x.n, 0);
    return n ? list.reduce((s, x) => s + x.avgTT * x.n, 0) / n : 0;
  }

  function run() {
    const key = sel.value;
    const hubIds = GROUPS[key]?.hubs || [key];
    const label = GROUPS[key] ? 'ORR tech parks' : nodeName(key);
    const early = +$('#earlyR').value;
    const late = +$('#lateR').value;
    const wfh = +$('#wfhR').value;
    const settings = { ...app.state.settings, participation: 0 };
    const base = engine.run({ ...settings, stagger: null });
    const pol = engine.run({ ...settings, stagger: { hubs: hubIds, earlyPct: early / 100, latePct: late / 100, wfhPct: wfh / 100 } });
    const set = new Set(hubIds);
    const empBefore = weightedAvg(base.summary.hubs.filter((x) => set.has(x.id)));
    const empAfter = weightedAvg(pol.summary.hubs.filter((x) => set.has(x.id)));
    const othBefore = weightedAvg(base.summary.hubs.filter((x) => !set.has(x.id)));
    const othAfter = weightedAvg(pol.summary.hubs.filter((x) => !set.has(x.id)));
    const cityPct = (1 - pol.summary.vehDelayHours / base.summary.vehDelayHours) * 100;
    const polBy = new Map(pol.summary.corridors.map((c) => [c.key, c]));
    const rows = [...base.summary.corridors]
      .map((c) => ({ label: c.label, a: c.delayHours, b: polBy.get(c.key).delayHours }))
      .sort((a, b) => b.a - b.b - (a.a - a.b))
      .slice(0, 5);

    const tile = (title, from, to, unit) =>
      h('div', { class: 'kpi' }, h('span', { class: 'kpi__label' }, title), h('div', { class: 'kpi__row' }, h('span', { class: 'kpi__from' }, fmt1(from)), h('span', { class: 'kpi__to' }, `${fmt1(to)}${unit}`), h('span', { class: `kpi__delta${to > from ? ' kpi__delta--bad' : ''}` }, `${to > from ? '+' : '−'}${fmt1(Math.abs(to - from))}`)));
    const bars = h('div', { class: 'alts' });
    pairedBars(bars, rows, { unit: ' veh-h', labels: ['Today', 'Staggered'] });
    $('#policyOut').replaceChildren(
      h('p', { class: 'verdict' }, `${label}: moving ${early}% of start times an hour earlier and ${late}% an hour later${wfh ? `, plus ${wfh}% working from home,` : ''} saves its employees ${fmt1(empBefore - empAfter)} min per trip and cuts city-wide delay by ${fmt1(cityPct)}%.`),
      h('div', { class: 'policy-tiles' }, tile('Employees’ average commute (min)', empBefore, empAfter, ''), tile('Everyone else’s commute (min)', othBefore, othAfter, ''), h('div', { class: 'kpi' }, h('span', { class: 'kpi__label' }, 'City-wide vehicle delay'), h('div', { class: 'kpi__row' }, h('span', { class: 'kpi__to' }, `−${fmt1(cityPct)}%`)), h('span', { class: 'small muted' }, `${fmtInt(base.summary.vehDelayHours - pol.summary.vehDelayHours)} vehicle-hours a day`))),
      h('div', { class: 'card' }, h('div', { class: 'card__head' }, h('h3', {}, 'Corridors that gain the most'), h('span', { class: 'small muted' }, 'daily delay, vehicle-hours')), bars),
      h('p', { class: 'small muted' }, 'Staggering alone needs no app. Combined with NammaFlow slot booking, employers can verify participation and reward employees with Flow Credits.'),
    );
  }

  $('#policyForm').addEventListener('submit', (e) => {
    e.preventDefault();
    run();
  });
  sel.value = 'manyata';
  return { run };
}
