// Control Room: city KPIs, live corridor map, verification queue, brief, charts.

import { h, $, fmtInt, fmt1, congestion } from './dom.js';
import { createMap, mapLegend } from './map.js';
import { lineChart, legend } from './charts.js';
import { binLabel, N_BINS } from '../core/demand.js';
import { DISRUPTIONS } from '../core/disruptions.js';
import { nodeName } from '../core/network.js';
import { buildBrief } from '../core/agent.js';

const hm = (min) => (min <= 0 ? '0' : `${Math.floor(min / 60)}h${String(min % 60).padStart(2, '0')}`);
const KIND_LABEL = { flood: 'Waterlogging', accident: 'Accident', pothole: 'Pothole', breakdown: 'Breakdown', blockage: 'Blockage' };

export function initControl(app) {
  const { engine } = app;
  const map = createMap($('#map'), $('#mapTip'), engine.net);
  const pSlider = $('#pSlider');
  const tSlider = $('#tSlider');
  const playBtn = $('#playBtn');
  let playing = null;

  pSlider.addEventListener('input', () => ($('#pOut').textContent = `${pSlider.value}%`));
  pSlider.addEventListener('change', () => app.setParticipation(+pSlider.value / 100));
  tSlider.addEventListener('input', () => {
    app.state.bin = +tSlider.value;
    renderTime();
  });
  for (const b of document.querySelectorAll('[data-view]')) {
    b.addEventListener('click', () => {
      app.state.view = b.dataset.view;
      document.querySelectorAll('[data-view]').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      renderTime();
    });
  }
  playBtn.addEventListener('click', () => {
    if (playing) {
      clearInterval(playing);
      playing = null;
      playBtn.setAttribute('aria-pressed', 'false');
      return;
    }
    playBtn.setAttribute('aria-pressed', 'true');
    if (app.state.bin >= 22) app.state.bin = 2;
    playing = setInterval(() => {
      app.state.bin += 1;
      if (app.state.bin > 22) {
        clearInterval(playing);
        playing = null;
        playBtn.setAttribute('aria-pressed', 'false');
        app.state.bin = 22;
      }
      tSlider.value = app.state.bin;
      renderTime();
    }, 700);
  });
  $('#blueLine').addEventListener('change', (e) => app.setFuture(e.target.checked));

  function renderDisruptionChips() {
    $('#disruptChips').replaceChildren(
      ...DISRUPTIONS.map((d) => {
        const on = app.state.settings.disruptions.includes(d.id);
        return h('button', { type: 'button', class: 'chip', 'aria-pressed': String(on), title: `${binLabel(d.fromBin)}–${binLabel(Math.min(N_BINS - 1, d.toBin + 1))}`, onclick: () => app.toggleDisruption(d.id) }, `${d.icon} ${d.en}`);
      }),
    );
  }

  function kpi(label, from, to, unit = ' min') {
    const delta = to - from;
    return h('div', { class: 'kpi' },
      h('span', { class: 'kpi__label' }, label),
      h('div', { class: 'kpi__row' },
        Math.abs(delta) >= 0.5 ? h('span', { class: 'kpi__from' }, `${Math.round(from)}`) : null,
        h('span', { class: 'kpi__to' }, `${Math.round(to)}${unit}`),
        Math.abs(delta) >= 0.5 ? h('span', { class: `kpi__delta${delta > 0 ? ' kpi__delta--bad' : ''}` }, `${delta > 0 ? '+' : '−'}${fmt1(Math.abs(delta))}`) : null));
  }

  function renderKpis() {
    const { cmp, scen } = app.current;
    const s = scen.summary;
    const shifted = s.shifted || 0;
    $('#kpis').replaceChildren(
      kpi('Average commute', cmp.avgTTBase, cmp.avgTTScen),
      kpi('Leaving 08:00–09:45', cmp.peakAvgTTBase, cmp.peakAvgTTScen),
      kpi('NammaFlow users', cmp.participantsBeforeAvg ?? cmp.avgTTBase, cmp.participantsAfterAvg ?? cmp.avgTTScen),
      kpi('Everyone else', cmp.nonParticipantsBeforeAvg, cmp.nonParticipantsAfterAvg ?? cmp.avgTTScen),
      h('p', { class: 'small muted', style: 'grid-column:1/-1' },
        shifted > 0
          ? `Orchestrator moved ${fmtInt(shifted)} trips (${Math.round((s.shiftedEarlier / shifted) * 100)}% earlier, ${Math.round((s.shiftedLater / shifted) * 100)}% later, ${Math.round(s.avgShiftMin)} min on average), put ${fmtInt(s.modes.metro)} people on the metro and matched ${fmtInt(s.modes.pool)} into carpools. Model equilibrium gap ${(s.gap * 100).toFixed(1)}%.`
          : 'No NammaFlow participants: this is today\'s city, where every driver picks their own fastest route at their usual time.'),
    );
  }

  function activeIncidents() {
    const items = [];
    for (const id of app.state.settings.disruptions) {
      const d = engine.lookup(id);
      if (d) items.push(d);
    }
    return items;
  }

  function renderTime() {
    const { base, scen } = app.current;
    const run = app.state.view === 'base' ? base : scen;
    const bin = app.state.bin;
    $('#tOut').textContent = binLabel(bin);
    $('#mapWhen').textContent = `${binLabel(bin)}, ${app.state.view === 'base' ? 'today' : 'with NammaFlow'}`;
    map.update({ state: run.res.state, bin, includeFuture: app.state.settings.includeFuture, incidents: activeIncidents() });
    renderCharts();
  }

  function renderCharts() {
    const { base, scen } = app.current;
    const rows = base.summary.byBin.filter((x) => x.n > 300);
    const first = rows[0].bin;
    const xs = rows.map((x) => x.label);
    const scenBy = new Map(scen.summary.byBin.map((x) => [x.bin, x]));
    const marker = app.state.bin - first;
    lineChart($('#chart1'), {
      xs,
      series: [
        { name: 'Today', color: 'var(--series-base)', values: rows.map((x) => x.avgTT) },
        { name: 'With NammaFlow', color: 'var(--series-flow)', values: rows.map((x) => scenBy.get(x.bin)?.avgTT ?? null) },
      ],
      unit: ' min',
      fmt: (v) => Math.round(v),
      marker: marker >= 0 && marker < xs.length ? marker : null,
    });
    const qx = [];
    const qb = [];
    const qs = [];
    for (let b = 0; b <= 28; b++) {
      qx.push(binLabel(b));
      qb.push(base.summary.queueByBin[b]);
      qs.push(scen.summary.queueByBin[b]);
    }
    lineChart($('#chart2'), {
      xs: qx,
      series: [
        { name: 'Today', color: 'var(--series-base)', values: qb, area: true },
        { name: 'With NammaFlow', color: 'var(--series-flow)', values: qs, area: true },
      ],
      fmt: (v) => (v >= 1000 ? `${Math.round(v / 1000)}k` : Math.round(v)),
      marker: app.state.bin,
    });
  }

  function renderCorridors() {
    const { base, scen } = app.current;
    const scenBy = new Map(scen.summary.corridors.map((c) => [c.key, c]));
    const rows = [...base.summary.corridors].sort((a, b) => b.peakRatio - a.peakRatio);
    $('#corrTable').replaceChildren(
      h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Corridor'), h('th', { scope: 'col' }, 'Today at worst'), h('th', { scope: 'col', class: 'num' }, 'Slowest, km/h'), h('th', { scope: 'col', class: 'num' }, 'Jammed for'), h('th', { scope: 'col', class: 'num' }, 'Worst at'))),
      h('tbody', {},
        ...rows.map((c) => {
          const sc = scenBy.get(c.key);
          const lv = congestion(c.peakRatio);
          return h('tr', {},
            h('th', { scope: 'row' }, c.label),
            h('td', {}, h('span', { class: 'sev' }, h('i', { style: `background:var(--${lv.key})` }), lv.label)),
            h('td', { class: 'num' }, `${Math.round(c.peakSpeed)} → ${Math.round(sc.peakSpeed)}`),
            h('td', { class: 'num' }, `${hm(c.jamMin)} → ${hm(sc.jamMin)}`),
            h('td', { class: 'num' }, binLabel(c.peakBin)));
        })),
    );
  }

  function renderBrief() {
    const brief = buildBrief(engine, app.current.scen, 'en');
    $('#brief').replaceChildren(
      h('p', { class: 'brief-sub' }, 'Worst hotspots'),
      h('ol', { class: 'brief' }, ...brief.hotspots.slice(0, 3).map((x) => h('li', {}, h('strong', {}, x.name), ` ${x.direction}, ${x.window}. About ${x.peakSpeed} km/h at worst.`, x.mainUsers ? h('span', { class: 'who' }, `${x.mainUsers.share}% of its vehicles are headed to ${x.mainUsers.name}`) : null))),
      h('p', { class: 'brief-sub' }, 'Recommended actions'),
      h('ul', { class: 'actions-list' }, ...brief.actions.map((a) => h('li', {}, a.text))),
    );
  }

  function renderQueue() {
    const list = app.state.reports;
    $('#queueCount').textContent = String(list.filter((r) => r.status === 'pending').length);
    if (!list.length) {
      $('#queue').replaceChildren(h('li', {}, h('span', { class: 'small muted' }, 'No reports yet. Try telling the Commute Copilot "Waterlogging at Silk Board".')));
      return;
    }
    $('#queue').replaceChildren(
      ...list.map((r) =>
        h('li', {},
          h('div', { class: 'queue__row' }, h('strong', {}, `${KIND_LABEL[r.kind] || r.kind} near ${nodeName(r.hub)}`), h('span', { class: `status status--${r.status}` }, r.status === 'active' ? 'verified' : r.status)),
          h('span', { class: 'small muted' }, `${r.count} citizen report${r.count > 1 ? 's' : ''} · ${r.reportedAt}${r.impact ? ` · without coordination it adds ${fmtInt(r.impact.base)} vehicle-hours of delay; with NammaFlow re-planning ${fmtInt(r.impact.scen)}` : ''}`),
          r.status === 'pending'
            ? h('div', { class: 'queue__actions' }, h('button', { type: 'button', class: 'btn btn--primary', onclick: () => app.approveReport(r.id) }, 'Verify and re-plan'), h('button', { type: 'button', class: 'btn', onclick: () => app.rejectReport(r.id) }, 'Reject'))
            : null)),
    );
  }

  legend($('#lg1'), [['Today', 'var(--series-base)'], ['With NammaFlow', 'var(--series-flow)']]);
  legend($('#lg2'), [['Today', 'var(--series-base)'], ['With NammaFlow', 'var(--series-flow)']]);

  return {
    render() {
      pSlider.value = Math.round(app.state.settings.participation * 100);
      $('#pOut').textContent = `${pSlider.value}%`;
      tSlider.value = app.state.bin;
      $('#blueLine').checked = app.state.settings.includeFuture;
      mapLegend($('#mapLegend'), engine.net.metroLines, app.state.settings.includeFuture);
      renderDisruptionChips();
      renderKpis();
      renderTime();
      renderCorridors();
      renderBrief();
      renderQueue();
    },
    renderQueue,
    refresh: renderTime,
  };
}
