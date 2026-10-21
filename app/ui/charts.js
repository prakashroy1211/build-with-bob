// Small SVG charts: two-series line chart with crosshair tooltip, and paired bars.

import { s, h, fmtInt } from './dom.js';

function niceStep(v) {
  if (v <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  const n = v / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 2.5 ? 2.5 : n <= 5 ? 5 : 10) * p;
}

/**
 * series: [{ name, color: 'var(--x)', values: [number|null], area? }]
 * xs: labels; marker: index of a highlighted x (map time); fmt: value formatter
 */
export function lineChart(el, { xs, series, fmt = (v) => fmtInt(v), unit = '', marker = null, tickEvery: tickEveryIn = 4, peakLabel = true }) {
  // Match the viewBox to the rendered width so 11px text stays 11px on phones.
  const W = Math.max(320, Math.min(640, el.clientWidth || 640));
  const H = W < 480 ? 220 : 250;
  const m = { l: 46, r: 18, t: 22, b: 28 };
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const all = series.flatMap((sr) => sr.values.filter((v) => v != null));
  const step = niceStep((Math.max(...all) * 1.05) / 4);
  const nTicks = Math.max(1, Math.ceil((Math.max(...all) * 1.05) / step));
  const ymax = step * nTicks;
  const x = (i) => m.l + (xs.length === 1 ? iw / 2 : (i / (xs.length - 1)) * iw);
  const y = (v) => m.t + ih - (v / ymax) * ih;
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': series.map((sr) => sr.name).join(' versus ') });

  for (let k = 0; k <= nTicks; k++) {
    const v = step * k;
    svg.append(s('line', { class: 'grid', x1: m.l, x2: W - m.r, y1: y(v), y2: y(v) }), s('text', { class: 'axis', x: m.l - 8, y: y(v) + 4, 'text-anchor': 'end' }, `${fmt(v)}${k === nTicks ? unit : ''}`));
  }
  const tickEvery = W < 480 ? tickEveryIn * 2 : tickEveryIn;
  xs.forEach((lab, i) => {
    if (i % tickEvery === 0) svg.append(s('text', { class: 'axis', x: x(i), y: H - 8, 'text-anchor': 'middle' }, lab));
  });
  if (marker != null && marker >= 0 && marker < xs.length) {
    svg.append(s('line', { class: 'xhair', x1: x(marker), x2: x(marker), y1: m.t - 6, y2: m.t + ih }), s('text', { class: 'axis', x: x(marker), y: m.t - 10, 'text-anchor': 'middle' }, `map ${xs[marker]}`));
  }
  for (const sr of series) {
    const pts = sr.values.map((v, i) => (v == null ? null : [x(i), y(v)])).filter(Boolean);
    if (!pts.length) continue;
    const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('');
    if (sr.area) svg.append(s('path', { d: `${d}L${pts.at(-1)[0]},${m.t + ih}L${pts[0][0]},${m.t + ih}Z`, style: `fill:${sr.color};fill-opacity:.1;stroke:none` }));
    svg.append(s('path', { d, style: `fill:none;stroke:${sr.color};stroke-width:2;stroke-linejoin:round;stroke-linecap:round` }));
    const last = pts.at(-1);
    svg.append(s('circle', { cx: last[0], cy: last[1], r: 4, style: `fill:${sr.color};stroke:var(--surface);stroke-width:2` }));
  }
  // Label the baseline peak and the scenario value at the same moment.
  if (peakLabel && series.length >= 2) {
    const base = series[0].values;
    let pi = 0;
    base.forEach((v, i) => {
      if (v != null && v > (base[pi] ?? -Infinity)) pi = i;
    });
    const bv = base[pi];
    const sv = series[1].values[pi];
    if (bv != null) {
      svg.append(s('circle', { cx: x(pi), cy: y(bv), r: 4, style: `fill:${series[0].color};stroke:var(--surface);stroke-width:2` }), s('text', { class: 'lbl', x: x(pi), y: y(bv) - 9, 'text-anchor': 'middle' }, `${fmt(bv)}${unit}`));
    }
    if (sv != null) {
      const below = Math.abs(y(sv) - y(bv)) < 18;
      svg.append(s('circle', { cx: x(pi), cy: y(sv), r: 4, style: `fill:${series[1].color};stroke:var(--surface);stroke-width:2` }), s('text', { class: 'lbl', x: x(pi), y: below ? y(sv) + 18 : y(sv) - 9, 'text-anchor': 'middle' }, `${fmt(sv)}${unit}`));
    }
  }

  // Hover layer
  const tip = h('div', { class: 'tooltip', hidden: true, role: 'status' });
  const hair = s('line', { class: 'xhair', y1: m.t, y2: m.t + ih, visibility: 'hidden' });
  const hit = s('rect', { x: m.l, y: m.t, width: iw, height: ih, style: 'fill:transparent' });
  svg.append(hair, hit);
  const onMove = (e) => {
    const r = svg.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const i = Math.max(0, Math.min(xs.length - 1, Math.round(((px - m.l) / iw) * (xs.length - 1))));
    hair.setAttribute('x1', x(i));
    hair.setAttribute('x2', x(i));
    hair.setAttribute('visibility', 'visible');
    tip.innerHTML = `<b>${xs[i]}</b>${series.map((sr) => `<div><span style="display:inline-block;width:10px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle;background:${sr.color}"></span>${sr.name}: <b>${sr.values[i] == null ? '–' : fmt(sr.values[i]) + unit}</b></div>`).join('')}`;
    tip.hidden = false;
    const left = (x(i) / W) * r.width;
    tip.style.left = `${Math.min(Math.max(0, left + 10), r.width - 200)}px`;
    tip.style.top = '8px';
  };
  hit.addEventListener('pointermove', onMove);
  hit.addEventListener('pointerdown', onMove);
  svg.addEventListener('pointerleave', () => {
    tip.hidden = true;
    hair.setAttribute('visibility', 'hidden');
  });
  el.replaceChildren(svg, tip);
}

export function legend(el, items) {
  el.replaceChildren(...items.map(([name, color]) => h('span', {}, h('i', { style: `background:${color}` }), name)));
}

/** Paired before/after bars (HTML), one row per item. */
export function pairedBars(el, rows, { fmt = fmtInt, unit = '', labels = ['Today', 'After'] } = {}) {
  const max = Math.max(1, ...rows.flatMap((r) => [r.a, r.b]));
  el.replaceChildren(
    ...rows.map((r) =>
      h('div', { class: 'compare-bar' },
        h('div', { class: 'small', style: 'font-weight:600' }, r.label),
        h('div', { class: 'cbar' }, h('span', { class: 'muted' }, labels[0]), h('div', { class: 'cbar__track' }, h('div', { class: 'cbar__fill', style: `width:${(r.a / max) * 100}%;background:var(--series-base)` })), h('span', { class: 'cbar__v' }, `${fmt(r.a)}${unit}`)),
        h('div', { class: 'cbar' }, h('span', { class: 'muted' }, labels[1]), h('div', { class: 'cbar__track' }, h('div', { class: 'cbar__fill', style: `width:${(r.b / max) * 100}%;background:var(--series-flow)` })), h('span', { class: 'cbar__v' }, `${fmt(r.b)}${unit}`)),
      ),
    ),
  );
}
