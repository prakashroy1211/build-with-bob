// Schematic corridor map (SVG, no tiles needed). Each road is drawn as two
// carriageways, kept left as in India, coloured by delay at the chosen time.

import { s, congestion, LEVELS, fmtInt } from './dom.js';
import { N_BINS, binLabel } from '../core/demand.js';

const PX_PER_KM = 20;
const PAD = { l: 70, t: 26 };
const W = 572;
const H = 622;
const MIN_LON = 77.55;
const MAX_LAT = 13.1007;
const KX = 111.32 * Math.cos((12.97 * Math.PI) / 180);
const KY = 110.57;

const SHORT = { mgroad: 'MG Road', whitefield: 'Whitefield', bellandur: 'Bellandur', hal: 'HAL', manyata: 'Manyata', ecity: 'E-City', sarjapur: 'Sarjapur Rd', silkboard: 'Silk Board', hsr: 'HSR', krpuram: 'KR Puram', kalyannagar: 'Kalyan Nagar', jpnagar: 'JP Nagar' };
// [dx, dy, anchor]
const LABEL = {
  yelahanka: [9, 4, 'start'], hebbal: [-9, 4, 'end'], manyata: [9, -4, 'start'], kalyannagar: [9, 4, 'start'],
  yeshwanthpur: [0, 19, 'middle'], majestic: [-9, 4, 'end'], mgroad: [0, -11, 'middle'], indiranagar: [8, -9, 'start'],
  domlur: [-9, 4, 'end'], hal: [0, 19, 'middle'], krpuram: [9, 4, 'start'], whitefield: [0, 19, 'middle'],
  marathahalli: [9, 4, 'start'], bellandur: [9, 4, 'start'], sarjapur: [0, 19, 'middle'], hsr: [9, 13, 'start'],
  silkboard: [-9, 4, 'end'], koramangala: [-9, 4, 'end'], bommanahalli: [-9, 14, 'end'], ecity: [9, 4, 'start'],
  jayanagar: [-9, 4, 'end'], banashankari: [0, 19, 'middle'], jpnagar: [0, 19, 'middle'],
};
const BIG_HUBS = new Set(['manyata', 'whitefield', 'bellandur', 'ecity', 'mgroad']);

export const project = (n) => ({ x: PAD.l + (n.lon - MIN_LON) * KX * PX_PER_KM, y: PAD.t + (MAX_LAT - n.lat) * KY * PX_PER_KM });

export function createMap(container, tipEl, net, { lang = 'en' } = {}) {
  const pos = new Map(net.nodes.map((n) => [n.id, project(n)]));
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Schematic map of Bengaluru commute corridors coloured by congestion' });
  const gMetro = s('g', { 'aria-hidden': 'true' });
  const gLinks = s('g');
  const gNodes = s('g');
  const gInc = s('g', { 'aria-hidden': 'true' });
  svg.append(gMetro, gLinks, gNodes, gInc);

  // Metro lines (dotted, offset so they sit beside the roads)
  function drawMetro(includeFuture) {
    gMetro.replaceChildren();
    for (const line of net.metroLines) {
      if (line.future && !includeFuture) continue;
      for (let i = 0; i < line.stops.length - 1; i++) {
        const a = pos.get(line.stops[i]);
        const b = pos.get(line.stops[i + 1]);
        const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
        const off = line.id === 'blue' ? -9 : 8;
        const nx = (-(b.y - a.y) / len) * off;
        const ny = ((b.x - a.x) / len) * off;
        gMetro.append(s('line', { class: 'metro', x1: a.x + nx, y1: a.y + ny, x2: b.x + nx, y2: b.y + ny, style: `stroke:${line.color}` }));
      }
    }
  }

  // Roads: one path per direction, offset to the left of travel.
  const linkEls = net.links.map((l) => {
    const a = pos.get(l.from);
    const b = pos.get(l.to);
    const len = Math.hypot(b.x - a.x, b.y - a.y) || 1;
    const ux = (b.x - a.x) / len;
    const uy = (b.y - a.y) / len;
    const off = 2.4;
    const lx = uy * off;
    const ly = -ux * off;
    const trim = 7;
    const x1 = a.x + ux * trim + lx;
    const y1 = a.y + uy * trim + ly;
    const x2 = b.x - ux * trim + lx;
    const y2 = b.y - uy * trim + ly;
    const width = 1.4 + l.cap / 1700;
    const line = s('line', { class: 'lk', x1, y1, x2, y2, 'stroke-width': width, style: 'stroke:var(--c0)' });
    const hit = s('line', { class: 'lk-hit', x1, y1, x2, y2, tabindex: '-1', dataset: { id: l.id } });
    gLinks.append(line, hit);
    return line;
  });

  for (const n of net.nodes) {
    const p = pos.get(n.id);
    const [dx, dy, anchor] = LABEL[n.id] || [9, 4, 'start'];
    const name = lang === 'en' ? SHORT[n.id] || n.en : n[lang] || n.en;
    gNodes.append(
      s('g', { class: `node${BIG_HUBS.has(n.id) ? ' node--hub' : ''}` },
        s('circle', { cx: p.x, cy: p.y, r: BIG_HUBS.has(n.id) ? 5.5 : 4.5 }),
        s('text', { x: p.x + dx, y: p.y + dy, 'text-anchor': anchor }, name)),
    );
  }

  let current = { state: null, bin: 12 };

  function linkInfo(id) {
    const l = net.links[id];
    const { state, bin } = current;
    const idx = id * N_BINS + bin;
    const ratio = state.T[idx] / l.t0;
    return { l, ratio, speed: l.speed / ratio, queue: state.Q[idx], level: congestion(ratio) };
  }

  function showTip(evt, id) {
    if (!current.state) return;
    const { l, ratio, speed, queue, level } = linkInfo(id);
    const from = net.nodes.find((n) => n.id === l.from);
    const to = net.nodes.find((n) => n.id === l.to);
    tipEl.replaceChildren();
    tipEl.innerHTML = `<div>${l.name}</div><div>${from.en} → ${to.en} at <b>${binLabel(current.bin)}</b></div><div>${level.label}: <b>${Math.round(speed)} km/h</b> (${ratio.toFixed(1)}× free-flow)</div>${queue > 20 ? `<div>Queue: <b>${fmtInt(queue)}</b> vehicles</div>` : ''}`;
    tipEl.hidden = false;
    const box = container.parentElement.getBoundingClientRect();
    const x = evt.clientX - box.left;
    const y = evt.clientY - box.top;
    const left = Math.min(Math.max(8, x + 12), box.width - 270);
    tipEl.style.left = `${Math.max(8, left)}px`;
    tipEl.style.top = `${Math.max(8, y + 14)}px`;
  }
  gLinks.addEventListener('pointermove', (e) => {
    const id = e.target?.dataset?.id;
    if (id != null) showTip(e, +id);
  });
  gLinks.addEventListener('pointerdown', (e) => {
    const id = e.target?.dataset?.id;
    if (id != null) showTip(e, +id);
  });
  svg.addEventListener('pointerleave', () => (tipEl.hidden = true));

  container.replaceChildren(svg);

  return {
    update({ state, bin, includeFuture = false, incidents = [] }) {
      current = { state, bin };
      for (let i = 0; i < linkEls.length; i++) {
        const ratio = state.T[i * N_BINS + bin] / net.links[i].t0;
        linkEls[i].style.stroke = `var(--${congestion(ratio).key})`;
      }
      drawMetro(includeFuture);
      gInc.replaceChildren();
      for (const inc of incidents) {
        const p = pos.get(inc.node);
        if (!p) continue;
        const active = bin >= inc.fromBin && bin <= inc.toBin;
        gInc.append(
          s('circle', { class: 'incident-ring', cx: p.x, cy: p.y, r: active ? 14 : 11, opacity: active ? 1 : 0.4 }),
          s('text', { class: 'incident', x: p.x + 9, y: p.y - 9 }, inc.icon || '⚠️'),
        );
      }
    },
  };
}

export function mapLegend(el, metroLines, includeFuture) {
  el.replaceChildren(
    ...LEVELS.map(([k, label]) => {
      const span = document.createElement('span');
      span.innerHTML = `<i style="background:var(--${k})"></i>${label}`;
      return span;
    }),
    ...metroLines
      .filter((l) => !l.future || includeFuture)
      .map((l) => {
        const span = document.createElement('span');
        span.innerHTML = `<i class="dot" style="background:${l.color}"></i>${l.en.replace(' (ORR, under construction)', '')}`;
        return span;
      }),
  );
}
