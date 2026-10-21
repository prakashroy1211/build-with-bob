// Tiny DOM helpers (no framework).

const SVG_NS = 'http://www.w3.org/2000/svg';

function build(el, attrs, children) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'text') el.textContent = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

export const h = (tag, attrs, ...children) => build(document.createElement(tag), attrs, children);
export const s = (tag, attrs, ...children) => build(document.createElementNS(SVG_NS, tag), attrs, children);
export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export const fmtInt = (n) => Math.round(n).toLocaleString('en-IN');
export const fmt1 = (n) => (Math.round(n * 10) / 10).toLocaleString('en-IN');
export const fmtCompact = (n) => (Math.abs(n) >= 1e5 ? `${fmt1(n / 1e5)} lakh` : Math.abs(n) >= 1000 ? `${fmt1(n / 1000)}k` : fmtInt(n));

// localStorage can be missing or blocked: never let it break the page.
export const saved = {
  get(key, fallback) {
    try {
      const v = localStorage.getItem(`nammaflow:${key}`);
      return v == null ? fallback : JSON.parse(v);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`nammaflow:${key}`, JSON.stringify(value));
    } catch {
      /* storage unavailable */
    }
  },
};

/** Congestion level from delay ratio (travel time / free-flow time). */
export function congestion(ratio) {
  if (ratio < 1.3) return { key: 'c0', label: 'Free-flowing' };
  if (ratio < 1.9) return { key: 'c1', label: 'Moderate' };
  if (ratio < 3) return { key: 'c2', label: 'Heavy' };
  if (ratio < 5) return { key: 'c3', label: 'Severe' };
  return { key: 'c4', label: 'Gridlock' };
}
export const LEVELS = [
  ['c0', 'Free-flowing'],
  ['c1', 'Moderate'],
  ['c2', 'Heavy'],
  ['c3', 'Severe'],
  ['c4', 'Gridlock'],
];
