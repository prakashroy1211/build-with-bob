// NammaFlow web app entry point. Runs the full engine in the browser, so the
// prototype works as a static site; uses the Node server's IBM watsonx.ai agent
// when one is available.

import { $, $$, h, saved, fmtInt, fmtCompact } from './ui/dom.js';
import { createEngine } from './core/engine.js';
import { runAgent } from './core/agent.js';
import { planTrip } from './core/planner.js';
import { incidentAt, DISRUPTIONS } from './core/disruptions.js';
import { t } from './core/i18n.js';
import { nodeName } from './core/network.js';
import { initCommuter } from './ui/commuter.js';
import { initControl } from './ui/control.js';
import { initPolicy } from './ui/policy.js';

const KIND_FACTOR = { flood: 0.55, accident: 0.6, pothole: 0.8, breakdown: 0.6, blockage: 0.5 };
const TABS = ['commuter', 'control', 'policy', 'about'];

const app = {
  engine: null,
  current: null,
  state: {
    lang: saved.get('lang', 'en'),
    settings: { participation: 0.15, disruptions: [], includeFuture: false },
    view: 'scen',
    bin: 12, // 09:00
    reports: [],
    credits: saved.get('credits', 0),
    profile: saved.get('profile', {}),
    booked: saved.get('booked', null),
    llm: 'offline',
    model: null,
  },
  persist() {
    saved.set('credits', this.state.credits);
    saved.set('profile', this.state.profile);
    saved.set('booked', this.state.booked);
    saved.set('lang', this.state.lang);
  },
};

// ---------- agent ----------
async function detectServer() {
  try {
    const r = await fetch('./api/health', { headers: { Accept: 'application/json' } });
    if (!r.ok) return;
    const j = await r.json();
    if (j.llm === 'watsonx') {
      app.state.llm = 'watsonx';
      app.state.model = j.model;
    }
  } catch {
    /* static hosting: stay offline */
  }
  const badge = $('#agentBadge');
  badge.dataset.mode = app.state.llm;
  badge.textContent = app.state.llm === 'watsonx' ? `watsonx · ${String(app.state.model).replace(/^ibm\//, '')}` : 'Offline agent';
}

function approvedIncidents() {
  return app.state.reports.filter((r) => r.status === 'active').map((r) => ({ node: r.hub, kind: r.kind, fromBin: r.fromBin, toBin: r.toBin }));
}

app.ask = async (message) => {
  if (app.state.llm === 'watsonx') {
    try {
      const r = await fetch('./api/agent', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, lang: app.state.lang, settings: app.state.settings, profile: app.state.profile, nowMin: app.state.bin * 15, incidents: approvedIncidents() }),
      });
      if (r.ok) return await r.json();
    } catch {
      /* fall back to local */
    }
  }
  return runAgent({ message, lang: app.state.lang, engine: app.engine, settings: app.state.settings, profile: app.state.profile, store: { reports: app.state.reports }, nowMin: app.state.bin * 15 });
};

// ---------- scenario ----------
let control;
let commuter;
let policy;

function setBusy(on) {
  document.body.style.cursor = on ? 'progress' : '';
}

function recompute() {
  setBusy(true);
  return new Promise((resolve) => {
    setTimeout(() => {
      app.current = app.engine.compareRun(app.state.settings);
      renderImpact();
      control?.render();
      setBusy(false);
      resolve();
    }, 16);
  });
}

function renderImpact() {
  const { cmp } = app.current;
  $('#impP').textContent = `${Math.round(app.state.settings.participation * 100)}%`;
  $('#impDelay').textContent = `${Math.round(cmp.delayReductionPct)}%`;
  $('#impMin').textContent = `${cmp.minutesSavedPerCommuter.toFixed(1)} min`;
  $('#impNon').textContent = `${(cmp.nonParticipantsBeforeAvg - (cmp.nonParticipantsAfterAvg ?? cmp.nonParticipantsBeforeAvg)).toFixed(1)} min`;
  $('#impHours').textContent = fmtCompact(cmp.personHoursSavedPerDay);
  $('#impCo2').textContent = `${fmtInt(cmp.co2TonnesPerYear)} t`;
}

app.setParticipation = async (p) => {
  app.state.settings = { ...app.state.settings, participation: p };
  await recompute();
};
app.setFuture = async (on) => {
  app.state.settings = { ...app.state.settings, includeFuture: on };
  await recompute();
  await alertBookedTrip(on ? 'The Blue Line is now in your options.' : null);
};
app.toggleDisruption = async (id) => {
  const list = app.state.settings.disruptions;
  const on = !list.includes(id);
  app.state.settings = { ...app.state.settings, disruptions: on ? [...list, id] : list.filter((x) => x !== id) };
  await recompute();
  if (on) {
    const d = DISRUPTIONS.find((x) => x.id === id);
    await alertBookedTrip(`${d.icon} ${d[app.state.lang] || d.en}.`);
  }
};

// Sentinel: officer verifies a citizen report -> capacity cut -> everyone re-planned.
app.onReport = (report) => {
  // Offline mode writes straight into app.state.reports; server mode returns a copy.
  if (!app.state.reports.some((r) => r.id === report.id)) {
    const existing = app.state.reports.find((r) => r.hub === report.hub && r.kind === report.kind && r.status === 'pending');
    if (existing) existing.count += 1;
    else app.state.reports.push({ ...report, count: 1 });
  }
  control?.renderQueue();
  markTab('control');
};
app.approveReport = async (id) => {
  const r = app.state.reports.find((x) => x.id === id);
  if (!r) return;
  const before = app.current;
  r.status = 'active';
  r.fromBin = Math.max(4, app.state.bin - 1);
  r.toBin = Math.min(30, r.fromBin + 6);
  const inc = incidentAt(r.hub, { kind: r.kind, fromBin: r.fromBin, toBin: r.toBin, factor: KIND_FACTOR[r.kind] ?? 0.6, title: `${r.kind} near ${nodeName(r.hub)}` });
  app.engine.addIncident(inc);
  app.state.settings = { ...app.state.settings, disruptions: [...app.state.settings.disruptions, inc.id] };
  await recompute();
  r.impact = {
    base: app.current.base.summary.vehDelayHours - before.base.summary.vehDelayHours,
    scen: app.current.scen.summary.vehDelayHours - before.scen.summary.vehDelayHours,
  };
  control.renderQueue();
  await alertBookedTrip(`⚠ ${t(app.state.lang, 'kind')[r.kind]} — ${nodeName(r.hub, app.state.lang)}.`);
};
app.rejectReport = (id) => {
  const r = app.state.reports.find((x) => x.id === id);
  if (r) r.status = 'rejected';
  control.renderQueue();
};

// Proactive re-plan of the commuter's booked trip after a disruption.
async function alertBookedTrip(prefix) {
  const b = app.state.booked;
  if (!b || !prefix) return;
  // Re-plan around the slot the commuter already booked, keeping their arrival deadline.
  const plan = planTrip(app.engine, app.current.scen, { origin: b.origin, destination: b.destination, departAt: b.dep, arriveBy: b.arriveBy, flexMin: 30, metroOk: true, poolOk: false, lang: app.state.lang });
  if (plan.error) return;
  const rec = plan.recommended;
  const worse = plan.usual.tt - b.tt;
  const gain = plan.usual.tt - rec.tt;
  if (worse < 3 && gain < 5) return;
  const L = app.state.lang;
  const was = plan.usual.depClock;
  const now = Math.round(plan.usual.tt);
  const msg = {
    en: `${prefix} Your ${was} trip to ${nodeName(b.destination, L)}: ${now} min in these conditions. Better: leave at ${rec.depClock} (${t(L, 'modes')[rec.mode]}), arrive ${rec.arrClock} (${Math.round(rec.tt)} min).`,
    kn: `${prefix} ${was}ರ ${nodeName(b.destination, L)} ಪ್ರಯಾಣ: ಈ ಪರಿಸ್ಥಿತಿಯಲ್ಲಿ ${now} ನಿಮಿಷ. ಉತ್ತಮ ಆಯ್ಕೆ: ${rec.depClock}ಕ್ಕೆ ಹೊರಡಿ (${t(L, 'modes')[rec.mode]}), ${rec.arrClock}ಕ್ಕೆ ತಲುಪಿ (${Math.round(rec.tt)} ನಿಮಿಷ).`,
    hi: `${prefix} ${was} वाली ${nodeName(b.destination, L)} यात्रा: इन हालात में ${now} मिनट. बेहतर: ${rec.depClock} बजे निकलें (${t(L, 'modes')[rec.mode]}), ${rec.arrClock} तक पहुँचें (${Math.round(rec.tt)} मिनट).`,
  }[L];
  commuter.addMsg('bot', msg, { lang: L });
  commuter.renderPlan(plan);
  markTab('commuter');
}

// ---------- tabs & language ----------
function markTab(id) {
  const tab = $(`#tab-${id}`);
  if (tab.getAttribute('aria-selected') === 'true') return;
  tab.dataset.dot = '1';
  if (!tab.querySelector('.dot')) tab.append(h('span', { class: 'dot', 'aria-label': 'new' }, ' •'));
}

function showTab(id, push = true) {
  if (!TABS.includes(id)) id = 'commuter';
  for (const tid of TABS) {
    const tab = $(`#tab-${tid}`);
    const on = tid === id;
    tab.setAttribute('aria-selected', String(on));
    tab.tabIndex = on ? 0 : -1;
    $(`#${tid}`).hidden = !on;
    if (on) tab.querySelector('.dot')?.remove();
  }
  if (push) history.replaceState(null, '', `#${id}`);
  if (id === 'control' && app.current) control.refresh(); // charts size themselves to the visible panel
  if (id === 'policy' && !$('#policyOut').childElementCount) policy.run();
}

function applyLanguage() {
  const L = app.state.lang;
  document.documentElement.lang = L;
  for (const el of $$('[data-i18n]')) el.textContent = t(L, el.dataset.i18n);
  for (const el of $$('[data-i18n-placeholder]')) el.placeholder = t(L, el.dataset.i18nPlaceholder);
  for (const b of $$('[data-lang]')) b.setAttribute('aria-pressed', String(b.dataset.lang === L));
  commuter?.refreshLanguage();
}

function wireChrome() {
  for (const b of $$('[data-tab]')) b.addEventListener('click', () => showTab(b.dataset.tab));
  $('.tabs__inner').addEventListener('keydown', (e) => {
    if (!['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
    const cur = TABS.findIndex((x) => $(`#tab-${x}`).getAttribute('aria-selected') === 'true');
    const next = TABS[(cur + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length];
    showTab(next);
    $(`#tab-${next}`).focus();
  });
  for (const b of $$('[data-lang]')) {
    b.addEventListener('click', () => {
      app.state.lang = b.dataset.lang;
      app.persist();
      applyLanguage();
    });
  }
}

let resizeTimer = null;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (app.current && !$('#control').hidden) control.refresh();
  }, 200);
});

async function main() {
  wireChrome();
  applyLanguage();
  app.engine = createEngine();
  commuter = initCommuter(app);
  commuter.init();
  control = initControl(app);
  policy = initPolicy(app);
  showTab(location.hash.slice(1) || 'commuter', false);
  await recompute();
  await detectServer();
  // A worked example so the first screen shows what the Copilot does.
  await commuter.send(t(app.state.lang, 'chips')[0], { example: true });
}

main().catch((err) => {
  console.error(err);
  document.querySelector('main').prepend(h('p', { class: 'card' }, `NammaFlow could not start: ${err.message}`));
});
