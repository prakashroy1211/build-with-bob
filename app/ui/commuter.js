// Commuter workspace: Commute Copilot chat, departure slip, Flow Credits, agent trace.

import { h, $, fmtInt } from './dom.js';
import { t, LANGS } from '../core/i18n.js';
import { nodeName } from '../core/network.js';

const r0 = Math.round;

export function initCommuter(app) {
  const log = $('#chatLog');
  const form = $('#composer');
  const input = $('#msg');
  const chips = $('#chips');
  const planSlot = $('#planSlot');
  const walletNum = $('#walletNum');
  const traceList = $('#traceList');
  const mic = $('#micBtn');
  let lastPlan = null;
  let busy = false;

  function say(text, lang) {
    try {
      const synth = window.speechSynthesis;
      if (!synth) return;
      synth.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = LANGS.find((l) => l.id === lang)?.speech || 'en-IN';
      synth.speak(u);
    } catch {
      /* speech not available */
    }
  }

  function addMsg(role, text, { example = false, lang = app.state.lang, extra = null } = {}) {
    const li = h('li', { class: `msg msg--${role}${example ? ' msg--example' : ''}`, lang });
    li.append(h('div', {}, text));
    if (extra) li.append(extra);
    if (role === 'bot' && 'speechSynthesis' in window) {
      li.append(h('div', { class: 'msg__tools' }, h('button', { type: 'button', onclick: () => say(text, lang) }, t(app.state.lang, 'listen'))));
    }
    log.append(li);
    li.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    return li;
  }

  function renderChips() {
    chips.replaceChildren(...t(app.state.lang, 'chips').map((c) => h('button', { type: 'button', class: 'chip', onclick: () => send(c) }, c)));
  }

  function renderWallet() {
    walletNum.textContent = fmtInt(app.state.credits);
  }

  function renderTrace(result) {
    const items = (result.trace || []).map((st) => {
      if (st.error) return h('li', {}, `${st.tool}: ${st.error} → switched to offline router`);
      const args = Object.entries(st.args || {})
        .filter(([, v]) => v != null && v !== '')
        .map(([k, v]) => `${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`)
        .join(', ');
      return h('li', {}, `${st.tool}(${args})${st.ok === false ? ' → needs more detail' : ''}`);
    });
    items.unshift(h('li', {}, result.mode === 'watsonx' ? `brain: IBM watsonx.ai · ${result.model}` : 'brain: offline multilingual router (no LLM call)'));
    traceList.replaceChildren(...items);
  }

  function timeBlock(label, value) {
    return h('div', {}, h('div', { class: 'slip__label' }, label), h('div', { class: 'slip__time' }, value));
  }

  function optLine(o, lang) {
    const mode = t(lang, 'modes')[o.mode];
    const via = o.mode === 'metro' ? o.lines.map((x) => x[0].toUpperCase() + x.slice(1)).join(' + ') : o.route;
    return h('div', { class: 'alt' }, h('span', { class: `mode mode--${o.mode}` }, mode), h('span', { class: 'small' }, via), h('span', { class: 'alt__t' }, `${o.depClock}→${o.arrClock} · ${r0(o.tt)}′`));
  }

  function renderPlan(plan, { example = false } = {}) {
    lastPlan = plan;
    const lang = app.state.lang;
    const rec = plan.recommended;
    const via = rec.mode === 'metro' ? rec.legs.map((lg) => `${lg.line[0].toUpperCase() + lg.line.slice(1)}: ${nodeName(lg.from, lang)} → ${nodeName(lg.to, lang)}`).join(' · ') : rec.route;
    const booked = app.state.booked && app.state.booked.origin === plan.origin && app.state.booked.destination === plan.destination && app.state.booked.dep === rec.dep;
    const max = Math.max(plan.usual.tt, rec.tt);
    const bar = (label, v, color) => h('div', { class: 'cbar' }, h('span', { class: 'muted' }, label), h('div', { class: 'cbar__track' }, h('div', { class: 'cbar__fill', style: `width:${(v / max) * 100}%;background:${color}` })), h('span', { class: 'cbar__v' }, `${r0(v)} ${t(lang, 'minutes')}`));
    const bookBtn = h('button', { type: 'button', class: 'btn btn--primary', disabled: booked || null, onclick: () => book(plan, bookBtn) }, booked ? `✓ ${t(lang, 'booked')}` : t(lang, 'accept'));
    const slip = h('article', { class: 'slip', 'aria-label': t(lang, 'yourPlan') },
      h('div', { class: 'slip__top' },
        h('div', { class: 'card__head', style: 'margin:0' },
          h('span', { class: 'eyebrow' }, example ? `${t(lang, 'recommended')} · ${t(lang, 'example')}` : t(lang, 'recommended')),
          h('span', { class: `mode mode--${rec.mode}` }, t(lang, 'modes')[rec.mode])),
        h('div', { class: 'slip__route' }, h('span', {}, nodeName(plan.origin, lang)), h('span', { class: 'slip__arrow', 'aria-hidden': 'true' }, '→'), h('span', {}, nodeName(plan.destination, lang))),
        h('div', { class: 'slip__times' }, timeBlock(t(lang, 'leave'), rec.depClock), timeBlock(t(lang, 'arrive'), rec.arrClock), h('div', { class: 'slip__dur' }, h('strong', {}, `${r0(rec.tt)}′`), h('span', { class: 'small muted' }, t(lang, 'minutes')))),
        h('p', { class: 'slip__via' }, via)),
      h('div', { class: 'slip__perf', 'aria-hidden': 'true' }),
      h('div', { class: 'slip__bottom' },
        h('div', { class: 'compare-bar' }, bar(`${t(lang, 'usual')} ${plan.usual.depClock}`, plan.usual.tt, 'var(--series-base)'), bar(`NammaFlow ${rec.depClock}`, rec.tt, 'var(--series-flow)')),
        h('div', { class: 'slip__facts' },
          h('span', { class: 'credit-badge' }, `+${plan.credits} ${t(lang, 'credits')}`),
          h('span', {}, `${t(lang, 'spared')} `, h('b', {}, `${fmtInt(plan.othersDelayAvoided)} ${t(lang, 'vehMin')}`)),
          plan.arriveBy != null ? h('span', {}, plan.meetsArriveBy ? `✓ ${t(lang, 'meets')}` : `⚠ ${t(lang, 'late')}`) : null),
        plan.alternatives.length ? h('div', { class: 'alts' }, h('span', { class: 'slip__label' }, t(lang, 'alternatives')), ...plan.alternatives.map((o) => optLine(o, lang))) : null,
        h('div', { class: 'slip__actions' }, bookBtn)));
    planSlot.replaceChildren(slip);
  }

  function book(plan, btn) {
    app.state.credits += plan.credits;
    app.state.booked = { origin: plan.origin, destination: plan.destination, dep: plan.recommended.dep, arriveBy: plan.arriveBy, flexMin: plan.flexMin, mode: plan.recommended.mode, tt: plan.recommended.tt };
    if (!app.state.profile.home) app.state.profile = { home: plan.origin, work: plan.destination };
    app.persist();
    renderWallet();
    btn.textContent = `✓ ${t(app.state.lang, 'booked')}`;
    btn.disabled = true;
    app.onBooked?.(plan);
  }

  function emptyPlan() {
    planSlot.replaceChildren(h('div', { class: 'empty-slip' }, t(app.state.lang, 'copilotHint')));
  }

  async function send(text, { example = false } = {}) {
    const msg = (text ?? input.value).trim();
    if (!msg || busy) return;
    busy = true;
    input.value = '';
    addMsg('user', msg, { example, lang: undefined });
    const typing = h('li', { class: 'msg msg--bot msg--typing' }, '…');
    log.append(typing);
    try {
      const result = await app.ask(msg);
      typing.remove();
      let extra = null;
      for (const card of result.cards || []) {
        if (card.type === 'plan_commute') renderPlan(card.data, { example });
        if (card.type === 'report_incident') {
          app.onReport?.(card.data);
          extra = h('div', { class: 'msg__tools' }, h('span', { class: 'pill' }, t(app.state.lang, 'sent')));
        }
      }
      addMsg('bot', result.reply, { example, lang: result.lang, extra });
      renderTrace(result);
    } catch (err) {
      typing.remove();
      addMsg('bot', `Something went wrong while planning: ${err.message}. Please try again.`);
    } finally {
      busy = false;
    }
  }

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    send();
  });

  // Voice input where the browser allows it (Chrome/Edge/Android).
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SR) {
    mic.hidden = false;
    let rec = null;
    mic.addEventListener('click', () => {
      if (rec) {
        rec.stop();
        return;
      }
      try {
        rec = new SR();
        rec.lang = LANGS.find((l) => l.id === app.state.lang)?.speech || 'en-IN';
        rec.interimResults = false;
        rec.onresult = (e) => send(e.results[0][0].transcript);
        rec.onerror = (e) => {
          if (e.error === 'not-allowed' || e.error === 'service-not-allowed') {
            mic.hidden = true;
            addMsg('bot', 'Voice input is blocked here. Please type your trip instead.');
          }
        };
        rec.onend = () => {
          rec = null;
          mic.setAttribute('aria-pressed', 'false');
        };
        mic.setAttribute('aria-pressed', 'true');
        rec.start();
      } catch {
        mic.hidden = true;
        rec = null;
      }
    });
  }

  return {
    send,
    addMsg,
    renderPlan,
    renderWallet,
    refreshLanguage() {
      renderChips();
      if (lastPlan) renderPlan(lastPlan);
      else emptyPlan();
    },
    init() {
      renderChips();
      renderWallet();
      emptyPlan();
    },
  };
}
