// NammaFlow agent: five specialist tools behind one conversational front door.
//
//  plan_commute     – Commute Copilot: books a departure slot / route / mode
//  corridor_status  – live and forecast congestion around a hub
//  report_incident  – Disruption Sentinel intake (citizen reports -> human verification)
//  employer_policy  – Employer Shift Advisor: staggered start-time what-ifs
//  city_brief       – City Insights: hotspots + recommended actions for BTP / GBA
//
// With an LLM client (IBM watsonx.ai Granite) the model chooses tools and words
// the reply. Without one, a deterministic multilingual router does the same job,
// so the prototype works fully offline.

import { NODES, nodeName } from './network.js';
import { N_BINS, BIN, clockOf, binLabel } from './demand.js';
import { understand, detectLang } from './nlu.js';
import { planTrip, hubStatus, toModelMin } from './planner.js';
import { t } from './i18n.js';
import { OPTION_TYPES } from './simulator.js';

const HUB_IDS = NODES.map((n) => n.id);

export const TOOLS = [
  {
    name: 'plan_commute',
    description:
      'Plan and book a commute inside NammaFlow. Returns the recommended departure time, route and mode (drive, carpool or metro), the commuter\'s usual trip for comparison, minutes saved and Flow Credits earned. Times are 24h "HH:MM".',
    parameters: {
      type: 'object',
      properties: {
        origin: { type: 'string', enum: HUB_IDS, description: 'Start hub id' },
        destination: { type: 'string', enum: HUB_IDS, description: 'Destination hub id' },
        depart_at: { type: 'string', description: 'Preferred departure time HH:MM (optional)' },
        arrive_by: { type: 'string', description: 'Latest arrival time HH:MM (optional)' },
        flex_minutes: { type: 'integer', description: 'How many minutes earlier/later the commuter can leave (0-90)' },
        metro_ok: { type: 'boolean' },
        carpool_ok: { type: 'boolean' },
      },
      required: ['origin', 'destination'],
    },
  },
  {
    name: 'corridor_status',
    description: 'Congestion forecast around a hub at a time of day, with the slowest stretch and the best nearby time to travel.',
    parameters: {
      type: 'object',
      properties: { hub: { type: 'string', enum: HUB_IDS }, time: { type: 'string', description: 'HH:MM, default 09:00' } },
      required: ['hub'],
    },
  },
  {
    name: 'report_incident',
    description: 'Log a citizen report (waterlogging, accident, pothole, breakdown, blockage) near a hub. Reports are queued for human verification by the traffic control room before they change anyone\'s plan.',
    parameters: {
      type: 'object',
      properties: { hub: { type: 'string', enum: HUB_IDS }, kind: { type: 'string', enum: ['flood', 'accident', 'pothole', 'breakdown', 'blockage'] } },
      required: ['hub', 'kind'],
    },
  },
  {
    name: 'employer_policy',
    description: 'What-if for an employer hub: move a share of work start times ~1 hour earlier / later, or to work-from-home, and report commute and city-wide delay changes.',
    parameters: {
      type: 'object',
      properties: {
        hub: { type: 'string', enum: HUB_IDS },
        early_pct: { type: 'number', description: '0-60' },
        late_pct: { type: 'number', description: '0-60' },
        wfh_pct: { type: 'number', description: '0-60' },
      },
      required: ['hub'],
    },
  },
  {
    name: 'city_brief',
    description: 'Control-room brief for Bengaluru Traffic Police / GBA: worst hotspots and time windows, who causes them, and recommended actions.',
    parameters: { type: 'object', properties: {} },
  },
];

const parseClock = (s) => {
  if (s == null || s === '') return null;
  if (typeof s === 'number') return s;
  const m = String(s).match(/(\d{1,2})[:.]?(\d{2})?/);
  if (!m) return null;
  return toModelMin(+m[1], +(m[2] || 0));
};
const r0 = (x) => Math.round(x);

/** Destination mix of the vehicles using a link at its worst time. */
function whoUsesLink(engine, scenario, linkId) {
  const { groups, demand } = scenario.res;
  const tally = new Map();
  let total = 0;
  for (const g of groups) {
    const c = demand.cohorts[g.ci];
    g.opts.forEach((o, i) => {
      const f = g.flow[i];
      if (f < 1e-3 || o.type === OPTION_TYPES.METRO || !o.route.includes(linkId)) return;
      tally.set(c.d, (tally.get(c.d) || 0) + f * o.w);
      total += f * o.w;
    });
  }
  const top = [...tally.entries()].sort((a, b) => b[1] - a[1])[0];
  return top ? { hub: top[0], share: top[1] / total } : null;
}

export function buildBrief(engine, scenario, lang = 'en') {
  const s = scenario.summary;
  const spots = s.hotspots.slice(0, 4).map((h) => {
    const who = whoUsesLink(engine, scenario, h.id);
    const from = h.badFrom >= 0 ? binLabel(h.badFrom) : binLabel(h.peakBin);
    const to = h.badTo >= 0 ? binLabel(Math.min(N_BINS - 1, h.badTo + 1)) : binLabel(h.peakBin + 1);
    return {
      linkId: h.id,
      name: h.name,
      direction: `${nodeName(h.from, lang)} → ${nodeName(h.to, lang)}`,
      window: `${from}–${to}`,
      peakSpeed: r0(engine.net.links[h.id].speed / h.peakRatio),
      maxQueue: r0(h.maxQ),
      delayHours: r0(h.delayHours),
      mainUsers: who ? { hub: who.hub, name: nodeName(who.hub, lang), share: r0(who.share * 100) } : null,
    };
  });
  const actions = [];
  if (spots[0]) actions.push({ kind: 'wardens', text: `Deploy traffic wardens on ${spots[0].name} (${spots[0].direction}) ${spots[0].window}; queue peaks near ${spots[0].maxQueue} vehicles.` });
  if (spots[1]) actions.push({ kind: 'response', text: `Pre-position a tow truck and quick-response team on ${spots[1].name} during ${spots[1].window}: a breakdown there would hit about ${spots[1].delayHours.toLocaleString('en-IN')} vehicle-hours of already-queued traffic.` });
  const employer = spots.find((x) => x.mainUsers && x.mainUsers.share >= 25);
  if (employer) actions.push({ kind: 'employer', text: `${employer.mainUsers.share}% of peak vehicles on ${employer.name} are headed to ${employer.mainUsers.name}: invite those employers to stagger start times (see Policy Lab).` });
  actions.push({ kind: 'nudge', text: 'Push NammaFlow slot offers to commuters departing in the worst window, with extra Flow Credits for 07:30–08:00 and after 10:15.' });
  return { hotspots: spots, actions };
}

/** Executes one tool. `ctx` = { engine, settings, lang, store, nowMin } */
export function executeTool(name, args = {}, ctx) {
  const { engine, settings, lang = 'en' } = ctx;
  const scenario = engine.run(settings);
  switch (name) {
    case 'plan_commute': {
      if (!args.origin || !args.destination || args.origin === args.destination) return { error: 'need-two-places' };
      const plan = planTrip(engine, scenario, {
        origin: args.origin,
        destination: args.destination,
        departAt: parseClock(args.depart_at),
        arriveBy: parseClock(args.arrive_by),
        flexMin: args.flex_minutes ?? 45,
        metroOk: args.metro_ok ?? true,
        poolOk: args.carpool_ok ?? false,
        lang,
      });
      return plan;
    }
    case 'corridor_status': {
      if (!args.hub) return { error: 'need-place' };
      return hubStatus(engine, scenario, args.hub, parseClock(args.time) ?? ctx.nowMin ?? toModelMin(9, 0));
    }
    case 'report_incident': {
      if (!args.hub) return { error: 'need-place' };
      const store = ctx.store || { reports: [] };
      const existing = store.reports.find((r) => r.hub === args.hub && r.kind === args.kind && r.status === 'pending');
      if (existing) {
        existing.count += 1;
        return { ...existing, duplicate: true };
      }
      const report = { id: `r${Date.now().toString(36)}${Math.random().toString(36).slice(2, 5)}`, hub: args.hub, kind: args.kind || 'blockage', count: 1, status: 'pending', reportedAt: clockOf(ctx.nowMin ?? toModelMin(8, 0)) };
      store.reports.push(report);
      return report;
    }
    case 'employer_policy': {
      if (!args.hub) return { error: 'need-place' };
      const pct = (x, d) => Math.max(0, Math.min(60, x ?? d)) / 100;
      const stagger = { hubs: [args.hub], earlyPct: pct(args.early_pct, 15), latePct: pct(args.late_pct, 15), wfhPct: pct(args.wfh_pct, 0) };
      const base = engine.run({ ...settings, participation: 0, stagger: null });
      const pol = engine.run({ ...settings, participation: 0, stagger });
      const hb = base.summary.hubs.find((h) => h.id === args.hub);
      const hp = pol.summary.hubs.find((h) => h.id === args.hub);
      return {
        hub: args.hub,
        earlyPct: r0(stagger.earlyPct * 100),
        latePct: r0(stagger.latePct * 100),
        wfhPct: r0(stagger.wfhPct * 100),
        employeesAvgBefore: hb?.avgTT ?? null,
        employeesAvgAfter: hp?.avgTT ?? null,
        minutesSavedPerTrip: hb && hp ? hb.avgTT - hp.avgTT : 0,
        cityDelayReductionPct: (1 - pol.summary.vehDelayHours / base.summary.vehDelayHours) * 100,
        cityAvgBefore: base.summary.avgTT,
        cityAvgAfter: pol.summary.avgTT,
      };
    }
    case 'city_brief':
      return buildBrief(engine, scenario, lang);
    default:
      return { error: `unknown-tool:${name}` };
  }
}

/** Short, model-friendly view of a tool result. */
export function compactResult(name, r, lang = 'en') {
  if (!r || r.error) return r;
  const n = (id) => nodeName(id, lang);
  switch (name) {
    case 'plan_commute': {
      const opt = (o) => o && { mode: o.mode, leave: o.depClock, arrive: o.arrClock, minutes: r0(o.tt), route: o.route, metro_lines: o.lines };
      return { from: n(r.origin), to: n(r.destination), recommended: opt(r.recommended), usual: opt(r.usual), alternatives: r.alternatives.map(opt), minutes_saved: r0(r.minutesSaved), others_delay_avoided_vehicle_min: r0(r.othersDelayAvoided), flow_credits: r.credits, meets_arrive_by: r.meetsArriveBy };
    }
    case 'corridor_status':
      return { hub: n(r.node), at: r.atClock, level: r.level, slowest_stretch: r.worst.name, slowest_speed_kmh: r0(r.worst.speed), best_time_nearby: r.bestClock };
    case 'report_incident':
      return { hub: n(r.hub), kind: r.kind, status: 'queued_for_human_verification', citizen_reports: r.count };
    case 'employer_policy':
      return { hub: n(r.hub), early_pct: r.earlyPct, late_pct: r.latePct, wfh_pct: r.wfhPct, employee_minutes_saved_per_trip: +r.minutesSavedPerTrip.toFixed(1), city_delay_reduction_pct: +r.cityDelayReductionPct.toFixed(1) };
    case 'city_brief':
      return { hotspots: r.hotspots.map((h) => ({ road: h.name, direction: h.direction, window: h.window, speed_kmh: h.peakSpeed, main_destination: h.mainUsers?.name, share_pct: h.mainUsers?.share })), actions: r.actions.map((a) => a.text) };
    default:
      return r;
  }
}

const modeLabel = (lang, m) => t(lang, 'modes')[m] || m;

/** Template reply for a tool result (offline mode, and fallback for LLM failures). */
export function renderReply(name, r, lang = 'en') {
  const R = t(lang, 'reply');
  if (!r) return R.help;
  if (r.error === 'need-two-places' || r.error === 'need-place') return R.needPlaces;
  if (r.error) return R.help;
  const n = (id) => nodeName(id, lang);
  switch (name) {
    case 'plan_commute': {
      const rec = r.recommended;
      const vars = { dep: rec.depClock, arr: rec.arrClock, tt: r0(rec.tt), route: rec.route, udep: r.usual.depClock, utt: r0(r.usual.tt), credits: r.credits, others: r0(r.othersDelayAvoided), saved: r0(r.minutesSaved) };
      let text;
      if (rec.mode === 'metro') text = R.planMetro({ ...vars, lines: rec.lines.map((l) => l[0].toUpperCase() + l.slice(1)).join(' + ') });
      else if (rec.mode === 'pool') text = R.planPool(vars);
      else text = R.plan(vars);
      return r.meetsArriveBy ? text : `${text} ${R.lateWarning}`;
    }
    case 'corridor_status':
      return R.status({ place: n(r.node), time: r.atClock, level: t(lang, 'level')[r.level], worst: r.worst.name, speed: r0(r.worst.speed), best: r.bestClock });
    case 'report_incident':
      return R.incident({ kind: t(lang, 'kind')[r.kind], place: n(r.hub), count: r.count });
    case 'employer_policy':
      return R.policy({ hub: n(r.hub), early: r.earlyPct, late: r.latePct, wfh: r.wfhPct, saved: r.minutesSavedPerTrip.toFixed(1), cityPct: r.cityDelayReductionPct.toFixed(1) });
    case 'city_brief':
      return R.brief({ items: r.hotspots.slice(0, 3).map((h, i) => `${i + 1}) ${h.name} (${h.direction}) ${h.window}, ~${h.peakSpeed} km/h.`).concat(r.actions.slice(0, 2).map((a) => a.text)) });
    default:
      return R.help;
  }
}

const SYSTEM_PROMPT = `You are NammaFlow, the agentic commute orchestrator for Bengaluru.
You coordinate WHEN, WHICH WAY and HOW people travel so the city's roads stay below their breaking point.
Rules:
- Always use a tool for any trip plan, traffic condition, incident, employer what-if or city brief. Never invent numbers, times or routes.
- Hub ids you can use: ${NODES.map((x) => `${x.id} (${x.en})`).join(', ')}. Map neighbourhoods to the nearest hub.
- Times are 24h HH:MM, model day 06:00-15:00. If the user gives only one place for a trip, ask for the other.
- Incidents are only queued for human verification by the traffic control room; say so. Do not claim they are confirmed.
- Reply in the user's language ({LANG}) in 2-4 short sentences. Mention Flow Credits when a plan earns them.
- Privacy: never ask for live location, phone numbers or names.`;

/**
 * Runs the agent for one user message.
 * opts: { message, lang?, engine, settings, profile?, store?, nowMin?, llm? }
 * llm: { chat({ messages, tools }) -> { content, tool_calls } }
 */
export async function runAgent(opts) {
  const { message, engine, settings, profile = {}, store, nowMin, llm } = opts;
  const lang = opts.lang && opts.lang !== 'auto' ? opts.lang : detectLang(message);
  const ctx = { engine, settings, lang: detectLang(message) === 'en' ? lang : detectLang(message), store, nowMin };
  const trace = [];
  const cards = [];

  if (llm) {
    try {
      const msgs = [
        { role: 'system', content: SYSTEM_PROMPT.replace('{LANG}', { en: 'English', kn: 'Kannada', hi: 'Hindi' }[ctx.lang]) + (profile.home ? `\nUser's saved home hub: ${profile.home}.` : '') + (profile.work ? ` Work hub: ${profile.work}.` : '') },
        { role: 'user', content: message },
      ];
      const tools = TOOLS.map((x) => ({ type: 'function', function: x }));
      for (let step = 0; step < 4; step++) {
        const res = await llm.chat({ messages: msgs, tools });
        const calls = res.tool_calls || [];
        if (!calls.length) {
          return { reply: (res.content || '').trim() || renderReply(trace[0]?.tool, cards[0]?.data, ctx.lang), lang: ctx.lang, trace, cards, mode: 'watsonx', model: llm.model };
        }
        msgs.push({ role: 'assistant', content: res.content || '', tool_calls: calls });
        for (const call of calls) {
          let args = {};
          try {
            args = typeof call.function.arguments === 'string' ? JSON.parse(call.function.arguments || '{}') : call.function.arguments || {};
          } catch {
            args = {};
          }
          const result = executeTool(call.function.name, args, ctx);
          trace.push({ tool: call.function.name, args, ok: !result?.error });
          if (!result?.error) cards.push({ type: call.function.name, data: result });
          msgs.push({ role: 'tool', tool_call_id: call.id, content: JSON.stringify(compactResult(call.function.name, result, ctx.lang)) });
        }
      }
      return { reply: renderReply(trace.at(-1)?.tool, cards.at(-1)?.data, ctx.lang), lang: ctx.lang, trace, cards, mode: 'watsonx', model: llm.model };
    } catch (err) {
      trace.push({ tool: 'watsonx', error: String(err.message || err).slice(0, 200) });
      // fall through to the offline router
    }
  }

  const u = understand(message, profile);
  const a = u.args;
  let tool = u.intent;
  let args = {};
  if (tool === 'plan_commute') {
    args = { origin: a.origin, destination: a.destination, depart_at: a.departAt != null ? clockOf(a.departAt) : undefined, arrive_by: a.arriveBy != null ? clockOf(a.arriveBy) : undefined, flex_minutes: a.flexMin ?? 45, metro_ok: a.metroOk ?? true, carpool_ok: a.poolOk ?? false };
  } else if (tool === 'corridor_status') {
    args = { hub: a.place, time: a.departAt != null ? clockOf(a.departAt) : a.arriveBy != null ? clockOf(a.arriveBy) : undefined };
  } else if (tool === 'report_incident') {
    args = { hub: a.place, kind: a.kind };
  } else if (tool === 'employer_policy') {
    args = { hub: a.place || profile.work, early_pct: a.earlyPct != null ? a.earlyPct * 100 : undefined, late_pct: a.latePct != null ? a.latePct * 100 : undefined, wfh_pct: a.wfhPct != null ? a.wfhPct * 100 : undefined };
  }
  if (tool === 'help') {
    return { reply: t(u.lang === 'en' ? ctx.lang : u.lang, 'reply').help, lang: ctx.lang, trace: [...trace, { tool: 'understand', args: { intent: 'help' }, ok: true }], cards, mode: 'offline' };
  }
  const result = executeTool(tool, args, ctx);
  trace.push({ tool: 'understand', args: { intent: tool, lang: u.lang }, ok: true });
  trace.push({ tool, args, ok: !result?.error });
  if (!result?.error) cards.push({ type: tool, data: result });
  return { reply: renderReply(tool, result, ctx.lang), lang: ctx.lang, trace, cards, mode: 'offline' };
}

export { BIN };
