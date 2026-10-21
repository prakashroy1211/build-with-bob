import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createEngine } from '../app/core/engine.js';
import { runAgent, TOOLS, executeTool } from '../app/core/agent.js';

const engine = createEngine();
const settings = engine.normalize({ participation: 0.15 });

test('offline agent plans a trip and earns credits', async () => {
  const r = await runAgent({ message: 'HSR Layout to Manyata Tech Park by 10am, flexible 45 min', engine, settings });
  assert.equal(r.mode, 'offline');
  const plan = r.cards.find((c) => c.type === 'plan_commute').data;
  assert.equal(plan.origin, 'hsr');
  assert.ok(plan.meetsArriveBy);
  assert.ok(plan.recommended.tt <= plan.usual.tt + 0.5, 'never slower than the usual trip by much');
  assert.ok(plan.credits >= 0);
  assert.match(r.reply, /Flow Credits/);
});

test('offline agent replies in Kannada and Hindi', async () => {
  const kn = await runAgent({ message: 'ಜಯನಗರದಿಂದ ಎಲೆಕ್ಟ್ರಾನಿಕ್ ಸಿಟಿಗೆ ೮:೩೦ಕ್ಕೆ ಹೊರಡುತ್ತೇನೆ', engine, settings });
  assert.equal(kn.lang, 'kn');
  assert.match(kn.reply, /[\u0C80-\u0CFF]/);
  const hi = await runAgent({ message: 'सिल्क बोर्ड पर ट्रैफिक कैसा है?', engine, settings });
  assert.equal(hi.lang, 'hi');
  assert.match(hi.reply, /[\u0900-\u097F]/);
});

test('incident reports are queued for human verification and de-duplicated', async () => {
  const store = { reports: [] };
  await runAgent({ message: 'Waterlogging near Silk Board, report it', engine, settings, store });
  await runAgent({ message: 'सिल्क बोर्ड पर बारिश से जलभराव है', engine, settings, store });
  assert.equal(store.reports.length, 1);
  assert.equal(store.reports[0].status, 'pending');
  assert.equal(store.reports[0].count, 2);
});

test('missing place asks a follow-up instead of guessing', async () => {
  const r = await runAgent({ message: 'I want to go to work by 9', engine, settings });
  assert.match(r.reply, /Where are you starting from/);
});

test('LLM path: model calls a tool, gets compact JSON, writes the reply', async () => {
  const seen = [];
  const llm = {
    model: 'mock-granite',
    async chat({ messages, tools }) {
      seen.push(messages.length);
      assert.equal(tools.length, TOOLS.length);
      if (!messages.some((m) => m.role === 'tool')) {
        return { content: '', tool_calls: [{ id: 'c1', type: 'function', function: { name: 'plan_commute', arguments: JSON.stringify({ origin: 'jayanagar', destination: 'ecity', depart_at: '08:30' }) } }] };
      }
      const toolMsg = messages.find((m) => m.role === 'tool');
      const data = JSON.parse(toolMsg.content);
      assert.ok(data.recommended.leave);
      return { content: `Leave at ${data.recommended.leave}.`, tool_calls: [] };
    },
  };
  const r = await runAgent({ message: 'Jayanagar to E-City at 8:30', engine, settings, llm });
  assert.equal(r.mode, 'watsonx');
  assert.match(r.reply, /^Leave at \d\d:\d\d\.$/);
  assert.equal(r.trace[0].tool, 'plan_commute');
  assert.deepEqual(seen, [2, 4]);
});

test('LLM failure falls back to the offline router', async () => {
  const llm = { model: 'x', chat: async () => { throw new Error('network down'); } };
  const r = await runAgent({ message: 'Jayanagar to Electronic City leaving 8:30', engine, settings, llm });
  assert.equal(r.mode, 'offline');
  assert.equal(r.trace[0].tool, 'watsonx');
  assert.ok(r.cards.length);
});

test('employer policy and city brief tools return numbers', () => {
  const p = executeTool('employer_policy', { hub: 'manyata', early_pct: 20, late_pct: 20 }, { engine, settings });
  assert.ok(p.minutesSavedPerTrip > 0);
  const b = executeTool('city_brief', {}, { engine, settings });
  assert.ok(b.hotspots.length >= 3 && b.actions.length >= 2);
});
