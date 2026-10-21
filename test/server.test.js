import { test, before, after } from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from '../server/index.js';
import { createWatsonxClient } from '../server/watsonx.js';

let server;
let base;
before(async () => {
  server = createServer({ llm: null });
  await new Promise((r) => server.listen(0, r));
  base = `http://127.0.0.1:${server.address().port}`;
});
after(() => server.close());

test('health reports offline mode without credentials', async () => {
  const j = await (await fetch(`${base}/api/health`)).json();
  assert.deepEqual(j, { ok: true, llm: 'offline', model: null });
});

test('agent endpoint answers and validates input', async () => {
  const ok = await fetch(`${base}/api/agent`, { method: 'POST', body: JSON.stringify({ message: 'Banashankari to MG Road by 9:30' }) });
  assert.equal(ok.status, 200);
  const j = await ok.json();
  assert.ok(j.reply && j.cards.length);
  const bad = await fetch(`${base}/api/agent`, { method: 'POST', body: '{}' });
  assert.equal(bad.status, 400);
  const junk = await fetch(`${base}/api/agent`, { method: 'POST', body: 'not json' });
  assert.equal(junk.status, 400);
});

test('serves the app and refuses paths outside it', async () => {
  const home = await fetch(`${base}/`);
  assert.equal(home.status, 200);
  assert.match(await home.text(), /NammaFlow/);
  for (const p of ['/..%2fpackage.json', '/%2e%2e/server/index.js', '/../../etc/passwd']) {
    const r = await fetch(`${base}${p}`);
    assert.ok([403, 404].includes(r.status), `${p} -> ${r.status}`);
  }
});

test('watsonx client: no credentials -> null; builds IAM + chat requests', async () => {
  assert.equal(createWatsonxClient({}), null);
  const calls = [];
  const fakeFetch = async (url, init) => {
    calls.push({ url, init });
    if (url.includes('iam.cloud.ibm.com')) return { ok: true, json: async () => ({ access_token: 'tok', expires_in: 3600 }) };
    return { ok: true, json: async () => ({ choices: [{ message: { content: 'hi', tool_calls: [] } }] }) };
  };
  const c = createWatsonxClient({ WATSONX_APIKEY: 'k', WATSONX_PROJECT_ID: 'p', WATSONX_URL: 'https://eu-de.ml.cloud.ibm.com/' }, fakeFetch);
  const r1 = await c.chat({ messages: [{ role: 'user', content: 'x' }], tools: [{ type: 'function', function: { name: 'a' } }] });
  await c.chat({ messages: [{ role: 'user', content: 'y' }] });
  assert.equal(r1.content, 'hi');
  assert.equal(calls.filter((x) => x.url.includes('iam')).length, 1, 'token cached');
  const chat = calls.find((x) => x.url.includes('/ml/v1/text/chat'));
  assert.match(chat.url, /^https:\/\/eu-de\.ml\.cloud\.ibm\.com\/ml\/v1\/text\/chat\?version=/);
  const body = JSON.parse(chat.init.body);
  assert.equal(body.project_id, 'p');
  assert.equal(body.model_id, 'ibm/granite-4-h-small');
  assert.equal(body.tools.length, 1);
  assert.equal(chat.init.headers.Authorization, 'Bearer tok');
});

test('verified incidents from the control room are simulated on the server', async () => {
  const body = { message: 'How is traffic at Silk Board at 9?', settings: { participation: 0.15, disruptions: ['incident-silkboard-flood-8'] }, incidents: [{ node: 'silkboard', kind: 'flood', fromBin: 8, toBin: 14 }] };
  const withInc = await (await fetch(`${base}/api/agent`, { method: 'POST', body: JSON.stringify(body) })).json();
  const without = await (await fetch(`${base}/api/agent`, { method: 'POST', body: JSON.stringify({ message: body.message, settings: { participation: 0.15 } }) })).json();
  const ratio = (r) => r.cards[0].data.avgRatio;
  assert.ok(ratio(withInc) > ratio(without), `${ratio(withInc)} > ${ratio(without)}`);
  const bogus = await fetch(`${base}/api/agent`, { method: 'POST', body: JSON.stringify({ ...body, incidents: [{ node: '../../etc', kind: 'flood' }] }) });
  assert.equal(bogus.status, 200, 'invalid incidents are ignored, not fatal');
});
