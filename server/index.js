// NammaFlow server: serves the web app and runs the agent with IBM watsonx.ai.
// Zero dependencies: `node server/index.js` (Node 18+).

import http from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { readFileSync, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../app/core/engine.js';
import { runAgent } from '../app/core/agent.js';
import { incidentAt } from '../app/core/disruptions.js';
import { NODES } from '../app/core/network.js';
import { createWatsonxClient } from './watsonx.js';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const APP_DIR = path.join(ROOT, 'app');
const HUBS = new Set(NODES.map((n) => n.id));
const KINDS = { flood: 0.55, accident: 0.6, pothole: 0.8, breakdown: 0.6, blockage: 0.5 };

function loadDotEnv(file = path.join(ROOT, '.env')) {
  if (!existsSync(file)) return;
  for (const line of readFileSync(file, 'utf8').split('\n')) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$/);
    if (m && process.env[m[1]] === undefined) process.env[m[1]] = m[2].replace(/^['"]|['"]$/g, '');
  }
}

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.ico': 'image/x-icon', '.webmanifest': 'application/manifest+json' };

function send(res, status, body, type = 'application/json') {
  res.writeHead(status, { 'Content-Type': type, 'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer', 'Cache-Control': 'no-store' });
  res.end(typeof body === 'string' || Buffer.isBuffer(body) ? body : JSON.stringify(body));
}

function readJson(req, limit = 32_000) {
  return new Promise((resolve, reject) => {
    let size = 0;
    const chunks = [];
    req.on('data', (c) => {
      size += c.length;
      if (size > limit) {
        reject(Object.assign(new Error('payload too large'), { status: 413 }));
        req.destroy();
      } else chunks.push(c);
    });
    req.on('end', () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}'));
      } catch {
        reject(Object.assign(new Error('invalid JSON'), { status: 400 }));
      }
    });
    req.on('error', reject);
  });
}

/** Registers verified incidents sent by the control room so both sides simulate the same city. */
function registerIncidents(engine, incidents = []) {
  for (const inc of incidents.slice(0, 10)) {
    if (!inc || !HUBS.has(inc.node) || !(inc.kind in KINDS)) continue;
    const fromBin = Math.max(0, Math.min(35, inc.fromBin | 0));
    const toBin = Math.max(fromBin, Math.min(35, inc.toBin | 0));
    engine.addIncident(incidentAt(inc.node, { kind: inc.kind, fromBin, toBin, factor: KINDS[inc.kind] }));
  }
}

export function createServer({ engine = createEngine(), llm = createWatsonxClient() } = {}) {
  const store = { reports: [] };
  engine.run({ participation: 0.15 }); // warm the default scenario

  return http.createServer(async (req, res) => {
    const url = new URL(req.url, 'http://localhost');
    try {
      if (url.pathname === '/api/health') {
        return send(res, 200, { ok: true, llm: llm ? 'watsonx' : 'offline', model: llm?.model || null });
      }
      if (url.pathname === '/api/agent' && req.method === 'POST') {
        const body = await readJson(req);
        const message = typeof body.message === 'string' ? body.message.trim().slice(0, 1000) : '';
        if (!message) return send(res, 400, { error: 'message is required' });
        registerIncidents(engine, body.incidents);
        const profile = { home: HUBS.has(body.profile?.home) ? body.profile.home : undefined, work: HUBS.has(body.profile?.work) ? body.profile.work : undefined };
        const out = await runAgent({ message, lang: body.lang, engine, settings: engine.normalize(body.settings || {}), profile, store, nowMin: Number.isFinite(body.nowMin) ? body.nowMin : undefined, llm });
        return send(res, 200, out);
      }
      if (url.pathname.startsWith('/api/')) return send(res, 404, { error: 'not found' });

      // Static files from app/
      const rel = decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname);
      const file = path.normalize(path.join(APP_DIR, rel));
      if (!file.startsWith(APP_DIR + path.sep)) return send(res, 403, 'Forbidden', 'text/plain');
      const info = await stat(file).catch(() => null);
      if (!info?.isFile()) return send(res, 404, 'Not found', 'text/plain');
      return send(res, 200, await readFile(file), TYPES[path.extname(file)] || 'application/octet-stream');
    } catch (err) {
      return send(res, err.status || 500, { error: err.status ? err.message : 'internal error' });
    }
  });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  loadDotEnv();
  const llm = createWatsonxClient();
  const port = Number(process.env.PORT) || 8080;
  createServer({ llm }).listen(port, () => {
    console.log(`NammaFlow running at http://localhost:${port}`);
    console.log(llm ? `Agent: IBM watsonx.ai (${llm.model})` : 'Agent: offline mode (set WATSONX_APIKEY + WATSONX_PROJECT_ID to use IBM Granite)');
  });
}
