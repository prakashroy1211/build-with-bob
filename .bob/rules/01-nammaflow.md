# NammaFlow engineering rules (all modes)

1. Zero runtime dependencies. Node built-ins and browser APIs only.
2. `app/core/` must run unchanged in the browser and in Node. No DOM, no `fs`, no randomness.
3. Every behaviour change ships with a test in `test/`; `npm test` must pass before you finish.
4. Numbers shown to users come from tools and the engine, never from the LLM.
5. Privacy first: hub-level trips and 15-minute slots only. No live location, names or phone numbers.
6. Citizen incident reports change nothing until a traffic officer verifies them.
7. Commuter-facing text exists in English, Kannada and Hindi (`app/core/i18n.js`).
8. Plain words in UI copy: name what people see (leave at, arrive by, Flow Credits), not internals.
