# AGENTS.md: context for IBM Bob and other coding agents

## What this project is
NammaFlow: agentic commute orchestration for Bengaluru (IBM Bobathon, Theme 1: Smarter Streets, Better Living). It coordinates departure time, route and mode across commuters so corridors stay under capacity. Commuters chat in English, Kannada or Hindi. Officers verify incidents. Employers test staggered start times.

## Commands
- `npm start`: server at http://localhost:8080 (Node 18+, **no dependencies**)
- `npm test`: node:test suites in `test/` (must stay green)
- `npm run impact`: reproduces every headline number; paste changes into `docs/IMPACT.md` and `README.md`
- `npm run package`: builds `submission/NammaFlow_Submission.zip`

## Layout
- `app/core/`: engine shared by browser and Node. Pure ES modules, no DOM access.
- `app/ui/`: browser-only UI modules. No framework; `h()` / `s()` helpers in `ui/dom.js`.
- `server/`: Node http server plus IBM watsonx.ai client (fetch only, no SDK).
- `docs/`: architecture, impact, privacy, Bob story.

## Conventions
- Zero runtime dependencies. Do not add npm packages. The app must also work as static files.
- Engine numbers must stay reproducible: no `Math.random()` in `app/core/`.
- Every user-facing string in the Commuter tab goes through `app/core/i18n.js` in all three languages (en, kn, hi).
- Privacy: never collect live location, names or phone numbers. Incidents need officer verification.
- The LLM never computes numbers. It calls tools in `app/core/agent.js`.
- Keep changes small and add or adjust a test in `test/` with every behaviour change.
