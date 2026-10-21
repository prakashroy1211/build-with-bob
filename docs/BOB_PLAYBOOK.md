# IBM Bob playbook: real work to do in Bob, and how to record it

The hackathon's core requirement is **"Built with IBM Bob"**, and judges want a short demo of *how the team used Bob throughout development*. This playbook lists real improvements to NammaFlow, each sized for one Bob session (20–40 minutes). Do them in Bob, commit the result, and capture evidence as you go. The evidence becomes [BOB_STORY.md](BOB_STORY.md) and the Bob segment of the demo video.

## Setup (10 minutes)

1. Install IBM Bob and sign in. Open this repository folder.
2. Bob loads `AGENTS.md` and `.bob/rules/`. Check that the three custom modes from `.bob/custom_modes.yaml` appear in the mode picker: 🚦 Traffic Modeler, 🗣️ Kannada Localizer, ♿ Accessibility Reviewer. If one doesn't load, ask Bob's **Mode writer** to repair the file. That repair is itself a good Bob-story moment.
3. Start a screen recorder (OBS, Loom or the OS recorder) before each session.

## Sessions

Each session lists the mode, a prompt to paste, what "done" looks like, and what to capture.

### 1. Understand the engine (Ask mode)
> Explain how NammaFlow decides a commuter's departure slot. Walk through `app/core/simulator.js` and `planner.js`, and show where the "delay spared for others" number comes from.

**Done:** Bob's explanation matches `docs/ARCHITECTURE.md`. **Capture:** screenshot of the explanation.

### 2. Plan the evening peak (Plan mode)
> Plan how to extend the model to the evening peak (17:00–21:00), with return trips from the job hubs. List files to change, tests to add, and risks.

**Done:** a step-by-step plan saved as `docs/plans/evening-peak.md`. **Capture:** the plan.

### 3. Add a new disruption (🚦 Traffic Modeler)
> Add a disruption "Cricket match at Chinnaswamy Stadium" that cuts capacity on MG Road / CBD links 17:00–19:00 (and for the morning model, a 10:30–11:30 event-setup closure). Add it to the Control Room chips, add a test, and report before/after impact numbers.

**Done:** `npm test` green, new chip visible. **Commit:** `feat(sentinel): Chinnaswamy event disruption [Bob]`.

### 4. Make Kannada sound local (🗣️ Kannada Localizer)
> Review every Kannada string in `app/core/i18n.js` for natural, everyday phrasing a commuter would use. Add common place aliases people actually say (ಮಡಿವಾಳ, ಬಿಟಿಎಂ, ಕೆಂಗೇರಿ mapped to the nearest hub) with tests.

**Done:** new aliases parse correctly in tests. **Commit:** `feat(i18n): natural Kannada phrasing and aliases [Bob]`.

### 5. Add Tamil or Telugu (🗣️ Kannada Localizer)
> Add Tamil (ta) as a fourth language: UI strings, reply templates, script detection and place aliases for the 10 busiest hubs, with tests.

**Done:** language switcher shows த, and a Tamil trip request is answered in Tamil.

### 6. Accessibility audit (♿ Accessibility Reviewer)
> Audit the app for WCAG 2.2 AA. List findings with severity, then fix them.

**Done:** findings list plus fixes. **Capture:** before/after screenshots.

### 7. Security review (Code mode / Bob review)
> Review `server/index.js` and `server/watsonx.js` for security issues: path traversal, input validation, secret handling, denial of service. Fix anything real and add tests.

**Commit:** `fix(server): ... [Bob]`.

### 8. Connect IBM Granite (Code mode)
> Help me configure `.env` for watsonx.ai, start the server, and verify the Granite tool-calling path end to end. If the default model id isn't available in my region, find one that supports tool calling.

**Done:** the header badge reads `watsonx · <model>`, and the "What the agent did" panel shows a Granite tool call. **Capture:** that panel.

### 9. More tests (Code mode)
> Find untested branches in `app/core/planner.js` and `agent.js` and add focused tests.

### 10. Docs (Code mode)
> Generate `docs/API.md` documenting `/api/health` and `/api/agent` with request/response examples from the actual code.

## Recording the Bob story (2–3 minutes of the demo video)

1. 15 s: the repo open in Bob, with the custom modes visible.
2. 45 s: one session from start to finish, sped up: prompt → Bob's plan → diff → tests passing.
3. 30 s: a montage of 3 more sessions (localisation, accessibility, security review).
4. 20 s: the app showing what those sessions produced (new chip, Tamil reply, watsonx badge).
5. 10 s: the commit log filtered by `[Bob]` (`git log --oneline --grep "\[Bob\]"`).

Keep everything honest: show real prompts, real diffs and real test output.
