# NammaFlow architecture

## Components

| Layer | Files | Runs in |
|---|---|---|
| Web app (3 workspaces + explainer) | `app/index.html`, `app/main.js`, `app/ui/*` | browser |
| Engine (network, demand, simulator, planner, metrics) | `app/core/*` | browser **and** Node (same ES modules) |
| Agent (5 tools, LLM loop, offline router) | `app/core/agent.js`, `nlu.js`, `i18n.js` | browser (offline) or Node (watsonx) |
| API server | `server/index.js` | Node 18+, zero dependencies |
| IBM watsonx.ai client | `server/watsonx.js` | Node |

The browser asks `GET /api/health`. If the server reports `llm: "watsonx"`, chat goes to `POST /api/agent` and IBM Granite chooses tools. Otherwise (static hosting, no credentials, or any LLM error) the same tools run behind the offline router. **The tools are deterministic; the LLM only decides which tool to call and how to phrase the answer**, so numbers can't be hallucinated.

## The agent

```
user message ──► LLM (watsonx.ai chat, tools=[5 functions]) ──► tool_calls?
                     ▲                                             │ yes
                     └──── compact JSON tool results ◄── executeTool(name, args)
                                                                   │ no
                                                          final reply (user's language)
```

- Up to 4 tool rounds per message. Tool results are compacted (`compactResult`) to keep prompts small.
- System prompt rules: always call a tool for facts; reply in the user's language; incidents are only *queued for verification*; never ask for live location, names or numbers.
- Offline router (`nlu.js`): script detection (Kannada U+0C80–0CFF, Devanagari U+0900–097F), Kannada/Devanagari digit normalisation, a hub alias table including Kannada case-suffix stems (ಬೆಳ್ಳಂದೂರು → ಬೆಳ್ಳಂದೂರಿನಿಂದ), origin/destination markers (from/to, ನಿಂದ/ಗೆ, से/तक), arrive-by vs depart-at cues, flexibility and mode preferences.

| Tool | Agent persona | Output |
|---|---|---|
| `plan_commute` | Commute Copilot | recommended slot/route/mode, usual trip, alternatives, minutes saved, delay spared for others, Flow Credits |
| `corridor_status` | Copilot / Insights | congestion level around a hub at a time, slowest stretch, best nearby time |
| `report_incident` | Disruption Sentinel | pending report (deduplicated, counts corroborating citizens) |
| `employer_policy` | Employer Shift Advisor | employees' minutes saved, city-wide delay change |
| `city_brief` | City Insights | top hotspots with time windows and main destinations, recommended actions |

## The traffic engine

**Time:** 15-minute bins from 06:00 to 15:00 (36 bins). Departures 06:30–11:30.

**Link model** for link *l*, bin *b* with arrivals *A* and capacity *C* (vehicles per bin):

- Queue: `Q[b] = max(0, Q[b-1] + A[b] − C[b])`, so overflow carries into later bins.
- Travel time: `T = t0 · (1 + α · min(A/C, 1)^β) + ((Q[b-1] + Q[b]) / 2) / (C / 15)` with α = 0.6, β = 4.
- External cost of one more vehicle: running-time term `t0 · α · β · x^β` plus, while a queue stands, one extra discharge headway (`15/C`) for every vehicle that joins behind it until the queue clears.

**Loading:** each trip walks its route; the bin for each link is chosen from the time it reaches that link (quasi-dynamic loading).

**Behaviour:**

- *Ordinary drivers* keep their habitual departure and choose the fastest of up to 3 candidate routes: user equilibrium, as navigation apps produce.
- *NammaFlow participants* (three profiles: ±30 min; ±60 min and metro-open; ±30 min and carpool-open) choose departure slot × route × mode minimising **own time + external cost + schedule-shift penalty** (0.25 min/min earlier, 0.4 min/min later) + mode inertia.
- Both solved together with the **Method of Successive Averages** (40 iterations, step 1/(k+1)); the relative gap is reported in the Control Room (≈2%).

**Personal planner** (`planner.js`) evaluates every 5-minute departure in the commuter's window against the current equilibrium and adds an early-arrival cost (0.5 min per minute beyond a 10-minute buffer) for arrive-by requests. Flow Credits = delay spared for others ÷ 4, plus 10 for metro and 6 for carpool.

## Data you would plug in for a real deployment

| Model input | Prototype | Live source |
|---|---|---|
| Road capacities, free-flow speeds | calibrated estimates | BTP ASTraM corridor speeds, BATCS junction counts |
| OD demand by time | gravity model | anonymised NammaFlow bookings, employer HR start-time data, census commute tables |
| Incidents | catalogue + citizen reports | BTP advisories, IMD/KSNDMC rain alerts, BMRCL notices, verified citizen reports |
| Metro | line times and headways | BMRCL GTFS |
