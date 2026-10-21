# NammaFlow · ನಮ್ಮ ಫ್ಲೋ

**Air-traffic control for Bengaluru's roads.** NammaFlow is an agentic AI system that coordinates *when*, *which way* and *how* people commute, so the city's corridors stay below their breaking point.

> IBM Bobathon: Build for Bengaluru · **Theme 1: Smarter Streets, Better Living** · built with IBM Bob, agent powered by IBM watsonx.ai (Granite)

| If 15% of commuters let NammaFlow pick their slot | |
|---|---|
| City-wide traffic delay | **−26%** |
| Every commuter's trip (users and non-users) | **6.7 min shorter** (53 → 46 min) |
| People who never open the app | **6 min shorter** |
| NammaFlow users | **11 min shorter** (53 → 42 min) |
| Person-hours returned to the city | **≈18,000 every weekday** |
| CO₂ avoided | **≈6,000 tonnes a year** |

**Measurable outcome we commit to: minutes saved per commuter per trip.** Every number above is reproducible with `npm run impact` (see [docs/IMPACT.md](docs/IMPACT.md)).

![Commute Copilot answering in Kannada with a metro plan](docs/img/commuter.png)

| Control Room | Phone, in Kannada |
|---|---|
| ![Control room with corridor map, KPIs, verification queue and brief](docs/img/control.png) | <img src="docs/img/phone-slip.png" alt="Trip plan in Kannada on a phone" width="260"> |

---

## 1. The problem

Bengaluru is the **world's second most congested city** (TomTom Traffic Index 2025). A 10 km trip takes about **41 minutes in the morning rush** and 45 in the evening, and an average commuter loses about **168 hours a year** in rush-hour delay. The city adds about 3,000 vehicles a day; it cannot build road space that fast.

**Who experiences it:** the lakhs of commuters who drive or ride into the Outer Ring Road, Manyata, Whitefield, Electronic City and CBD job hubs every morning, and everyone sharing those roads with them: bus passengers, delivery riders, ambulances and school vans.

**Why today's tools haven't fixed it:**

| | Navigation apps | Signals and enforcement | **NammaFlow** |
|---|---|---|---|
| Optimises for | one driver | one junction | the whole corridor, all morning |
| Main lever | route | green time | **departure time + route + mode, together** |
| Reacts to a jam | after it forms | after it forms | **before people leave home** |
| Pays people to help | no | fines only | **Flow Credits** |

Navigation apps send everyone who leaves at 8:30 down the same "shortcut", so the jam moves without going away. Congestion is **nonlinear**: a road at 105% of capacity builds a queue that lasts for hours, while the same road at 90% flows. You don't need to remove cars. You need to move *a few* of them by 20–40 minutes, to another road or onto the metro. Nobody is doing that coordination today.

## 2. The solution

Five cooperating agents behind one conversational front door:

| Agent | Who it serves | What it does |
|---|---|---|
| **Commute Copilot** | commuters | Talks in **English, ಕನ್ನಡ or हिंदी**, by text or voice. "HSR Layout to Manyata by 10, flexible 45 min" becomes a booked 15-minute slot, route and mode. |
| **Flow Orchestrator** | the city | Assigns slots by **marginal social cost**: your travel time *plus the delay your vehicle would add for everyone queued behind you*. Picks departure time, route, drive / carpool / metro. |
| **Disruption Sentinel** | everyone | Ingests rain alerts, BMRCL notices and **citizen reports**. A traffic officer verifies each one, then affected trips are re-planned *before people leave home*. |
| **Employer Shift Advisor** | tech parks, HR | What-if for staggered start times / WFH days at a hub: "Manyata staggers 20% earlier + 20% later → its employees save 12 min a trip." |
| **City Insights** | BTP, GBA | Daily brief: worst hotspots and time windows, *who* is using them (e.g. "67% of vehicles on ORR HSR→Bellandur are headed to Bellandur tech parks"), and recommended actions. |

**Flow Credits** make the invisible visible: the planner computes the vehicle-minutes of delay your trip would impose on others and rewards you for avoiding them (redeemable for BMTC/Metro passes and employer perks). This builds on Bengaluru's own evidence: the Infosys–Stanford INSTANT pilot (2008–09, ~14,000 commuters) doubled early arrivals with small rewards.

### What makes it different

1. **Coordination, not navigation.** The engine solves commuters *together* (a mixed equilibrium of coordinated and ordinary drivers), not one at a time.
2. **Time is the lever.** Shifting departure by 15–45 minutes inside a window the commuter chooses does more than any reroute.
3. **Everyone benefits, not just users.** Non-users save 6 minutes because the queues they sit in get shorter.
4. **Proactive disruption handling** with a human in the loop.
5. **Multilingual and accessible by default:** Kannada and Hindi replies, voice in and out, keyboard-friendly, dark mode, light enough for a budget phone.
6. **Runs anywhere:** zero dependencies, works fully offline; plugs into IBM watsonx.ai Granite for natural-language tool calling when credentials are present.

## 3. The prototype

```bash
git clone <this repo> && cd <repo>
npm start            # http://localhost:8080   (Node 18+, no npm install needed)
npm test             # 29 tests: engine, Kannada/Hindi parser, agent, server, watsonx client
npm run impact       # reproduces every number in this README
```

To use IBM Granite as the agent's brain, copy `.env.example` to `.env` and set `WATSONX_APIKEY` and `WATSONX_PROJECT_ID` (optional: `WATSONX_URL`, `WATSONX_MODEL_ID`). Without them the same tools run behind a deterministic multilingual router, so the demo never breaks.

The `app/` folder is also a **static site**: the whole engine runs in the browser, so it can be hosted on GitHub Pages (`.github/workflows/pages.yml`, manual trigger).

### Try this in the demo

1. **Commuter tab:** type *"ಜಯನಗರದಿಂದ ಎಲೆಕ್ಟ್ರಾನಿಕ್ ಸಿಟಿಗೆ ೮:೩೦ಕ್ಕೆ ಹೊರಡುತ್ತೇನೆ"* → Yellow Line recommendation in Kannada. Book the slot.
2. Type *"Waterlogging at Silk Board, report it"* → queued for verification.
3. **Control Room:** press **Verify and re-plan** → the map, KPIs and your booked trip update; the Copilot pushes you a new plan.
4. Drag **participation** from 0% to 30% and press ▶ to watch the morning unfold.
5. **Policy Lab:** stagger Manyata's start times and see who gains.

## 4. How it works

```mermaid
flowchart LR
  subgraph People
    C[Commuter<br/>EN · ಕನ್ನಡ · हिंदी, text or voice]
    E[Employer / HR]
    O[Traffic officer<br/>BTP control room]
  end
  subgraph Agent["NammaFlow agent (IBM watsonx.ai Granite or offline router)"]
    T1[plan_commute<br/>Commute Copilot]
    T2[corridor_status]
    T3[report_incident<br/>Disruption Sentinel]
    T4[employer_policy<br/>Shift Advisor]
    T5[city_brief<br/>City Insights]
  end
  subgraph Engine
    F[Flow Orchestrator<br/>slot + route + mode<br/>by marginal social cost]
    S[Traffic model<br/>point queues + BPR, 15-min slots,<br/>MSA equilibrium]
  end
  C --> T1 & T2 & T3
  E --> T4
  O -- verify / reject --> T3
  O --> T5
  T1 & T2 & T4 & T5 --> F --> S
  T3 -- verified only --> S
```

- **Network:** 23 hubs, 82 directed road links (ORR, Hosur Road, Bellary Road, Old Madras Road, Old Airport Road, Sarjapur Road and more) plus the Purple, Green and Yellow metro lines; the under-construction Blue Line (ORR) is a what-if toggle.
- **Demand:** 1.6 lakh morning-peak vehicle trips from a gravity model with tech-park work-start times, plus background buses, goods and cabs.
- **Traffic physics:** each road is a point queue at its tightest junction plus a BPR curve; queues spill into later 15-minute slots, which is why peaks last for hours.
- **Assignment:** ordinary drivers keep their departure time and pick their own fastest route (what navigation apps do). NammaFlow participants are assigned within their own window by marginal social cost. Solved jointly by the Method of Successive Averages.
- **Calibration:** baseline morning speed ≈ 15–18 km/h, against TomTom's 14.6 km/h morning rush for Bengaluru.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · Methodology and limits: [docs/IMPACT.md](docs/IMPACT.md)

## 5. Privacy and human review

- Trips are stored as **hub-to-hub pairs and 15-minute slots**: no GPS traces, phone numbers or names.
- The city sees **aggregates only** (≥ 20 trips per hub-slot).
- **Citizen incident reports change no one's plan until a traffic officer verifies them** in the Control Room.
- The agent recommends and people decide. Ignoring a suggestion has no penalty.

See [docs/PRIVACY.md](docs/PRIVACY.md).

## 6. Built with IBM Bob

IBM Bob is the team's development partner across the whole lifecycle. The repo carries the Bob setup we work with:

- [`AGENTS.md`](AGENTS.md): project context Bob loads automatically.
- [`.bob/custom_modes.yaml`](.bob/custom_modes.yaml): custom modes **🚦 Traffic Modeler**, **🗣️ Kannada Localizer** and **♿ Accessibility Reviewer**.
- [`.bob/rules/`](.bob/rules): engineering rules (zero-dependency, privacy, test-first).

How we used Bob, step by step with screenshots: **[docs/BOB_STORY.md](docs/BOB_STORY.md)**. The playbook we followed: [docs/BOB_PLAYBOOK.md](docs/BOB_PLAYBOOK.md).

## 7. Scaling to the real city

| Stage | What changes |
|---|---|
| **Pilot (3 months)** | One corridor (ORR Silk Board → Bellandur), 3–5 tech parks, 5,000 employees. Credits funded by employers (cheaper than parking). Measure minutes saved with app-reported trip times plus BTP's ASTraM corridor speeds. |
| **City** | Live inputs: BTP ASTraM / BATCS signal data, IMD/KSNDMC rain alerts, BMRCL service notices, Namma Yatri / BMTC feeds. Engine runs per corridor, so it scales horizontally. |
| **Platform** | Same engine for evening peak, events (Chinnaswamy, Palace Grounds), school-zone timings and Blue Line opening day. |

## Repository layout

```
app/                 static web app (works with no server)
  core/              engine shared by browser and Node
    network.js       Bengaluru corridor + metro network
    demand.js        morning-peak demand model
    simulator.js     queues + BPR, coordinated/ordinary drivers, MSA
    planner.js       Commute Copilot planner, Flow Credits
    agent.js         5 tools, watsonx tool-calling loop, offline router
    nlu.js, i18n.js  English / ಕನ್ನಡ / हिंदी understanding and replies
  ui/                map, charts, workspaces
server/              zero-dependency Node server + IBM watsonx.ai client
test/                node:test suites
scripts/             impact report, submission packager
docs/                architecture, impact, privacy, Bob story, demo script
submission/          pitch deck (NammaFlow_Pitch.pptx)
```

## Team

Team NammaFlow, IBM Bobathon 2026: *add member names here*.

Licensed under Apache 2.0. Simulated city data, not live traffic.
