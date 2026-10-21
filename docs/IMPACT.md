# Impact: methodology, results, limits

**Committed outcome: minutes saved per commuter per trip.** At 15% participation the model gives **6.7 minutes per trip for every commuter** (53.0 → 46.2 min), or about **18,000 person-hours every weekday**.

Reproduce everything below with:

```bash
npm run impact          # markdown tables
npm run impact -- --json
```

## Baseline (today, no coordination)

| commuters | avg commute | free-flow | leaving 08:00–09:45 | vehicle-hours of delay/day |
|---|---|---|---|---|
| 1,60,000 | 53.0 min | 25.5 min | 57.2 min | 95,036 |

Calibration check: average trip ≈ 15.7 km, so baseline speed ≈ 18 km/h overall and ≈ 16.5 km/h for 08:00–09:45 departures. TomTom Traffic Index 2025 reports 14.6 km/h for Bengaluru's morning rush across all roads; our skeleton omits the slowest local streets, so it errs on the optimistic (conservative) side.

## Participation sweep

| participation | delay cut | avg commute | peak commute | NammaFlow users | everyone else | person-hours/day | CO₂ t/yr | to metro | carpooled |
|---|---|---|---|---|---|---|---|---|---|
| 5% | 9.7% | 53 → 50.4 | 57.2 → 54 | 53 → 44.6 | 53 → 50.8 | 6,750 | 2,245 | 199 | 1,052 |
| 10% | 17.7% | 53 → 48.4 | 57.2 → 51.5 | 53 → 43.2 | 53 → 49 | 12,220 | 4,085 | 390 | 2,118 |
| **15%** | **25.9%** | **53 → 46.2** | **57.2 → 48.7** | **53 → 41.9** | **53 → 47** | **17,993** | **5,960** | 572 | 3,220 |
| 20% | 33.7% | 53 → 44.2 | 57.2 → 46.1 | 53 → 40.4 | 53 → 45.1 | 23,532 | 7,767 | 713 | 4,317 |
| 30% | 48.2% | 53 → 40.3 | 57.2 → 41.1 | 53 → 37.9 | 53 → 41.3 | 33,857 | 11,111 | 1,056 | 6,679 |

**Why so much from so few?** Delay comes from queues, and queues are nonlinear: when arrivals exceed capacity by even a few percent, the excess accumulates bin after bin. Moving a small share of trips out of the overloaded bins (half earlier, half later, about 34 minutes on average) keeps more junctions just under capacity. This is the classic bottleneck result (Vickrey 1969; Arnott, de Palma and Lindsey 1990): coordinated departure times can remove most queueing delay.

Participants trade a departure shift for an 11-minute shorter trip and Flow Credits. Non-participants get 6 minutes back for free.

## Disruptions (extra vehicle-hours of delay that day)

| disruption | today | with NammaFlow (15%) |
|---|---|---|
| Heavy rain: waterlogging at Silk Board and Agara | 24,459 | 21,421 |
| Truck breakdown on Hebbal flyover | 7,539 | 6,789 |
| Purple Line fault (Whitefield–MG Road) | 3,080 | 2,693 |
| One ORR lane shut, Marathahalli–Bellandur | 12,560 | 11,880 |

## Employer stagger (20% start one hour earlier, 20% one hour later, no app)

| hub | employees save per trip | city-wide delay cut |
|---|---|---|
| Manyata Tech Park | 11.9 min | 7.3% |
| Bellandur / ORR tech parks | 11.2 min | 7.4% |
| Whitefield / ITPL | 16.4 min | 10.9% |
| Electronic City | 15.3 min | 10.2% |

Blue Line (ORR metro) open plus 15% NammaFlow: delay cut 26.6%, with 1,283 participants moving to metro.

## Assumptions

| item | value | note |
|---|---|---|
| fuel burned per vehicle-hour of delay | 0.42 L | blended two-wheeler / car idling and stop-go |
| CO₂ per litre petrol | 2.31 kg | |
| working days | 250 / year | |
| value of time | ₹120 / hour | gives ≈ ₹54 crore/year at 15% |
| participant profiles | 50% ±30 min, 25% ±60 min and metro-open, 25% ±30 min and carpool-open | |
| schedule-shift cost | 0.25 min per minute earlier, 0.4 per minute later | Small (1982) ratios, softened because the window is chosen by the user |

## Limits (stated plainly)

- Simulated demand on a 23-hub skeleton, not live data. Absolute numbers are indicative; the *direction and order of magnitude* are the claim.
- Queues don't spill back onto upstream links (point-queue model), which understates gridlock and therefore the benefit of preventing it.
- Participants are assumed to follow the plan they booked. A pilot must measure real compliance; INSTANT (Infosys–Stanford, Bengaluru 2008–09) is encouraging evidence that small rewards shift behaviour.
- The mid-morning tail grows slightly as some trips move later; the model includes that cost.

## How a pilot would verify it

1. One corridor (ORR Silk Board → Bellandur), 3–5 employers, about 5,000 opted-in employees, 12 weeks.
2. A/B by week: slot offers on vs off, randomised by team.
3. Outcome: door-to-door minutes from app check-ins at origin and gate, plus BTP ASTraM corridor speeds for everyone else.
4. Success threshold: ≥ 5 minutes saved per participating trip and a measurable corridor speed gain in the treated windows.
