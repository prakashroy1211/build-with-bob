# Privacy, safety and human review

NammaFlow coordinates mobility for a whole city, so it is designed to know as little as possible about any one person.

## Data minimisation

| We store | We never store |
|---|---|
| origin hub, destination hub (23 city areas) | GPS traces or live location |
| booked 15-minute slot, mode | names, phone numbers, Aadhaar, vehicle numbers |
| Flow Credit balance under a random ID | contacts, calendars, browsing |

- Trip bookings expire after 24 hours; only aggregate counts per hub-slot are kept for planning.
- The city dashboard and employer views show **aggregates of at least 20 trips per hub-slot**; smaller cells are suppressed.
- Voice input is processed by the browser's speech service and is not stored by NammaFlow.
- Carpool matching shares only the meeting hub and slot with a verified colleague from the same employer, never a home address.

## Human in the loop

| Decision | Who decides |
|---|---|
| A citizen report (flood, accident, pothole) changes traffic plans | **A traffic officer**, using *Verify and re-plan* or *Reject* in the Control Room. Unverified reports change nothing. |
| A commuter changes departure time, route or mode | **The commuter.** Suggestions are optional; ignoring them has no penalty. |
| Signal timing, warden deployment, diversions | **BTP.** The City Insights brief recommends; officers act. |
| An employer changes start times | **The employer**, after reviewing the Policy Lab what-if. |

Corroboration counts (how many citizens reported the same incident) help officers prioritise but never auto-approve.

## Abuse resistance

- Duplicate reports are merged, not counted as separate incidents.
- Credits are earned only for completed, verified trips (gate or metro check-in in a deployment), which limits gaming.
- The LLM never computes numbers: it calls deterministic tools, so prompt injection cannot change a plan's travel times.
- The server validates every input (hub ids, incident types, body size) and serves only the `app/` folder.

## Fairness

- People with no flexibility (shift workers, parents on school runs) still benefit, because shorter queues help everyone (about 6 minutes per trip at 15% participation).
- Credits never buy priority on the road; they reward *giving* road space back.
- Kannada and Hindi are first-class languages, with voice input and read-aloud for people who prefer not to type.
