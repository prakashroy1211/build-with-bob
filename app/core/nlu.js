// Offline multilingual understanding (English, ಕನ್ನಡ, हिंदी, plus romanised mixes).
// Used when no LLM is configured, and as a safety net for LLM tool arguments.

import { NODES } from './network.js';

const strip = (s) => s.normalize('NFC').replace(/[‌‍]/g, '').toLowerCase();

export function normalizeDigits(s) {
  return s
    .replace(/[೦-೯]/g, (d) => String(d.charCodeAt(0) - 0x0ce6))
    .replace(/[०-९]/g, (d) => String(d.charCodeAt(0) - 0x0966));
}

export function detectLang(text = '') {
  if (/[ಀ-೿]/.test(text)) return 'kn';
  if (/[ऀ-ॿ]/.test(text)) return 'hi';
  return 'en';
}

const isLatin = (s) => /^[\x00-\x7f]+$/.test(s);

// Alias table, longest first so "hsr layout" wins over "hsr".
const ALIASES = (() => {
  const list = [];
  for (const n of NODES) {
    const names = new Set([n.en, n.kn, n.hi, ...(n.aliases || [])]);
    n.en.split(/\s*[/()]\s*/).forEach((p) => p && names.add(p));
    for (const raw of names) {
      const a = strip(raw).trim();
      if (a.length < 2) continue;
      list.push([a, n.id]);
      // Kannada case suffixes replace a final vowel sign: ಬೆಳ್ಳಂದೂರು -> ಬೆಳ್ಳಂದೂರಿನಿಂದ
      if (/[ಾ-ೌ]$/.test(a)) list.push([a.slice(0, -1), n.id]);
    }
  }
  return list.sort((x, y) => y[0].length - x[0].length);
})();

/** Finds hub mentions with their positions. */
export function findPlaces(text) {
  const s = strip(normalizeDigits(text));
  const taken = new Array(s.length).fill(false);
  const found = [];
  for (const [alias, id] of ALIASES) {
    let from = 0;
    while (true) {
      const i = s.indexOf(alias, from);
      if (i < 0) break;
      from = i + 1;
      const end = i + alias.length;
      if (isLatin(alias)) {
        const before = s[i - 1];
        const after = s[end];
        if ((before && /[a-z0-9]/.test(before)) || (after && /[a-z0-9]/.test(after))) continue;
      }
      if (taken.slice(i, end).some(Boolean)) continue;
      for (let k = i; k < end; k++) taken[k] = true;
      found.push({ id, start: i, end, alias });
    }
  }
  found.sort((a, b) => a.start - b.start);
  // keep first mention of each hub
  const seen = new Set();
  return found.filter((f) => (seen.has(f.id) ? false : seen.add(f.id)));
}

const ORIGIN_AFTER = /^[^\s,.!?]{0,5}ಂದ|^\s*(से|सें)(\s|$)/;
const DEST_AFTER = /^[^\s,.!?]{0,4}(ಗೆ|ಕ್ಕೆ|ಕೆ)(\s|$|[,.!?])|^\s*(तक|को|के लिए|जाना|जाना है|पहुँच|पहुंच)/;
const ORIGIN_BEFORE = /(from|frm|leaving|starting at|start from)\s*(the\s+)?$/;
const DEST_BEFORE = /(to|reach|reaching|towards|till|until|for|into|go to|get to|going)\s*(the\s+)?$/;

/** Decides which mentioned hub is the origin and which the destination. */
export function parseRoute(text) {
  const s = strip(normalizeDigits(text));
  const places = findPlaces(text);
  let origin = null;
  let destination = null;
  for (const p of places) {
    const after = s.slice(p.end, p.end + 14);
    const before = s.slice(Math.max(0, p.start - 16), p.start);
    if (!origin && (ORIGIN_AFTER.test(after) || ORIGIN_BEFORE.test(before))) origin = p.id;
    else if (!destination && (DEST_AFTER.test(after) || DEST_BEFORE.test(before))) destination = p.id;
  }
  const rest = places.map((p) => p.id).filter((id) => id !== origin && id !== destination);
  if (!origin && destination && rest.length) origin = rest.shift();
  if (origin && !destination && rest.length) destination = rest.shift();
  if (!origin && !destination && rest.length >= 2) {
    origin = rest.shift();
    destination = rest.shift();
  }
  if (!origin && !destination && rest.length === 1) {
    // one place: treat as destination when the sentence is about going somewhere
    if (/(reach|go|going|to |office|work|ತಲುಪ|ಹೋಗ|पहुँच|पहुंच|जाना)/.test(s)) destination = rest[0];
  }
  return { origin, destination, places: places.map((p) => p.id) };
}

/** Parses clock times. Returns { departAt, arriveBy } in minutes after 06:00. */
export function parseTimes(text) {
  const s = strip(normalizeDigits(text)).replace(/साढ़े\s*(\d{1,2})/g, '$1:30').replace(/सवा\s*(\d{1,2})/g, '$1:15');
  const re = /(\d{1,2})(?:[:.](\d{2}))?\s*(a\.?m\.?|p\.?m\.?|o'?clock|baje|ಗಂಟೆ|बजे)?/g;
  const out = { departAt: null, arriveBy: null };
  let m;
  while ((m = re.exec(s))) {
    const [all, hh, mm, marker] = m;
    if (!mm && !marker) continue; // bare numbers are minutes/percentages, not times
    const after = s.slice(m.index + all.length, m.index + all.length + 6);
    if (!mm && /^\s*(min|mins|minute|ನಿಮಿಷ|मिनट|%)/.test(after)) continue;
    let h = +hh;
    const min = mm ? +mm : 0;
    if (h > 23 || min > 59) continue;
    const mk = (marker || '').replace(/\./g, '');
    if (mk.startsWith('pm') && h < 12) h += 12;
    if (mk.startsWith('am') && h === 12) h = 0;
    if (!mk.startsWith('am') && !mk.startsWith('pm') && h >= 1 && h <= 5) h += 12;
    const at = h * 60 + min - 360;
    const before = s.slice(Math.max(0, m.index - 28), m.index);
    const tail = s.slice(m.index + all.length, m.index + all.length + 24);
    const arrive = /(by|before|reach|arrive|arrival|be at|be in|latest|login|log in|start(s)? at work|office at|meeting at|ತಲುಪ|ಒಳಗೆ|ಮುಂಚೆ|पहुँच|पहुंच)\s*\w*\s*$/.test(before) || /^\s*(ಒಳಗೆ|ಕ್ಕೆ ತಲುಪ|ಗೆ ತಲುಪ|ಒಳಗಾಗಿ|तक|से पहले)/.test(tail) || /^[^\s]*\s*(ತಲುಪ|पहुँच|पहुंच)/.test(tail);
    const depart = /(leave|leaving|start|starting|depart|after|from|ಹೊರಡ|ನಂತರ|निकल|बाद)\s*\w*\s*$/.test(before) || /^\s*(ಕ್ಕೆ ಹೊರಡ|ಗೆ ಹೊರಡ|ನಂತರ|के बाद|निकल)/.test(tail);
    if (arrive && out.arriveBy == null) out.arriveBy = at;
    else if (depart && out.departAt == null) out.departAt = at;
    else if (out.arriveBy == null && /(reach|by|ತಲುಪ|पहुँच|पहुंच|तक)/.test(s) && !depart) out.arriveBy = at;
    else if (out.departAt == null) out.departAt = at;
  }
  // "between 8 and 9:30" -> centre of the window
  const between = s.match(/between\s+(\d{1,2})(?:[:.](\d{2}))?\s*(am)?\s+(?:and|&|-)\s+(\d{1,2})(?:[:.](\d{2}))?/);
  if (between) {
    const a = +between[1] * 60 + +(between[2] || 0) - 360;
    const b = +between[4] * 60 + +(between[5] || 0) - 360;
    if (b > a) return { ...out, departAt: Math.round((a + b) / 2), betweenFlex: Math.round((b - a) / 2) };
  }
  return out;
}

export function parseFlex(text) {
  const s = strip(normalizeDigits(text));
  if (/(not flexible|no flexibility|fixed time|exactly at|must leave at|ಸಮಯ ಬದಲಾಯಿಸಲು ಆಗಲ್ಲ|बदल नहीं)/.test(s)) return 10;
  const pm = s.match(/(?:±|\+\/-|\+-|plus or minus)\s*(\d{1,3})/);
  if (pm) return +pm[1];
  const flexWord = /(flex|flexible|anytime|any time|adjust|window|shift|early|earlier|late|ಹೊಂದಿಸ|ಬದಲಾಯಿಸ|ಬೇಗ|लचीला|कभी भी|पहले|बाद में|आगे-पीछे)/.test(s);
  const mins = s.match(/(\d{1,3})\s*(min|mins|minutes|ನಿಮಿಷ|मिनट)/);
  const hours = s.match(/(\d(?:\.\d)?|an|one|half an?)\s*(hour|hr|ಗಂಟೆ ಹೊಂದ|घंटा|घंटे)/);
  if (flexWord && mins) return Math.min(90, +mins[1]);
  if (flexWord && hours) return /half/.test(hours[1]) ? 30 : Math.min(90, Math.round((/an|one/.test(hours[1]) ? 1 : +hours[1]) * 60));
  if (flexWord) return 45;
  return null;
}

export function parseModes(text) {
  const s = strip(text);
  const metroNo = /(no metro|not .{0,10}metro|without metro|avoid metro|hate metro|ಮೆಟ್ರೋ ಬೇಡ|मेट्रो नहीं|मेट्रो के बिना)/.test(s);
  const metroYes = /(metro|ಮೆಟ್ರೋ|मेट्रो)/.test(s) && !metroNo;
  const pool = /(car ?pool|pool|share|sharing|ride share|ಕಾರ್ ?ಪೂಲ್|ಹಂಚಿಕೊ|शेयर|पूल)/.test(s) && !/(no pool|no carpool|don'?t share)/.test(s);
  return { metroOk: metroNo ? false : metroYes ? true : null, poolOk: pool || null };
}

const INTENT_PATTERNS = [
  ['report_incident', /(report|waterlog|water ?logg|flood|rain|accident|break ?down|broke down|broken down|pothole|tree fall|fallen tree|blocked|closure|signal not working|ಮಳೆ|ನೀರು ನಿಂತ|ಅಪಘಾತ|ಕೆಟ್ಟು ನಿಂತ|ಗುಂಡಿ|ಮರ ಬಿದ್ದ|ರಸ್ತೆ ಬಂದ್|बारिश|जलभराव|पानी भर|हादसा|दुर्घटना|गड्ढा|पेड़ गिर|खराब|रास्ता बंद)/],
  ['employer_policy', /(stagger|shift timing|office timing|office hours|work.?from.?home|wfh|employer|our employees|our staff|hr policy|start times?|ಕಚೇರಿ ಸಮಯ|ಮನೆಯಿಂದ ಕೆಲಸ|ऑफिस टाइम|ऑफिस का समय|वर्क फ्रॉम होम|घर से काम)/],
  ['city_brief', /(brief|summary|hotspot|control room|police|btp|gba|city report|where should|deploy|ಸಾರಾಂಶ|ಪೊಲೀಸ್|सारांश|पुलिस|रिपोर्ट दो)/],
  ['corridor_status', /(how is|how's|hows|status|condition|traffic (at|on|near|in|around)|congestion (at|on|near)|jam (at|on|near)|is .{2,30} (jammed|clear|bad|moving)|ಟ್ರಾಫಿಕ್ ಹೇಗಿದೆ|ಹೇಗಿದೆ|ಸ್ಥಿತಿ|ट्रैफिक कैसा|ट्रैफिक कैसी|कैसा है|हाल)/],
];

/** Rule-based intent + slot extraction. */
export function understand(text, profile = {}) {
  const lang = detectLang(text);
  const route = parseRoute(text);
  const times = parseTimes(text);
  const flex = parseFlex(text) ?? times.betweenFlex ?? null;
  const modes = parseModes(text);
  let intent = null;
  for (const [name, re] of INTENT_PATTERNS) {
    if (re.test(strip(text))) {
      intent = name;
      break;
    }
  }
  // A trip with two places is a plan request even if it mentions rain etc.
  const hasTrip = route.origin && route.destination;
  if (intent === 'report_incident' && hasTrip && !/(report|ವರದಿ|रिपोर्ट)/.test(strip(text))) intent = 'plan_commute';
  if (intent === 'corridor_status' && hasTrip) intent = 'plan_commute';
  if (!intent && (hasTrip || route.destination)) intent = 'plan_commute';
  if (!intent && route.places.length === 1) intent = 'corridor_status';
  // Sounds like a trip but no places yet: ask for them instead of guessing.
  if (!intent && (times.departAt != null || times.arriveBy != null || /(go to|going|reach|office|work|commute|ಹೋಗ|ತಲುಪ|ಕಚೇರಿ|जाना|पहुँच|पहुंच|ऑफिस)/.test(strip(text)))) intent = 'plan_commute';
  if (!intent) intent = 'help';
  let origin = route.origin;
  let destination = route.destination;
  if (intent === 'plan_commute') {
    if (!origin && profile.home && profile.home !== destination) origin = profile.home;
    if (!destination && profile.work && profile.work !== origin) destination = profile.work;
  }
  const s = strip(text);
  const kind = /(flood|waterlog|water ?logg|rain|ಮಳೆ|ನೀರು|बारिश|जलभराव|पानी)/.test(s)
    ? 'flood'
    : /(accident|crash|ಅಪಘಾತ|हादसा|दुर्घटना)/.test(s)
      ? 'accident'
      : /(pothole|ಗುಂಡಿ|गड्ढा)/.test(s)
        ? 'pothole'
        : /(break ?down|broke|ಕೆಟ್ಟು|खराब)/.test(s)
          ? 'breakdown'
          : 'blockage';
  const pct = (re) => {
    const m = s.match(re);
    return m ? Math.min(60, +m[1]) / 100 : null;
  };
  return {
    lang,
    intent,
    args: {
      origin,
      destination,
      place: route.places[0] || null,
      places: route.places,
      departAt: times.departAt,
      arriveBy: times.arriveBy,
      flexMin: flex,
      metroOk: modes.metroOk,
      poolOk: modes.poolOk,
      kind,
      earlyPct: pct(/(\d{1,2})\s*%[^.]{0,32}(early|earlier|before|ಬೇಗ|पहले)/),
      latePct: pct(/(\d{1,2})\s*%[^.]{0,32}(late|later|after|ತಡ|बाद)/),
      wfhPct: pct(/(\d{1,2})\s*%[^.]{0,32}(wfh|work.?from.?home|remote|ಮನೆಯಿಂದ|घर से)/),
    },
  };
}
