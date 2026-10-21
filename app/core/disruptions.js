// Disruption Sentinel catalogue: events that cut road or metro capacity.
// Real deployments would ingest these from BTP advisories, IMD/KSNDMC rain
// alerts, BMRCL notices and verified citizen reports.

const between = (a, b) => (l) => (l.from === a && l.to === b) || (l.from === b && l.to === a);
const touches = (n) => (l) => l.from === n || l.to === n;

export const DISRUPTIONS = [
  {
    id: 'rainSilkBoard',
    icon: '🌧️',
    node: 'silkboard',
    en: 'Heavy rain: waterlogging at Silk Board & Agara',
    kn: 'ಭಾರಿ ಮಳೆ: ಸಿಲ್ಕ್ ಬೋರ್ಡ್ ಮತ್ತು ಅಗರದಲ್ಲಿ ನೀರು ನಿಂತಿದೆ',
    hi: 'भारी बारिश: सिल्क बोर्ड और अगरा में जलभराव',
    fromBin: 8, // 08:00
    toBin: 17, // 10:30
    rules: [
      { match: touches('silkboard'), factor: 0.55 },
      { match: between('bellandur', 'hsr'), factor: 0.7 },
    ],
  },
  {
    id: 'hebbalBreakdown',
    icon: '🚛',
    node: 'hebbal',
    en: 'Truck breakdown on Hebbal flyover',
    kn: 'ಹೆಬ್ಬಾಳ ಮೇಲ್ಸೇತುವೆಯಲ್ಲಿ ಲಾರಿ ಕೆಟ್ಟು ನಿಂತಿದೆ',
    hi: 'हेब्बाल फ्लाईओवर पर ट्रक खराब',
    fromBin: 10, // 08:30
    toBin: 14, // 09:45
    rules: [
      { match: between('hebbal', 'mgroad'), factor: 0.5 },
      { match: between('hebbal', 'manyata'), factor: 0.55 },
      { match: between('hebbal', 'kalyannagar'), factor: 0.6 },
    ],
  },
  {
    id: 'purpleOutage',
    icon: '🚇',
    node: 'indiranagar',
    en: 'Purple Line technical fault (Whitefield–MG Road)',
    kn: 'ನೇರಳೆ ಮಾರ್ಗದಲ್ಲಿ ತಾಂತ್ರಿಕ ದೋಷ',
    hi: 'पर्पल लाइन में तकनीकी खराबी',
    fromBin: 6, // 07:30
    toBin: 14,
    metroLines: ['purple'],
    rules: [
      { match: between('indiranagar', 'krpuram'), factor: 0.85 },
      { match: between('krpuram', 'whitefield'), factor: 0.85 },
    ],
  },
  {
    id: 'orrRoadworks',
    icon: '🚧',
    node: 'bellandur',
    en: 'Pothole repair: one lane shut on ORR Marathahalli–Bellandur',
    kn: 'ಗುಂಡಿ ದುರಸ್ತಿ: ಹೊರ ವರ್ತುಲ ರಸ್ತೆಯ ಒಂದು ಪಥ ಬಂದ್',
    hi: 'गड्ढा मरम्मत: ORR मराठाहल्ली–बेलंदूर पर एक लेन बंद',
    fromBin: 0,
    toBin: 35,
    rules: [{ match: between('marathahalli', 'bellandur'), factor: 0.72 }],
  },
  {
    id: 'vipBellary',
    icon: '🚨',
    node: 'mgroad',
    en: 'VIP movement on Bellary Road',
    kn: 'ಬಳ್ಳಾರಿ ರಸ್ತೆಯಲ್ಲಿ ಗಣ್ಯರ ಸಂಚಾರ',
    hi: 'बेल्लारी रोड पर वीआईपी मूवमेंट',
    fromBin: 12,
    toBin: 13,
    rules: [
      { match: between('hebbal', 'mgroad'), factor: 0.35 },
      { match: between('hebbal', 'yelahanka'), factor: 0.5 },
    ],
  },
];

/** Turns disruption ids (or ad-hoc incidents) into link-level capacity cuts. */
export function resolveDisruptions(net, items = []) {
  const out = [];
  for (const item of items) {
    const d = typeof item === 'string' ? DISRUPTIONS.find((x) => x.id === item) : item;
    if (!d) continue;
    for (const rule of d.rules || []) {
      out.push({ id: d.id, linkIds: net.links.filter(rule.match).map((l) => l.id), fromBin: d.fromBin, toBin: d.toBin, factor: rule.factor });
    }
    if (d.metroLines) out.push({ id: d.id, linkIds: [], metroLines: d.metroLines, fromBin: d.fromBin, toBin: d.toBin, factor: 1 });
  }
  return out;
}

/** Builds an ad-hoc incident (e.g. a verified citizen report) at a hub. */
export function incidentAt(nodeId, { kind = 'blockage', fromBin = 8, toBin = 14, factor = 0.6, title } = {}) {
  return {
    id: `incident-${nodeId}-${kind}-${fromBin}`,
    icon: kind === 'flood' ? '🌧️' : kind === 'accident' ? '💥' : kind === 'pothole' ? '🕳️' : '⛔',
    node: nodeId,
    en: title || `${kind} reported near ${nodeId}`,
    fromBin,
    toBin,
    rules: [{ match: touches(nodeId), factor }],
  };
}

export function disruptionTitle(d, lang = 'en') {
  return d[lang] || d.en;
}
