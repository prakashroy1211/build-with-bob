// Bengaluru corridor network used by the NammaFlow engine.
// A skeleton of the city's main commute corridors: 23 hubs, 41 two-way road
// links and the operational Namma Metro lines. Coordinates are approximate.
// Capacities are effective peak capacities (vehicles/hour/direction, PCU)
// at the binding junction, not mid-block lane capacity.

export const NODES = [
  { id: 'majestic', en: 'Majestic', kn: 'ಮೆಜೆಸ್ಟಿಕ್', hi: 'मैजेस्टिक', lat: 12.9767, lon: 77.5713, res: 4, emp: 4, aliases: ['kempegowda', 'ksr', 'city railway', 'kbs'] },
  { id: 'mgroad', en: 'MG Road / CBD', kn: 'ಎಂ.ಜಿ. ರಸ್ತೆ', hi: 'एमजी रोड', lat: 12.9756, lon: 77.6067, res: 2, emp: 9, aliases: ['mg road', 'cbd', 'brigade', 'ub city', 'richmond', 'vidhana soudha', 'm g road', 'ಎಂಜಿ ರಸ್ತೆ', 'ಎಂ ಜಿ ರಸ್ತೆ', 'एम जी रोड'] },
  { id: 'hebbal', en: 'Hebbal', kn: 'ಹೆಬ್ಬಾಳ', hi: 'हेब्बाल', lat: 13.0358, lon: 77.597, res: 6, emp: 4, aliases: ['hebbal flyover', 'mekhri'] },
  { id: 'manyata', en: 'Manyata Tech Park', kn: 'ಮಾನ್ಯತಾ ಟೆಕ್ ಪಾರ್ಕ್', hi: 'मान्यता टेक पार्क', lat: 13.045, lon: 77.62, res: 2, emp: 14, aliases: ['manyata', 'nagawara', 'ಮಾನ್ಯತಾ', 'मान्यता'] },
  { id: 'kalyannagar', en: 'Kalyan Nagar', kn: 'ಕಲ್ಯಾಣ ನಗರ', hi: 'कल्याण नगर', lat: 13.024, lon: 77.64, res: 7, emp: 2, aliases: ['kalyan nagar', 'hrbr', 'hennur', 'banaswadi'] },
  { id: 'krpuram', en: 'KR Puram', kn: 'ಕೆ.ಆರ್. ಪುರಂ', hi: 'के.आर. पुरम', lat: 13.007, lon: 77.696, res: 8, emp: 3, aliases: ['kr puram', 'k r puram', 'tin factory', 'bagmane', 'ಕೆ ಆರ್ ಪುರಂ', 'केआर पुरम'] },
  { id: 'whitefield', en: 'Whitefield / ITPL', kn: 'ವೈಟ್‌ಫೀಲ್ಡ್', hi: 'व्हाइटफील्ड', lat: 12.984, lon: 77.74, res: 8, emp: 15, aliases: ['whitefield', 'itpl', 'kadugodi', 'brookefield', 'ವೈಟ್ ಫೀಲ್ಡ್', 'व्हाइट फील्ड'] },
  { id: 'marathahalli', en: 'Marathahalli', kn: 'ಮಾರತಹಳ್ಳಿ', hi: 'मराठाहल्ली', lat: 12.956, lon: 77.701, res: 9, emp: 6, aliases: ['marathahalli', 'kundalahalli', 'munnekolala'] },
  { id: 'bellandur', en: 'Bellandur / ORR Tech Parks', kn: 'ಬೆಳ್ಳಂದೂರು', hi: 'बेलंदूर', lat: 12.93, lon: 77.678, res: 7, emp: 13, aliases: ['bellandur', 'ecospace', 'rmz', 'ecoworld', 'kadubeesanahalli', 'devarabeesanahalli', 'orr tech', 'ಬೆಳ್ಳಂದೂರ್'] },
  { id: 'silkboard', en: 'Silk Board', kn: 'ಸಿಲ್ಕ್ ಬೋರ್ಡ್', hi: 'सिल्क बोर्ड', lat: 12.9177, lon: 77.6238, res: 2, emp: 2, aliases: ['silk board', 'silkboard', 'central silk board', 'btm'] },
  { id: 'hsr', en: 'HSR Layout', kn: 'ಎಚ್‌ಎಸ್‌ಆರ್ ಲೇಔಟ್', hi: 'एचएसआर लेआउट', lat: 12.9116, lon: 77.6474, res: 9, emp: 2, aliases: ['hsr', 'hsr layout', 'agara', 'ಎಚ್ಎಸ್ಆರ್', 'ಎಚ್ ಎಸ್ ಆರ್', 'एचएसआर'] },
  { id: 'koramangala', en: 'Koramangala', kn: 'ಕೋರಮಂಗಲ', hi: 'कोरमंगला', lat: 12.9352, lon: 77.6245, res: 8, emp: 6, aliases: ['koramangala', 'forum mall', 'ejipura'] },
  { id: 'ecity', en: 'Electronic City', kn: 'ಎಲೆಕ್ಟ್ರಾನಿಕ್ ಸಿಟಿ', hi: 'इलेक्ट्रॉनिक सिटी', lat: 12.8452, lon: 77.6602, res: 7, emp: 14, aliases: ['electronic city', 'e city', 'ecity', 'e-city', 'infosys', 'ಇ ಸಿಟಿ', 'ई सिटी'] },
  { id: 'indiranagar', en: 'Indiranagar', kn: 'ಇಂದಿರಾನಗರ', hi: 'इंदिरानगर', lat: 12.9784, lon: 77.6408, res: 5, emp: 4, aliases: ['indiranagar', 'indira nagar', '100 feet road', 'cv raman nagar'] },
  { id: 'jayanagar', en: 'Jayanagar', kn: 'ಜಯನಗರ', hi: 'जयनगर', lat: 12.93, lon: 77.583, res: 8, emp: 2, aliases: ['jayanagar', 'jaya nagar', 'rv road', 'south end'] },
  { id: 'banashankari', en: 'Banashankari', kn: 'ಬನಶಂಕರಿ', hi: 'बनशंकरी', lat: 12.918, lon: 77.552, res: 9, emp: 1, aliases: ['banashankari', 'bsk', 'kathriguppe'] },
  { id: 'yeshwanthpur', en: 'Yeshwanthpur', kn: 'ಯಶವಂತಪುರ', hi: 'यशवंतपुर', lat: 13.023, lon: 77.55, res: 7, emp: 3, aliases: ['yeshwanthpur', 'yeshwantpur', 'yesvantpur', 'rajajinagar', 'malleshwaram', 'ಯಶವಂತಪುರ್'] },
  { id: 'yelahanka', en: 'Yelahanka', kn: 'ಯಲಹಂಕ', hi: 'येलहंका', lat: 13.1007, lon: 77.5963, res: 8, emp: 1, aliases: ['yelahanka', 'jakkur', 'airport road'] },
  { id: 'jpnagar', en: 'JP Nagar', kn: 'ಜೆ.ಪಿ. ನಗರ', hi: 'जेपी नगर', lat: 12.906, lon: 77.585, res: 9, emp: 1, aliases: ['jp nagar', 'j p nagar', 'jpnagar', 'bannerghatta road', 'ಜೆಪಿ ನಗರ', 'ಜೆ ಪಿ ನಗರ', 'जे पी नगर'] },
  { id: 'bommanahalli', en: 'Bommanahalli', kn: 'ಬೊಮ್ಮನಹಳ್ಳಿ', hi: 'बोम्मनहल्ली', lat: 12.899, lon: 77.633, res: 7, emp: 2, aliases: ['bommanahalli', 'hongasandra', 'kudlu gate', 'begur'] },
  { id: 'sarjapur', en: 'Sarjapur Road', kn: 'ಸರ್ಜಾಪುರ ರಸ್ತೆ', hi: 'सरजापुर रोड', lat: 12.905, lon: 77.695, res: 8, emp: 6, aliases: ['sarjapur', 'sarjapura', 'carmelaram', 'wipro', 'kaikondrahalli', 'ಸರ್ಜಾಪುರ'] },
  { id: 'domlur', en: 'Domlur', kn: 'ದೊಮ್ಮಲೂರು', hi: 'डोमलूर', lat: 12.961, lon: 77.6387, res: 3, emp: 4, aliases: ['domlur', 'embassy golf links', 'egl', 'ದೊಮ್ಮಲೂರ್'] },
  { id: 'hal', en: 'Old Airport Road (HAL)', kn: 'ಹಳೆ ವಿಮಾನ ನಿಲ್ದಾಣ ರಸ್ತೆ', hi: 'ओल्ड एयरपोर्ट रोड', lat: 12.959, lon: 77.668, res: 3, emp: 3, aliases: ['hal', 'old airport road', 'kempfort', 'murugeshpalya', 'ಎಚ್ಎಎಲ್'] },
];

// Corridors group links for reporting ("Silk Board junction is red").
export const CORRIDORS = {
  orrNorth: 'ORR North (Hebbal–KR Puram)',
  orrEast: 'ORR East (KR Puram–Bellandur)',
  silkboard: 'Silk Board junction',
  orrSouth: 'ORR South (Silk Board–Banashankari)',
  hosur: 'Hosur Road / E-City',
  bellary: 'Bellary Road / Hebbal',
  manyata: 'Manyata access',
  whitefield: 'Whitefield roads',
  oldAirport: 'Old Airport Road',
  oldMadras: 'Old Madras Road',
  sarjapur: 'Sarjapur Road',
  central: 'Central Bengaluru',
  west: 'West & South-West',
};

// [from, to, name, corridor, capacity veh/h/direction, free-flow km/h, circuity]
const LINK_SPECS = [
  ['hebbal', 'kalyannagar', 'ORR: Hebbal–Nagawara–Kalyan Nagar', 'orrNorth', 4200, 40],
  ['kalyannagar', 'krpuram', 'ORR: Kalyan Nagar–KR Puram', 'orrNorth', 4200, 40],
  ['krpuram', 'marathahalli', 'ORR: KR Puram–Marathahalli', 'orrEast', 5000, 40],
  ['marathahalli', 'bellandur', 'ORR: Marathahalli–Bellandur', 'orrEast', 5200, 40],
  ['bellandur', 'hsr', 'ORR: Bellandur–Agara–HSR', 'orrEast', 5200, 40],
  ['hsr', 'silkboard', 'ORR: HSR–Silk Board', 'silkboard', 3800, 35],
  ['silkboard', 'jpnagar', 'ORR: Silk Board–BTM–JP Nagar', 'orrSouth', 3600, 35],
  ['jpnagar', 'banashankari', 'ORR: JP Nagar–Banashankari', 'orrSouth', 3400, 35],
  ['hebbal', 'yeshwanthpur', 'ORR: Hebbal–Yeshwanthpur', 'west', 3600, 40],
  ['hebbal', 'manyata', 'ORR: Hebbal–Manyata', 'manyata', 4400, 35],
  ['manyata', 'kalyannagar', 'Nagawara: Manyata–Kalyan Nagar', 'manyata', 3400, 30],
  ['hebbal', 'mgroad', 'Bellary Road: Hebbal–Mekhri–CBD', 'bellary', 4000, 35],
  ['hebbal', 'yelahanka', 'Bellary Road North (Airport Road)', 'bellary', 5000, 55, 1.15],
  ['yelahanka', 'manyata', 'Thanisandra Road: Yelahanka–Manyata', 'manyata', 2000, 35],
  ['silkboard', 'bommanahalli', 'Hosur Road: Silk Board–Bommanahalli', 'silkboard', 5200, 40],
  ['bommanahalli', 'ecity', 'Hosur Road: E-City Elevated Expressway', 'hosur', 6000, 60, 1.15],
  ['silkboard', 'koramangala', 'Hosur Road: Silk Board–Koramangala', 'silkboard', 3800, 30],
  ['koramangala', 'mgroad', 'Hosur Road: Koramangala–Richmond–CBD', 'central', 3200, 25],
  ['koramangala', 'domlur', 'Inner Ring Road: Koramangala–Domlur', 'central', 4000, 35],
  ['domlur', 'indiranagar', 'Inner Ring Road: Domlur–Indiranagar', 'central', 3000, 30],
  ['indiranagar', 'mgroad', 'Old Madras Road: Indiranagar–MG Road', 'central', 3000, 25],
  ['indiranagar', 'krpuram', 'Old Madras Road: Indiranagar–KR Puram', 'oldMadras', 3600, 35],
  ['domlur', 'hal', 'Old Airport Road: Domlur–HAL', 'oldAirport', 3400, 30],
  ['hal', 'marathahalli', 'Old Airport Road: HAL–Marathahalli', 'oldAirport', 3400, 30],
  ['krpuram', 'whitefield', 'Whitefield Road: KR Puram–ITPL', 'whitefield', 3600, 30],
  ['marathahalli', 'whitefield', 'Varthur/ITPL Road: Marathahalli–Whitefield', 'whitefield', 3400, 30],
  ['bellandur', 'sarjapur', 'Sarjapur Road: Bellandur–Carmelaram', 'sarjapur', 2800, 30],
  ['hsr', 'sarjapur', 'Sarjapur Road: Agara–Kaikondrahalli', 'sarjapur', 2600, 30],
  ['koramangala', 'hsr', 'Koramangala–HSR (27th Main)', 'central', 2200, 30],
  ['majestic', 'mgroad', 'CBD: Majestic–MG Road', 'central', 3000, 20],
  ['majestic', 'yeshwanthpur', 'Tumkur Road / West of Chord', 'west', 3400, 30],
  ['majestic', 'jayanagar', 'Lalbagh Road: Majestic–Jayanagar', 'west', 2800, 25],
  ['jayanagar', 'koramangala', 'Jayanagar–Adugodi–Koramangala', 'central', 2600, 25],
  ['jayanagar', 'jpnagar', 'Jayanagar–JP Nagar', 'orrSouth', 2600, 30],
  ['jayanagar', 'banashankari', 'Jayanagar–Banashankari', 'west', 2600, 30],
  ['bommanahalli', 'hsr', 'Bommanahalli–HSR (Kudlu)', 'hosur', 2000, 30],
  ['kalyannagar', 'indiranagar', 'Banaswadi–Indiranagar', 'oldMadras', 2400, 25],
  ['mgroad', 'domlur', 'MG Road–Domlur (Trinity)', 'central', 3200, 25],
  ['yeshwanthpur', 'banashankari', 'Chord Road: Yeshwanthpur–Vijayanagar–Banashankari', 'west', 2800, 30],
  ['silkboard', 'jayanagar', 'BTM–Jayadeva–Jayanagar', 'orrSouth', 2800, 30],
  ['ecity', 'sarjapur', 'Hosa Road–Chandapura link: E-City–Sarjapur', 'hosur', 1800, 35],
];

// Namma Metro lines. Stations are mapped onto the nearest hub; minutes are
// in-vehicle ride times between consecutive hubs. 'future' lines are off by default.
export const METRO_LINES = [
  { id: 'purple', en: 'Purple Line', kn: 'ನೇರಳೆ ಮಾರ್ಗ', hi: 'पर्पल लाइन', color: '#7b3fa0', headway: 5, stops: ['whitefield', 'krpuram', 'indiranagar', 'mgroad', 'majestic'], minutes: [24, 14, 8, 8] },
  { id: 'green', en: 'Green Line', kn: 'ಹಸಿರು ಮಾರ್ಗ', hi: 'ग्रीन लाइन', color: '#2e9e4f', headway: 5, stops: ['yeshwanthpur', 'majestic', 'jayanagar', 'banashankari', 'jpnagar'], minutes: [14, 13, 4, 4] },
  { id: 'yellow', en: 'Yellow Line', kn: 'ಹಳದಿ ಮಾರ್ಗ', hi: 'येलो लाइन', color: '#d4a20b', headway: 12, stops: ['jayanagar', 'silkboard', 'bommanahalli', 'ecity'], minutes: [10, 4, 18] },
  { id: 'blue', en: 'Blue Line (ORR, under construction)', kn: 'ನೀಲಿ ಮಾರ್ಗ', hi: 'ब्लू लाइन', color: '#1f6fd1', headway: 6, future: true, stops: ['silkboard', 'hsr', 'bellandur', 'marathahalli', 'krpuram', 'kalyannagar', 'hebbal'], minutes: [5, 8, 8, 10, 9, 10] },
];

// Walk/feeder minutes from a hub to a metro station hub.
export const METRO_ACCESS = {
  whitefield: [['whitefield', 10]],
  krpuram: [['krpuram', 6]],
  indiranagar: [['indiranagar', 6]],
  mgroad: [['mgroad', 6]],
  majestic: [['majestic', 5]],
  yeshwanthpur: [['yeshwanthpur', 8]],
  jayanagar: [['jayanagar', 8]],
  banashankari: [['banashankari', 8]],
  jpnagar: [['jpnagar', 8]],
  silkboard: [['silkboard', 6]],
  bommanahalli: [['bommanahalli', 8]],
  ecity: [['ecity', 10]],
  hsr: [['silkboard', 14], ['hsr', 8]],
  domlur: [['indiranagar', 12]],
  koramangala: [['silkboard', 16]],
  // Hubs below only get metro access when the Blue Line is switched on.
  bellandur: [['bellandur', 10]],
  marathahalli: [['marathahalli', 8], ['whitefield', 18]],
  kalyannagar: [['kalyannagar', 8]],
  hebbal: [['hebbal', 8]],
  manyata: [['hebbal', 14], ['kalyannagar', 14]],
};

const R = 6371;
export function haversineKm(a, b) {
  const toRad = (d) => (d * Math.PI) / 180;
  const dLat = toRad(b.lat - a.lat);
  const dLon = toRad(b.lon - a.lon);
  const s = Math.sin(dLat / 2) ** 2 + Math.cos(toRad(a.lat)) * Math.cos(toRad(b.lat)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(s));
}

/** Builds the directed network: every spec becomes two directed links. */
export function buildNetwork() {
  const nodeIndex = new Map(NODES.map((n, i) => [n.id, i]));
  const links = [];
  for (const [from, to, name, corridor, cap, speed, circuity = 1.3] of LINK_SPECS) {
    const a = NODES[nodeIndex.get(from)];
    const b = NODES[nodeIndex.get(to)];
    if (!a || !b) throw new Error(`Unknown node in link ${from}-${to}`);
    const km = +(haversineKm(a, b) * circuity).toFixed(2);
    const t0 = (km / speed) * 60; // free-flow minutes
    for (const [u, v] of [[from, to], [to, from]]) {
      links.push({ id: links.length, from: u, to: v, name, corridor, cap, speed, km, t0 });
    }
  }
  const out = new Map(NODES.map((n) => [n.id, []]));
  for (const l of links) out.get(l.from).push(l.id);
  return { nodes: NODES, nodeIndex, links, out, metroLines: METRO_LINES, metroAccess: METRO_ACCESS };
}

export function nodeName(id, lang = 'en') {
  const n = NODES.find((x) => x.id === id);
  if (!n) return id;
  return n[lang] || n.en;
}
