import { test } from 'node:test';
import assert from 'node:assert/strict';
import { understand, parseTimes, detectLang, normalizeDigits } from '../app/core/nlu.js';

const at = (h, m = 0) => h * 60 + m - 360;

test('English trip with arrive-by, flexibility and metro', () => {
  const u = understand('I need to reach Manyata Tech Park by 10am from HSR Layout, flexible by 45 min, ok with metro');
  assert.equal(u.intent, 'plan_commute');
  assert.equal(u.args.origin, 'hsr');
  assert.equal(u.args.destination, 'manyata');
  assert.equal(u.args.arriveBy, at(10));
  assert.equal(u.args.flexMin, 45);
  assert.equal(u.args.metroOk, true);
});

test('Kannada trip with Kannada digits and case suffixes', () => {
  const u = understand('ನಾನು ಎಚ್‌ಎಸ್‌ಆರ್ ಲೇಔಟ್‌ನಿಂದ ಮಾನ್ಯತಾ ಟೆಕ್ ಪಾರ್ಕ್‌ಗೆ ೧೦ ಗಂಟೆಗೆ ತಲುಪಬೇಕು');
  assert.equal(u.lang, 'kn');
  assert.equal(u.args.origin, 'hsr');
  assert.equal(u.args.destination, 'manyata');
  assert.equal(u.args.arriveBy, at(10));
  const v = understand('ಬೆಳ್ಳಂದೂರಿನಿಂದ ಹೆಬ್ಬಾಳಕ್ಕೆ ಹೋಗಬೇಕು, ೮ ಗಂಟೆಗೆ ಹೊರಡುತ್ತೇನೆ');
  assert.equal(v.args.origin, 'bellandur');
  assert.equal(v.args.destination, 'hebbal');
  assert.equal(v.args.departAt, at(8));
});

test('Hindi trip', () => {
  const u = understand('मुझे कोरमंगला से व्हाइटफील्ड सुबह 9:30 बजे तक पहुँचना है, मेट्रो ठीक है');
  assert.equal(u.lang, 'hi');
  assert.equal(u.args.origin, 'koramangala');
  assert.equal(u.args.destination, 'whitefield');
  assert.equal(u.args.arriveBy, at(9, 30));
  assert.equal(u.args.metroOk, true);
});

test('intents: status, incident, policy, brief, help', () => {
  assert.equal(understand('How is traffic at Silk Board right now?').intent, 'corridor_status');
  assert.equal(understand('ಸಿಲ್ಕ್ ಬೋರ್ಡ್ ಬಳಿ ಟ್ರಾಫಿಕ್ ಹೇಗಿದೆ?').intent, 'corridor_status');
  const inc = understand('सिल्क बोर्ड पर बारिश से जलभराव है');
  assert.equal(inc.intent, 'report_incident');
  assert.equal(inc.args.kind, 'flood');
  const pol = understand('We are an employer at Manyata - what if 20% of our employees start early and 10% later?');
  assert.equal(pol.intent, 'employer_policy');
  assert.equal(pol.args.earlyPct, 0.2);
  assert.equal(pol.args.latePct, 0.1);
  assert.equal(understand('Give me the city brief for BTP control room').intent, 'city_brief');
  assert.equal(understand('hello').intent, 'help');
});

test('"hal" does not match inside "Marathahalli"', () => {
  const u = understand('Marathahalli to Whitefield 9am');
  assert.deepEqual(u.args.places, ['marathahalli', 'whitefield']);
});

test('saved home is used when only a destination is given', () => {
  const u = understand('Going to office at Electronic City by 9:30', { home: 'hsr' });
  assert.equal(u.args.origin, 'hsr');
  assert.equal(u.args.destination, 'ecity');
});

test('time parsing edge cases', () => {
  assert.equal(parseTimes('leave at 8.15 am').departAt, at(8, 15));
  assert.equal(parseTimes('reach by 2 pm').arriveBy, at(14));
  assert.equal(parseTimes('30 min flexible').departAt, null);
  assert.equal(parseTimes('साढ़े 8 बजे निकलूँगा').departAt, at(8, 30));
  assert.equal(detectLang('hello'), 'en');
  assert.equal(normalizeDigits('೧೦:೩೦ / १०'), '10:30 / 10');
});
