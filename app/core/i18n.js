// UI strings and agent reply templates: English, ಕನ್ನಡ (Kannada), हिंदी (Hindi).

export const LANGS = [
  { id: 'en', label: 'English', short: 'EN', speech: 'en-IN' },
  { id: 'kn', label: 'ಕನ್ನಡ', short: 'ಕ', speech: 'kn-IN' },
  { id: 'hi', label: 'हिंदी', short: 'हि', speech: 'hi-IN' },
];

const S = {
  en: {
    tagline: 'Coordinated commutes for a city that moves better',
    tabCommuter: 'Commuter',
    tabControl: 'Control Room',
    tabPolicy: 'Policy Lab',
    tabAbout: 'How it works',
    copilotTitle: 'Commute Copilot',
    copilotHint: 'Tell me your trip in English, ಕನ್ನಡ or हिंदी. Example: "HSR Layout to Manyata by 10am, flexible 45 min"',
    send: 'Send',
    speak: 'Speak',
    listen: 'Read aloud',
    placeholder: 'Where are you going, and by when?',
    wallet: 'Flow Credits',
    walletNote: 'Earned by travelling when, where and how it helps everyone. Redeemable for BMTC/Metro passes and partner perks.',
    agentTrace: 'What the agent did',
    yourPlan: 'Your NammaFlow plan',
    usual: 'Your usual',
    recommended: 'Recommended',
    alternatives: 'Other options',
    leave: 'Leave',
    arrive: 'Arrive',
    minutes: 'min',
    credits: 'credits',
    accept: 'Book this slot',
    booked: 'Slot booked',
    privacyNote: 'Private by design: only your hub-to-hub trip and 15-minute slot are used, never your live location.',
    spared: 'Delay spared for others',
    vehMin: 'vehicle-min',
    meets: 'meets your arrival time',
    late: 'later than you asked',
    sent: 'Sent for verification',
    example: 'example',
    modes: { car: 'Drive', pool: 'Carpool', metro: 'Metro' },
    chips: ['HSR Layout to Manyata Tech Park by 10am, flexible 45 min', 'Jayanagar to Electronic City leaving 8:30, metro ok', 'How is traffic at Silk Board at 9?', 'Waterlogging at Silk Board, report it'],
    level: { severe: 'severe congestion', heavy: 'heavy traffic', moderate: 'moderate traffic', free: 'free-flowing' },
    kind: { flood: 'waterlogging', accident: 'an accident', pothole: 'a dangerous pothole', breakdown: 'a vehicle breakdown', blockage: 'a road blockage' },
    reply: {
      help: 'I am your Commute Copilot. Tell me where you are going and by when, and I will find the slot, route or mode that is fastest for you and kindest to the city. Try: "Koramangala to Whitefield by 9:30, metro ok".',
      needPlaces: 'Where are you starting from, and where do you need to go? For example: "HSR Layout to Manyata by 10am".',
      plan: ({ dep, arr, tt, route, udep, utt, credits, others, saved }) =>
        `Leave at ${dep} via ${route} and reach by ${arr} (${tt} min). Leaving at your usual ${udep} would take ${utt} min${saved > 0 ? ` — you save ${saved} min` : ''}. You earn ${credits} Flow Credits for sparing other commuters about ${others} vehicle-minutes of delay.`,
      planMetro: ({ dep, arr, tt, lines, udep, utt, credits }) =>
        `Take the metro (${lines}): leave at ${dep}, reach by ${arr} — ${tt} min door to door, versus ${utt} min driving at ${udep}. One less car on the road earns you ${credits} Flow Credits.`,
      planPool: ({ dep, arr, tt, route, udep, utt, credits }) =>
        `Carpool with a verified colleague on your route: leave at ${dep} via ${route}, reach by ${arr} (${tt} min, including pickup). Driving alone at ${udep}: ${utt} min. You earn ${credits} Flow Credits.`,
      lateWarning: 'Heads-up: even the best option cannot make your arrival time in today\'s conditions — I picked the earliest arrival.',
      status: ({ place, time, level, worst, speed, best }) => `${place} at ${time}: ${level}. Slowest stretch is ${worst} at about ${speed} km/h. Best nearby time to travel: ${best}.`,
      incident: ({ kind, place, count }) =>
        `Thank you. I have logged ${kind} near ${place}${count > 1 ? ` (${count} citizens reported it)` : ''} and sent it to the traffic control room for verification. Once an officer confirms it, NammaFlow re-plans affected trips and alerts commuters.`,
      policy: ({ hub, early, late, wfh, saved, cityPct }) =>
        `If ${hub} moves ${early}% of start times about 1 hour earlier and ${late}% about 1 hour later${wfh ? `, with ${wfh}% working from home` : ''}, its employees save ${saved} min per trip on average and city-wide traffic delay falls ${cityPct}%.`,
      brief: ({ items }) => `Control-room brief: ${items.join(' ')}`,
    },
  },
  kn: {
    tagline: 'ಸುಗಮವಾಗಿ ಸಾಗುವ ನಗರಕ್ಕಾಗಿ ಸಂಯೋಜಿತ ಪ್ರಯಾಣ',
    tabCommuter: 'ಪ್ರಯಾಣಿಕ',
    tabControl: 'ನಿಯಂತ್ರಣ ಕೊಠಡಿ',
    tabPolicy: 'ನೀತಿ ಪ್ರಯೋಗಾಲಯ',
    tabAbout: 'ಹೇಗೆ ಕೆಲಸ ಮಾಡುತ್ತದೆ',
    copilotTitle: 'ಪ್ರಯಾಣ ಸಹಾಯಕ',
    copilotHint: 'ನಿಮ್ಮ ಪ್ರಯಾಣವನ್ನು ಕನ್ನಡ, English ಅಥವಾ हिंदी ಯಲ್ಲಿ ತಿಳಿಸಿ. ಉದಾ: "ಎಚ್‌ಎಸ್‌ಆರ್ ಲೇಔಟ್‌ನಿಂದ ಮಾನ್ಯತಾ ಟೆಕ್ ಪಾರ್ಕ್‌ಗೆ ೧೦ ಗಂಟೆಗೆ ತಲುಪಬೇಕು"',
    send: 'ಕಳುಹಿಸಿ',
    speak: 'ಮಾತನಾಡಿ',
    listen: 'ಓದಿ ಹೇಳಿ',
    placeholder: 'ಎಲ್ಲಿಗೆ ಹೋಗಬೇಕು, ಯಾವಾಗ ತಲುಪಬೇಕು?',
    wallet: 'ಫ್ಲೋ ಕ್ರೆಡಿಟ್‌ಗಳು',
    walletNote: 'ಎಲ್ಲರಿಗೂ ಅನುಕೂಲವಾಗುವ ಸಮಯ, ಮಾರ್ಗ ಮತ್ತು ವಿಧಾನದಲ್ಲಿ ಪ್ರಯಾಣಿಸಿದರೆ ಸಿಗುತ್ತವೆ. BMTC/ಮೆಟ್ರೋ ಪಾಸ್‌ಗಳಿಗೆ ಬಳಸಬಹುದು.',
    agentTrace: 'ಏಜೆಂಟ್ ಏನು ಮಾಡಿತು',
    yourPlan: 'ನಿಮ್ಮ ನಮ್ಮಫ್ಲೋ ಯೋಜನೆ',
    usual: 'ಎಂದಿನಂತೆ',
    recommended: 'ಶಿಫಾರಸು',
    alternatives: 'ಇತರ ಆಯ್ಕೆಗಳು',
    leave: 'ಹೊರಡಿ',
    arrive: 'ತಲುಪಿ',
    minutes: 'ನಿಮಿಷ',
    credits: 'ಕ್ರೆಡಿಟ್',
    accept: 'ಈ ಸಮಯ ಕಾಯ್ದಿರಿಸಿ',
    booked: 'ಕಾಯ್ದಿರಿಸಲಾಗಿದೆ',
    privacyNote: 'ಗೌಪ್ಯತೆ ಮೊದಲು: ನಿಮ್ಮ ಪ್ರದೇಶದಿಂದ ಪ್ರದೇಶಕ್ಕೆ ಪ್ರಯಾಣ ಮತ್ತು 15 ನಿಮಿಷದ ಸಮಯ ಮಾತ್ರ ಬಳಸುತ್ತೇವೆ, ನೇರ ಸ್ಥಳವನ್ನಲ್ಲ.',
    spared: 'ಇತರರಿಗೆ ತಪ್ಪಿದ ವಿಳಂಬ',
    vehMin: 'ವಾಹನ-ನಿಮಿಷ',
    meets: 'ನಿಮ್ಮ ಸಮಯಕ್ಕೆ ತಲುಪುತ್ತೀರಿ',
    late: 'ನೀವು ಕೇಳಿದ ಸಮಯಕ್ಕಿಂತ ತಡ',
    sent: 'ಪರಿಶೀಲನೆಗೆ ಕಳುಹಿಸಲಾಗಿದೆ',
    example: 'ಉದಾಹರಣೆ',
    modes: { car: 'ವಾಹನ', pool: 'ಕಾರ್‌ಪೂಲ್', metro: 'ಮೆಟ್ರೋ' },
    chips: ['ಎಚ್‌ಎಸ್‌ಆರ್ ಲೇಔಟ್‌ನಿಂದ ಮಾನ್ಯತಾ ಟೆಕ್ ಪಾರ್ಕ್‌ಗೆ ೧೦ ಗಂಟೆಗೆ ತಲುಪಬೇಕು', 'ಜಯನಗರದಿಂದ ಎಲೆಕ್ಟ್ರಾನಿಕ್ ಸಿಟಿಗೆ ೮:೩೦ಕ್ಕೆ ಹೊರಡುತ್ತೇನೆ, ಮೆಟ್ರೋ ಸರಿ', 'ಸಿಲ್ಕ್ ಬೋರ್ಡ್ ಬಳಿ ಟ್ರಾಫಿಕ್ ಹೇಗಿದೆ?', 'ಸಿಲ್ಕ್ ಬೋರ್ಡ್ ಬಳಿ ಮಳೆ ನೀರು ನಿಂತಿದೆ'],
    level: { severe: 'ತೀವ್ರ ದಟ್ಟಣೆ', heavy: 'ಹೆಚ್ಚು ದಟ್ಟಣೆ', moderate: 'ಸಾಧಾರಣ ದಟ್ಟಣೆ', free: 'ಸುಗಮ ಸಂಚಾರ' },
    kind: { flood: 'ನೀರು ನಿಲ್ಲುವಿಕೆ', accident: 'ಅಪಘಾತ', pothole: 'ಅಪಾಯಕಾರಿ ಗುಂಡಿ', breakdown: 'ವಾಹನ ಕೆಟ್ಟು ನಿಂತಿರುವುದು', blockage: 'ರಸ್ತೆ ತಡೆ' },
    reply: {
      help: 'ನಾನು ನಿಮ್ಮ ಪ್ರಯಾಣ ಸಹಾಯಕ. ಎಲ್ಲಿಗೆ, ಯಾವಾಗ ತಲುಪಬೇಕು ಎಂದು ತಿಳಿಸಿ — ನಿಮಗೂ ನಗರಕ್ಕೂ ಒಳ್ಳೆಯ ಸಮಯ, ಮಾರ್ಗ ಅಥವಾ ವಿಧಾನವನ್ನು ಹುಡುಕುತ್ತೇನೆ. ಉದಾ: "ಕೋರಮಂಗಲದಿಂದ ವೈಟ್‌ಫೀಲ್ಡ್‌ಗೆ ೯:೩೦ ಒಳಗೆ, ಮೆಟ್ರೋ ಸರಿ".',
      needPlaces: 'ಎಲ್ಲಿಂದ ಹೊರಡುತ್ತೀರಿ, ಎಲ್ಲಿಗೆ ಹೋಗಬೇಕು? ಉದಾ: "ಎಚ್‌ಎಸ್‌ಆರ್ ಲೇಔಟ್‌ನಿಂದ ಮಾನ್ಯತಾಗೆ ೧೦ ಗಂಟೆಗೆ".',
      plan: ({ dep, arr, tt, route, udep, utt, credits, others, saved }) =>
        `${dep}ಕ್ಕೆ ಹೊರಡಿ, ${route} ಮೂಲಕ ${arr}ಕ್ಕೆ ತಲುಪುತ್ತೀರಿ (${tt} ನಿಮಿಷ). ಎಂದಿನಂತೆ ${udep}ಕ್ಕೆ ಹೊರಟರೆ ${utt} ನಿಮಿಷ ಆಗುತ್ತದೆ${saved > 0 ? ` — ${saved} ನಿಮಿಷ ಉಳಿತಾಯ` : ''}. ಇತರ ಪ್ರಯಾಣಿಕರಿಗೆ ಸುಮಾರು ${others} ವಾಹನ-ನಿಮಿಷ ವಿಳಂಬ ತಪ್ಪಿಸಿದ್ದಕ್ಕೆ ${credits} ಫ್ಲೋ ಕ್ರೆಡಿಟ್‌ಗಳು.`,
      planMetro: ({ dep, arr, tt, lines, udep, utt, credits }) =>
        `ಮೆಟ್ರೋ ಬಳಸಿ (${lines}): ${dep}ಕ್ಕೆ ಹೊರಡಿ, ${arr}ಕ್ಕೆ ತಲುಪುತ್ತೀರಿ — ಒಟ್ಟು ${tt} ನಿಮಿಷ. ${udep}ಕ್ಕೆ ವಾಹನದಲ್ಲಿ ಹೋದರೆ ${utt} ನಿಮಿಷ. ರಸ್ತೆಯಲ್ಲಿ ಒಂದು ವಾಹನ ಕಡಿಮೆ — ${credits} ಫ್ಲೋ ಕ್ರೆಡಿಟ್‌ಗಳು.`,
      planPool: ({ dep, arr, tt, route, udep, utt, credits }) =>
        `ನಿಮ್ಮ ಮಾರ್ಗದ ಪರಿಶೀಲಿತ ಸಹೋದ್ಯೋಗಿಯೊಂದಿಗೆ ಕಾರ್‌ಪೂಲ್: ${dep}ಕ್ಕೆ ಹೊರಡಿ, ${route} ಮೂಲಕ ${arr}ಕ್ಕೆ ತಲುಪಿ (${tt} ನಿಮಿಷ). ಒಬ್ಬರೇ ${udep}ಕ್ಕೆ ಹೋದರೆ ${utt} ನಿಮಿಷ. ${credits} ಫ್ಲೋ ಕ್ರೆಡಿಟ್‌ಗಳು.`,
      lateWarning: 'ಗಮನಿಸಿ: ಇಂದಿನ ಪರಿಸ್ಥಿತಿಯಲ್ಲಿ ನಿಮ್ಮ ಸಮಯಕ್ಕೆ ತಲುಪುವುದು ಕಷ್ಟ — ಅತಿ ಬೇಗ ತಲುಪುವ ಆಯ್ಕೆ ನೀಡಿದ್ದೇನೆ.',
      status: ({ place, time, level, worst, speed, best }) => `${time}ಕ್ಕೆ ${place}: ${level}. ಅತ್ಯಂತ ನಿಧಾನ ಭಾಗ ${worst}, ಸುಮಾರು ${speed} ಕಿ.ಮೀ/ಗಂ. ಪ್ರಯಾಣಕ್ಕೆ ಉತ್ತಮ ಸಮಯ: ${best}.`,
      incident: ({ kind, place, count }) =>
        `ಧನ್ಯವಾದಗಳು. ${place} ಬಳಿ ${kind} ಬಗ್ಗೆ ದಾಖಲಿಸಿ${count > 1 ? ` (${count} ನಾಗರಿಕರು ವರದಿ ಮಾಡಿದ್ದಾರೆ)` : ''} ಸಂಚಾರ ನಿಯಂತ್ರಣ ಕೊಠಡಿಗೆ ಪರಿಶೀಲನೆಗೆ ಕಳುಹಿಸಿದ್ದೇನೆ. ಅಧಿಕಾರಿ ದೃಢಪಡಿಸಿದ ನಂತರ ಪ್ರಯಾಣಿಕರಿಗೆ ಹೊಸ ಯೋಜನೆ ಮತ್ತು ಎಚ್ಚರಿಕೆ ಕಳುಹಿಸಲಾಗುತ್ತದೆ.`,
      policy: ({ hub, early, late, wfh, saved, cityPct }) =>
        `${hub} ತನ್ನ ${early}% ಉದ್ಯೋಗಿಗಳ ಕೆಲಸ ಸಮಯವನ್ನು ಸುಮಾರು 1 ಗಂಟೆ ಮುಂಚೆ ಮತ್ತು ${late}% ಅನ್ನು 1 ಗಂಟೆ ತಡವಾಗಿ ಬದಲಿಸಿದರೆ${wfh ? ` (${wfh}% ಮನೆಯಿಂದ ಕೆಲಸ)` : ''}, ಉದ್ಯೋಗಿಗಳು ಪ್ರತಿ ಪ್ರಯಾಣಕ್ಕೆ ಸರಾಸರಿ ${saved} ನಿಮಿಷ ಉಳಿಸುತ್ತಾರೆ, ನಗರದ ಒಟ್ಟು ವಿಳಂಬ ${cityPct}% ಕಡಿಮೆಯಾಗುತ್ತದೆ.`,
      brief: ({ items }) => `ನಿಯಂತ್ರಣ ಕೊಠಡಿ ಸಾರಾಂಶ: ${items.join(' ')}`,
    },
  },
  hi: {
    tagline: 'बेहतर चलते शहर के लिए तालमेल वाला सफ़र',
    tabCommuter: 'यात्री',
    tabControl: 'कंट्रोल रूम',
    tabPolicy: 'नीति लैब',
    tabAbout: 'यह कैसे काम करता है',
    copilotTitle: 'कम्यूट कोपायलट',
    copilotHint: 'अपनी यात्रा हिंदी, English या ಕನ್ನಡ में बताइए. जैसे: "कोरमंगला से व्हाइटफील्ड 9:30 बजे तक पहुँचना है"',
    send: 'भेजें',
    speak: 'बोलें',
    listen: 'सुनें',
    placeholder: 'कहाँ जाना है, कब तक पहुँचना है?',
    wallet: 'फ्लो क्रेडिट',
    walletNote: 'ऐसे समय, रास्ते और साधन से यात्रा करने पर मिलते हैं जो सबके लिए बेहतर हो. BMTC/मेट्रो पास के लिए इस्तेमाल करें.',
    agentTrace: 'एजेंट ने क्या किया',
    yourPlan: 'आपकी नम्माफ्लो योजना',
    usual: 'आम तौर पर',
    recommended: 'सुझाव',
    alternatives: 'अन्य विकल्प',
    leave: 'निकलें',
    arrive: 'पहुँचें',
    minutes: 'मिनट',
    credits: 'क्रेडिट',
    accept: 'यह स्लॉट बुक करें',
    booked: 'स्लॉट बुक हुआ',
    privacyNote: 'निजता सबसे पहले: सिर्फ़ इलाके से इलाके तक की यात्रा और 15 मिनट का स्लॉट, आपकी लाइव लोकेशन नहीं.',
    spared: 'दूसरों की बची देरी',
    vehMin: 'वाहन-मिनट',
    meets: 'आपके समय पर पहुँचेंगे',
    late: 'आपके बताए समय से देर',
    sent: 'जाँच के लिए भेजा गया',
    example: 'उदाहरण',
    modes: { car: 'गाड़ी', pool: 'कारपूल', metro: 'मेट्रो' },
    chips: ['कोरमंगला से व्हाइटफील्ड 9:30 बजे तक पहुँचना है, मेट्रो ठीक है', 'एचएसआर लेआउट से मान्यता टेक पार्क 10 बजे तक', 'सिल्क बोर्ड पर ट्रैफिक कैसा है?', 'सिल्क बोर्ड पर बारिश से जलभराव है'],
    level: { severe: 'भीषण जाम', heavy: 'भारी ट्रैफिक', moderate: 'मध्यम ट्रैफिक', free: 'सुचारू ट्रैफिक' },
    kind: { flood: 'जलभराव', accident: 'दुर्घटना', pothole: 'खतरनाक गड्ढा', breakdown: 'खराब वाहन', blockage: 'रास्ता बंद' },
    reply: {
      help: 'मैं आपका कम्यूट कोपायलट हूँ. बताइए कहाँ और कब तक पहुँचना है — मैं ऐसा समय, रास्ता या साधन ढूँढूँगा जो आपके और शहर दोनों के लिए अच्छा हो. जैसे: "कोरमंगला से व्हाइटफील्ड 9:30 बजे तक, मेट्रो ठीक है".',
      needPlaces: 'आप कहाँ से निकलेंगे और कहाँ जाना है? जैसे: "एचएसआर लेआउट से मान्यता 10 बजे तक".',
      plan: ({ dep, arr, tt, route, udep, utt, credits, others, saved }) =>
        `${dep} बजे निकलें, ${route} होते हुए ${arr} तक पहुँचेंगे (${tt} मिनट). अपने सामान्य समय ${udep} पर निकलने से ${utt} मिनट लगेंगे${saved > 0 ? ` — ${saved} मिनट की बचत` : ''}. दूसरों का लगभग ${others} वाहन-मिनट समय बचाने के लिए आपको ${credits} फ्लो क्रेडिट मिलेंगे.`,
      planMetro: ({ dep, arr, tt, lines, udep, utt, credits }) =>
        `मेट्रो लें (${lines}): ${dep} बजे निकलें, ${arr} तक पहुँचें — कुल ${tt} मिनट. ${udep} पर गाड़ी से ${utt} मिनट. सड़क पर एक गाड़ी कम — ${credits} फ्लो क्रेडिट.`,
      planPool: ({ dep, arr, tt, route, udep, utt, credits }) =>
        `अपने रास्ते के सत्यापित सहकर्मी के साथ कारपूल: ${dep} बजे निकलें, ${route} होते हुए ${arr} तक पहुँचें (${tt} मिनट). अकेले ${udep} पर: ${utt} मिनट. ${credits} फ्लो क्रेडिट.`,
      lateWarning: 'ध्यान दें: आज के हालात में आपके समय पर पहुँचना मुश्किल है — सबसे जल्दी पहुँचने वाला विकल्प चुना है.',
      status: ({ place, time, level, worst, speed, best }) => `${time} पर ${place}: ${level}. सबसे धीमा हिस्सा ${worst}, लगभग ${speed} कि.मी./घंटा. यात्रा का बेहतर समय: ${best}.`,
      incident: ({ kind, place, count }) =>
        `धन्यवाद. ${place} के पास ${kind} दर्ज कर${count > 1 ? ` (${count} नागरिकों ने बताया)` : ''} ट्रैफिक कंट्रोल रूम को जाँच के लिए भेज दिया है. अधिकारी की पुष्टि के बाद यात्रियों को नई योजना और अलर्ट भेजे जाएँगे.`,
      policy: ({ hub, early, late, wfh, saved, cityPct }) =>
        `अगर ${hub} अपने ${early}% कर्मचारियों का समय लगभग 1 घंटा पहले और ${late}% का 1 घंटा बाद कर दे${wfh ? ` (${wfh}% घर से काम)` : ''}, तो कर्मचारी हर यात्रा में औसतन ${saved} मिनट बचाएँगे और शहर में कुल देरी ${cityPct}% घटेगी.`,
      brief: ({ items }) => `कंट्रोल रूम सारांश: ${items.join(' ')}`,
    },
  },
};

export function t(lang, key) {
  const parts = key.split('.');
  let v = S[lang] || S.en;
  let fallback = S.en;
  for (const p of parts) {
    v = v?.[p];
    fallback = fallback?.[p];
  }
  return v ?? fallback;
}

export const STRINGS = S;
