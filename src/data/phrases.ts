/**
 * Curated phrase packs for the Language & Etiquette Lab.
 * Native text, a simple phonetic reading for English speakers, and local tips.
 */

export type PhraseCategory = 'greetings' | 'transit' | 'dining' | 'emergencies' | 'shopping';

export type Phrase = {
  id: string;
  category: PhraseCategory;
  english: string;
  native: string;
  phonetic: string;
  note?: string;
};

export type PhrasePack = {
  id: string;
  country: string;
  language: string;
  locale: string;
  /** Short line shown under the language selector. */
  intro: string;
  phrases: Phrase[];
  etiquette: {
    dos: string[];
    donts: string[];
  };
  tipping: {
    headline: string;
    detail: string;
  };
};

export const PHRASE_PACKS: PhrasePack[] = [
  {
    id: 'ja',
    country: 'Japan',
    language: 'Japanese',
    locale: 'ja-JP',
    intro: 'A few polite phrases go far. "Sumimasen" is your all-purpose word for excuse me and sorry.',
    phrases: [
      { id: 'ja-hello', category: 'greetings', english: 'Hello / Good afternoon', native: 'こんにちは', phonetic: 'kon-nichi-wa' },
      { id: 'ja-thank-you', category: 'greetings', english: 'Thank you very much', native: 'ありがとうございます', phonetic: 'a-ri-ga-tou go-zai-masu' },
      { id: 'ja-excuse-me', category: 'greetings', english: 'Excuse me / Sorry', native: 'すみません', phonetic: 'su-mi-ma-sen', note: 'Use it to get attention, apologize, or ask for help.' },
      { id: 'ja-station', category: 'transit', english: 'Where is the train station?', native: '駅はどこですか？', phonetic: 'e-ki wa do-ko desu ka' },
      { id: 'ja-ticket', category: 'transit', english: 'One ticket to Kyoto, please', native: '京都まで一枚お願いします', phonetic: 'kyou-to ma-de i-chi-mai o-ne-gai shi-ma-su' },
      { id: 'ja-train', category: 'transit', english: 'Does this train go to Osaka?', native: 'この電車は大阪に行きますか？', phonetic: 'ko-no den-sha wa oo-sa-ka ni i-ki-ma-su ka' },
      { id: 'ja-table', category: 'dining', english: 'A table for two, please', native: '二人です', phonetic: 'fu-ta-ri desu', note: 'Literally "we are two people".' },
      { id: 'ja-menu', category: 'dining', english: 'The menu, please', native: 'メニューをください', phonetic: 'me-nyuu o ku-da-sai' },
      { id: 'ja-bill', category: 'dining', english: 'The bill, please', native: 'お会計お願いします', phonetic: 'o-kai-kei o-ne-gai shi-ma-su' },
      { id: 'ja-help', category: 'emergencies', english: 'Help!', native: '助けて！', phonetic: 'ta-su-ke-te' },
      { id: 'ja-ambulance', category: 'emergencies', english: 'Please call an ambulance', native: '救急車を呼んでください', phonetic: 'kyuu-kyuu-sha o yon-de ku-da-sai' },
      { id: 'ja-lost', category: 'emergencies', english: 'I am lost', native: '道に迷いました', phonetic: 'mi-chi ni ma-yoi-ma-shi-ta' },
      { id: 'ja-price', category: 'shopping', english: 'How much is this?', native: 'これはいくらですか？', phonetic: 'ko-re wa i-ku-ra desu ka' },
      { id: 'ja-card', category: 'shopping', english: 'Can I pay by card?', native: 'カードで払えますか？', phonetic: 'kaa-do de ha-ra-e-ma-su ka' },
    ],
    etiquette: {
      dos: [
        'Bow slightly when you greet someone or say thank you.',
        'Take off your shoes in homes, temples, and traditional inns.',
        'Carry some cash; small shops and shrines often do not take cards.',
        'Say "itadakimasu" before eating and "gochisousama" after the meal.',
      ],
      donts: [
        'Do not tip. It can confuse staff and is not part of the culture.',
        'Do not talk loudly on trains or take phone calls.',
        'Do not stick chopsticks upright in rice.',
        'Do not eat or drink while walking in most neighbourhoods.',
      ],
    },
    tipping: {
      headline: 'No tipping',
      detail: 'Tipping is not expected in Japan. Good service is part of the job. For a private guide or a ryokan stay, a small wrapped gift is a warmer thank-you than cash.',
    },
  },
  {
    id: 'pt',
    country: 'Portugal',
    language: 'Portuguese',
    locale: 'pt-PT',
    intro: 'European Portuguese sounds softer than Brazilian Portuguese. Start with a clear "Bom dia".',
    phrases: [
      { id: 'pt-morning', category: 'greetings', english: 'Good morning', native: 'Bom dia', phonetic: 'bong dee-ah' },
      { id: 'pt-thanks', category: 'greetings', english: 'Thank you', native: 'Obrigado / Obrigada', phonetic: 'oh-bree-gah-doo / oh-bree-gah-dah', note: 'Men say obrigado. Women say obrigada.' },
      { id: 'pt-excuse', category: 'greetings', english: 'Excuse me', native: 'Com licença', phonetic: 'kong lee-sen-sah' },
      { id: 'pt-station', category: 'transit', english: 'Where is the metro station?', native: 'Onde fica a estação de metro?', phonetic: 'on-deh fee-kah ah esh-tah-sowng deh meh-troo' },
      { id: 'pt-ticket', category: 'transit', english: 'A ticket to Porto, please', native: 'Um bilhete para o Porto, por favor', phonetic: 'oong bee-lyeh-teh pah-rah oo por-too, poor fah-vor' },
      { id: 'pt-train', category: 'transit', english: 'Is this the train to Lisbon?', native: 'Este é o comboio para Lisboa?', phonetic: 'esh-teh eh oo kom-boy-oo pah-rah leezh-boh-ah' },
      { id: 'pt-table', category: 'dining', english: 'A table for two, please', native: 'Uma mesa para dois, por favor', phonetic: 'oo-mah meh-zah pah-rah doysh, poor fah-vor' },
      { id: 'pt-menu', category: 'dining', english: 'The menu, please', native: 'O menu, por favor', phonetic: 'oo meh-noo, poor fah-vor' },
      { id: 'pt-bill', category: 'dining', english: 'The bill, please', native: 'A conta, por favor', phonetic: 'ah kon-tah, poor fah-vor' },
      { id: 'pt-help', category: 'emergencies', english: 'Help!', native: 'Socorro!', phonetic: 'soo-koh-roo' },
      { id: 'pt-doctor', category: 'emergencies', english: 'Please call a doctor', native: 'Chame um médico, por favor', phonetic: 'shah-meh oong meh-dee-koo, poor fah-vor' },
      { id: 'pt-lost', category: 'emergencies', english: 'I am lost', native: 'Estou perdido / perdida', phonetic: 'esh-toh per-dee-doo / per-dee-dah', note: 'Men say perdido. Women say perdida.' },
      { id: 'pt-price', category: 'shopping', english: 'How much is this?', native: 'Quanto custa isto?', phonetic: 'kwan-too koosh-tah eesh-too' },
      { id: 'pt-card', category: 'shopping', english: 'Can I pay by card?', native: 'Posso pagar com cartão?', phonetic: 'poh-soo pah-gar kong kar-towng' },
    ],
    etiquette: {
      dos: [
        'Greet shop staff with "Bom dia" or "Boa tarde" when you walk in.',
        'Take your time over meals. Lunch and dinner are long, social events.',
        'Drink coffee standing at the counter like a local.',
        'Say "faz favor" or "por favor" when you ask for something.',
      ],
      donts: [
        'Do not rush service staff; "no rush" is the normal pace.',
        'Do not compare Portugal with Spain. They are different cultures.',
        'Do not wear beach clothes in towns, churches, or restaurants.',
        'Do not assume everyone speaks English outside the main cities.',
      ],
    },
    tipping: {
      headline: '5–10% is kind',
      detail: 'Tipping is optional. In sit-down restaurants, 5–10% for good service is normal. Round up taxi fares and leave small coins for coffee. Many restaurants add a small cover charge for bread and olives, so check the menu first.',
    },
  },
  {
    id: 'es',
    country: 'Spain',
    language: 'Spanish',
    locale: 'es-ES',
    intro: 'Spain eats late. A friendly "Hola" and "Buenos días" opens every door.',
    phrases: [
      { id: 'es-hola', category: 'greetings', english: 'Hello / Good morning', native: 'Hola / Buenos días', phonetic: 'oh-lah / bweh-nos dee-ahs' },
      { id: 'es-thanks', category: 'greetings', english: 'Thank you', native: 'Gracias', phonetic: 'grah-syahs' },
      { id: 'es-excuse', category: 'greetings', english: 'Excuse me', native: 'Perdón', phonetic: 'per-don' },
      { id: 'es-station', category: 'transit', english: 'Where is the station?', native: '¿Dónde está la estación?', phonetic: 'don-deh es-tah lah es-tah-syon' },
      { id: 'es-ticket', category: 'transit', english: 'A ticket to Seville, please', native: 'Un billete a Sevilla, por favor', phonetic: 'oon bee-yeh-teh ah seh-vee-yah, por fah-vor' },
      { id: 'es-bus', category: 'transit', english: 'Does this bus go to the centre?', native: '¿Este autobús va al centro?', phonetic: 'es-teh ow-toh-boos bah al sen-troh' },
      { id: 'es-table', category: 'dining', english: 'A table for two, please', native: 'Una mesa para dos, por favor', phonetic: 'oo-nah meh-sah pah-rah dohs, por fah-vor' },
      { id: 'es-menu', category: 'dining', english: 'The menu, please', native: 'La carta, por favor', phonetic: 'lah kar-tah, por fah-vor' },
      { id: 'es-bill', category: 'dining', english: 'The bill, please', native: 'La cuenta, por favor', phonetic: 'lah kwen-tah, por fah-vor' },
      { id: 'es-help', category: 'emergencies', english: 'Help!', native: '¡Socorro!', phonetic: 'soh-koh-rroh' },
      { id: 'es-ambulance', category: 'emergencies', english: 'Please call an ambulance', native: 'Llame a una ambulancia, por favor', phonetic: 'yah-meh ah oo-nah am-boo-lan-syah, por fah-vor' },
      { id: 'es-lost', category: 'emergencies', english: 'I am lost', native: 'Estoy perdido / perdida', phonetic: 'es-toy per-dee-doh / per-dee-dah', note: 'Men say perdido. Women say perdida.' },
      { id: 'es-price', category: 'shopping', english: 'How much is this?', native: '¿Cuánto cuesta esto?', phonetic: 'kwan-toh kwes-tah es-toh' },
      { id: 'es-card', category: 'shopping', english: 'Can I pay by card?', native: '¿Puedo pagar con tarjeta?', phonetic: 'pweh-doh pah-gar kon tar-heh-tah' },
    ],
    etiquette: {
      dos: [
        'Eat late: lunch around 14:00 and dinner after 21:00.',
        'Share tapas in the middle of the table.',
        'Say "hola" and "buenos días" when you enter a shop or café.',
        'Take a short afternoon break; many small shops close in the siesta hours.',
      ],
      donts: [
        'Do not rush dinner. The table is yours for the evening.',
        'Do not wear beachwear away from the beach.',
        'Do not assume you must order bread or olives; they may be charged.',
        'Do not expect dinner before 20:00 outside tourist areas.',
      ],
    },
    tipping: {
      headline: 'Optional, 5–10%',
      detail: 'Tipping is not required. Leave 5–10% in sit-down restaurants for good service. Round up taxi fares and leave small coins at tapas bars. Service is often included on the bill.',
    },
  },
  {
    id: 'fr',
    country: 'France',
    language: 'French',
    locale: 'fr-FR',
    intro: 'Always start with "Bonjour". It is the key that unlocks friendly service.',
    phrases: [
      { id: 'fr-bonjour', category: 'greetings', english: 'Hello / Good day', native: 'Bonjour', phonetic: 'bon-zhoor' },
      { id: 'fr-thanks', category: 'greetings', english: 'Thank you very much', native: 'Merci beaucoup', phonetic: 'mair-see boh-koo' },
      { id: 'fr-excuse', category: 'greetings', english: 'Excuse me', native: 'Excusez-moi', phonetic: 'eks-kew-zay mwah' },
      { id: 'fr-station', category: 'transit', english: 'Where is the metro station?', native: "Où est la station de métro ?", phonetic: 'oo eh lah stah-syon duh may-troh' },
      { id: 'fr-ticket', category: 'transit', english: 'A ticket to Lyon, please', native: "Un billet pour Lyon, s'il vous plaît", phonetic: 'uh bee-yeh poor lyon, seel voo play' },
      { id: 'fr-train', category: 'transit', english: 'Does this train go to Paris?', native: 'Ce train va-t-il à Paris ?', phonetic: 'suh tran vah-teel ah pah-ree' },
      { id: 'fr-table', category: 'dining', english: 'A table for two, please', native: "Une table pour deux, s'il vous plaît", phonetic: 'ewn tah-bluh poor duh, seel voo play' },
      { id: 'fr-menu', category: 'dining', english: 'The menu, please', native: "Le menu, s'il vous plaît", phonetic: 'luh muh-new, seel voo play' },
      { id: 'fr-bill', category: 'dining', english: 'The bill, please', native: "L'addition, s'il vous plaît", phonetic: 'lah-dee-syon, seel voo play' },
      { id: 'fr-help', category: 'emergencies', english: 'Help!', native: 'Au secours !', phonetic: 'oh suh-koor' },
      { id: 'fr-doctor', category: 'emergencies', english: 'Please call a doctor', native: "Appelez un médecin, s'il vous plaît", phonetic: 'ah-play uh mayd-san, seel voo play' },
      { id: 'fr-lost', category: 'emergencies', english: 'I am lost', native: 'Je suis perdu / perdue', phonetic: 'zhuh swee pair-dew / pair-dew', note: 'Men say perdu. Women say perdue.' },
      { id: 'fr-price', category: 'shopping', english: 'How much is this?', native: 'Combien ça coûte ?', phonetic: 'kom-byan sah koot' },
      { id: 'fr-card', category: 'shopping', english: 'Can I pay by card?', native: 'Puis-je payer par carte ?', phonetic: 'pweezh pay-yay par kart' },
    ],
    etiquette: {
      dos: [
        'Say "Bonjour" to staff before asking a question.',
        'Use "monsieur" and "madame" to address people politely.',
        'Keep your voice low in shops, cafés, and on trains.',
        'Dress smart-casual for dinner and city evenings.',
      ],
      donts: [
        'Do not skip "Bonjour"; it comes across as rude.',
        'Do not ask for big menu changes or substitutions.',
        'Do not expect most shops to open on Sunday.',
        'Do not tip heavily; service is usually included.',
      ],
    },
    tipping: {
      headline: 'Service is included',
      detail: 'By law, service is included in restaurant bills. Leave small change or round up for good service. A 5–10% extra tip is for exceptional care. Tipping taxi drivers is not expected.',
    },
  },
  {
    id: 'it',
    country: 'Italy',
    language: 'Italian',
    locale: 'it-IT',
    intro: 'Food is a serious subject. Ask your server what is good today and enjoy the slow pace.',
    phrases: [
      { id: 'it-morning', category: 'greetings', english: 'Good morning', native: 'Buongiorno', phonetic: 'bwon-jor-noh' },
      { id: 'it-thanks', category: 'greetings', english: 'Thank you', native: 'Grazie', phonetic: 'grah-tsyeh' },
      { id: 'it-excuse', category: 'greetings', english: 'Excuse me', native: 'Mi scusi', phonetic: 'mee skoo-zee' },
      { id: 'it-station', category: 'transit', english: 'Where is the station?', native: "Dov'è la stazione?", phonetic: 'doh-veh lah stah-tsyo-neh' },
      { id: 'it-ticket', category: 'transit', english: 'A ticket to Florence, please', native: 'Un biglietto per Firenze, per favore', phonetic: 'oon bee-lyeh-toh per fee-ren-tseh, per fah-voh-reh' },
      { id: 'it-bus', category: 'transit', english: 'Does this bus go to the centre?', native: 'Questo autobus va in centro?', phonetic: 'kweh-stoh ow-toh-boos vah een chen-troh' },
      { id: 'it-table', category: 'dining', english: 'A table for two, please', native: 'Un tavolo per due, per favore', phonetic: 'oon tah-voh-loh per doo-eh, per fah-voh-reh' },
      { id: 'it-menu', category: 'dining', english: 'The menu, please', native: 'Il menù, per favore', phonetic: 'eel meh-noo, per fah-voh-reh' },
      { id: 'it-bill', category: 'dining', english: 'The bill, please', native: 'Il conto, per favore', phonetic: 'eel kon-toh, per fah-voh-reh' },
      { id: 'it-help', category: 'emergencies', english: 'Help!', native: 'Aiuto!', phonetic: 'ah-yoo-toh' },
      { id: 'it-ambulance', category: 'emergencies', english: 'Please call an ambulance', native: "Chiami un'ambulanza, per favore", phonetic: 'kyah-mee oon am-boo-lan-tsah, per fah-voh-reh' },
      { id: 'it-lost', category: 'emergencies', english: 'I am lost', native: 'Mi sono perso / persa', phonetic: 'mee soh-noh per-soh / per-sah', note: 'Men say perso. Women say persa.' },
      { id: 'it-price', category: 'shopping', english: 'How much is this?', native: 'Quanto costa questo?', phonetic: 'kwan-toh kos-tah kweh-stoh' },
      { id: 'it-card', category: 'shopping', english: 'Can I pay by card?', native: 'Posso pagare con la carta?', phonetic: 'pos-soh pah-gah-reh kon lah kar-tah' },
    ],
    etiquette: {
      dos: [
        'Greet with "Buongiorno" and say "Grazie" when you leave.',
        'Drink your espresso standing at the bar counter.',
        'Cover shoulders and knees in churches and basilicas.',
        'Ask for "coperto" if you want to check the cover charge.',
      ],
      donts: [
        'Do not order a cappuccino after lunch or dinner.',
        'Do not ask for parmesan on seafood pasta.',
        'Do not treat the table as a fast-food seat; linger at meals.',
        'Do not leave big tips; a few euros is plenty.',
      ],
    },
    tipping: {
      headline: 'Small change or 5–10%',
      detail: 'Service is often included, and many restaurants add a small "coperto" cover charge. Leave a few euros or 5–10% for good service. Round up taxi fares. In bars, a small tip is not expected.',
    },
  },
  {
    id: 'th',
    country: 'Thailand',
    language: 'Thai',
    locale: 'th-TH',
    intro: 'Thai adds "krap" for men and "ka" for women at the end of polite phrases. A smile helps too.',
    phrases: [
      { id: 'th-hello', category: 'greetings', english: 'Hello', native: 'สวัสดีครับ / ค่ะ', phonetic: 'sa-wat-dee krap / ka', note: 'Men end with krap. Women end with ka.' },
      { id: 'th-thanks', category: 'greetings', english: 'Thank you', native: 'ขอบคุณครับ / ค่ะ', phonetic: 'khop khun krap / ka' },
      { id: 'th-excuse', category: 'greetings', english: 'Excuse me / Sorry', native: 'ขอโทษครับ / ค่ะ', phonetic: 'kho thot krap / ka' },
      { id: 'th-station', category: 'transit', english: 'Where is the BTS station?', native: 'สถานี BTS อยู่ที่ไหน', phonetic: 'sa-tha-nee BTS yu thee nai' },
      { id: 'th-fare', category: 'transit', english: 'How much is the fare?', native: 'ค่าโดยสารเท่าไหร่', phonetic: 'kha doy-saan thao rai' },
      { id: 'th-stop', category: 'transit', english: 'Please stop here', native: 'จอดที่นี่ครับ / ค่ะ', phonetic: 'jot thee nee krap / ka' },
      { id: 'th-table', category: 'dining', english: 'A table for two, please', native: 'ขอโต๊ะสำหรับสองคน', phonetic: 'kho toh sam-rap song khon' },
      { id: 'th-spicy', category: 'dining', english: 'Not spicy, please', native: 'ไม่เผ็ดครับ / ค่ะ', phonetic: 'mai phet krap / ka' },
      { id: 'th-bill', category: 'dining', english: 'The bill, please', native: 'เช็คบิลครับ / ค่ะ', phonetic: 'chek bin krap / ka' },
      { id: 'th-help', category: 'emergencies', english: 'Help!', native: 'ช่วยด้วย!', phonetic: 'chuai duai' },
      { id: 'th-doctor', category: 'emergencies', english: 'Please call a doctor', native: 'ช่วยเรียกหมอด้วย', phonetic: 'chuai riak mo duai' },
      { id: 'th-lost', category: 'emergencies', english: 'I am lost', native: 'ฉันหลงทาง', phonetic: 'chan long thang' },
      { id: 'th-price', category: 'shopping', english: 'How much is this?', native: 'อันนี้เท่าไหร่', phonetic: 'an nee thao rai' },
      { id: 'th-card', category: 'shopping', english: 'Can I pay by card?', native: 'จ่ายบัตรได้ไหม', phonetic: 'jai bat dai mai' },
    ],
    etiquette: {
      dos: [
        'Use a gentle wai greeting: palms together near the chest with a small bow.',
        'Cover shoulders and knees in temples.',
        'Remove your shoes before entering temples and homes.',
        'Eat with a spoon in your right hand and a fork in your left.',
      ],
      donts: [
        'Do not touch anyone on the head or point your feet at people.',
        'Do not disrespect monks, Buddha images, or the royal family.',
        'Do not hand things to people with your left hand.',
        'Do not raise your voice or show anger in public.',
      ],
    },
    tipping: {
      headline: 'Small tips are welcome',
      detail: 'Tipping is not expected in markets or street stalls. Round up to the nearest 20 baht for taxis. Leave 20–50 baht for spa and hotel staff. At upscale restaurants, 10% for good service is normal.',
    },
  },
];
