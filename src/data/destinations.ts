export type Destination = {
  name: string;
  country: string;
  slug: string;
  blurb: string;
  lat: number;
  lng: number;
  credit: { author: string; license: string; href: string };
};

/** Real, openly-licensed photography (Wikimedia Commons). */
export const DESTINATIONS: Destination[] = [
  {
    name: 'Kyoto',
    country: 'Japan',
    slug: 'kyoto',
    lat: 35.0116,
    lng: 135.7681,
    blurb: 'Lantern-lit lanes, temple mornings',
    credit: { author: '663highland', license: 'CC BY 2.5', href: 'https://commons.wikimedia.org/wiki/File:150124_At_Yasakakamimachi_Kyoto_Japan01n.jpg' },
  },
  {
    name: 'Santorini',
    country: 'Greece',
    slug: 'santorini',
    lat: 36.4618,
    lng: 25.3753,
    blurb: 'Caldera sunsets and whitewashed cliffs',
    credit: { author: 'Giles Laurent', license: 'CC BY-SA 4.0', href: 'https://commons.wikimedia.org/wiki/File:1000_Three_domes_of_Oia_in_Santorini_Photo_by_Giles_Laurent.jpg' },
  },
  {
    name: 'Patagonia',
    country: 'Chile',
    slug: 'patagonia',
    lat: -50.9423,
    lng: -73.4068,
    blurb: 'Granite towers over glacial water',
    credit: { author: 'Winky', license: 'CC BY 2.0', href: 'https://commons.wikimedia.org/wiki/File:A_view_towards_Torres_Del_Paine.jpg' },
  },
  {
    name: 'Tokyo',
    country: 'Japan',
    slug: 'tokyo',
    lat: 35.6762,
    lng: 139.6503,
    blurb: 'Neon crossings, quiet shrines',
    credit: { author: 'David Kernan', license: 'CC BY 4.0', href: 'https://commons.wikimedia.org/wiki/File:Shibuya_Crossing,_Aerial.jpg' },
  },
  {
    name: 'Petra',
    country: 'Jordan',
    slug: 'petra',
    lat: 30.3285,
    lng: 35.4444,
    blurb: 'A rose-red city carved into rock',
    credit: { author: 'Vyacheslav Argenberg', license: 'CC BY 4.0', href: 'https://commons.wikimedia.org/wiki/File:Al-Khazneh,_Petra,_Jordan.jpg' },
  },
  {
    name: 'Amalfi',
    country: 'Italy',
    slug: 'amalfi',
    lat: 40.634,
    lng: 14.6027,
    blurb: 'Lemon groves above a cobalt sea',
    credit: { author: 'Wiki.Bianco', license: 'CC BY-SA 4.0', href: 'https://commons.wikimedia.org/wiki/File:Amalfi_Coast_(Positano).jpg' },
  },
  {
    name: 'Marrakech',
    country: 'Morocco',
    slug: 'marrakech',
    lat: 31.6295,
    lng: -7.9811,
    blurb: 'Spice markets and courtyard riads',
    credit: { author: 'David Broad', license: 'CC BY 3.0', href: 'https://commons.wikimedia.org/wiki/File:Medina_souk,_Marrakech,_Morocco_-_panoramio.jpg' },
  },
  {
    name: 'Lisbon',
    country: 'Portugal',
    slug: 'lisbon',
    lat: 38.7223,
    lng: -9.1393,
    blurb: 'Tiled facades and tram-lined hills',
    credit: { author: 'Sharon Hahn Darlin', license: 'CC BY 2.0', href: 'https://commons.wikimedia.org/wiki/File:Alfama,_Lisbon,_Portugal_July_2021_-_Tram.jpg' },
  },
  {
    name: 'Banff',
    country: 'Canada',
    slug: 'banff',
    lat: 51.1784,
    lng: -115.5708,
    blurb: 'Turquoise lakes under the Rockies',
    credit: { author: 'Chensiyuan', license: 'CC BY-SA 4.0', href: 'https://commons.wikimedia.org/wiki/File:1_moraine_lake_pano_2019.jpg' },
  },
  {
    name: 'Hanoi',
    country: 'Vietnam',
    slug: 'hanoi',
    lat: 21.0278,
    lng: 105.8342,
    blurb: 'Old-quarter bustle, lakeside calm',
    credit: { author: 'Mig Gilbert', license: 'CC BY-SA 2.0', href: 'https://commons.wikimedia.org/wiki/File:Hanoi_Old_Quarter_(40267872341).jpg' },
  },
  {
    name: 'Queenstown',
    country: 'New Zealand',
    slug: 'queenstown',
    lat: -45.0312,
    lng: 168.6626,
    blurb: 'Alpine lakes and adventure trails',
    credit: { author: 'Bernard Spragg', license: 'CC0', href: 'https://commons.wikimedia.org/wiki/File:Lake_front_Queenstown_NZ_FZ200_(14554684996).jpg' },
  },
  {
    name: 'Reykjavík',
    country: 'Iceland',
    slug: 'reykjavik',
    lat: 64.1466,
    lng: -21.9426,
    blurb: 'Waterfalls, lava fields, northern light',
    credit: { author: 'Diego Delso', license: 'CC BY-SA 4.0', href: 'https://commons.wikimedia.org/wiki/File:Cascada_Dynjandi,_Vestfir%C3%B0ir,_Islandia,_2014-08-14,_DD_136-138_HDR.JPG' },
  },
];

/** Hero reel: five contrasting landscapes from the destinations above. */
export const HERO_SLUGS = ['kyoto', 'santorini', 'patagonia', 'tokyo', 'reykjavik'];

export const HERO_PLACES = HERO_SLUGS
  .map((slug) => DESTINATIONS.find((d) => d.slug === slug))
  .filter((d): d is Destination => Boolean(d));

export type JourneyWaypoint = {
  name: string;
  lat: number;
  lng: number;
};

export type SampleJourney = {
  id: string;
  label: string;
  summary: string;
  mode: string;
  waypoints: JourneyWaypoint[];
};

/** Preview journeys drawn on the landing globe. London is kept as a waypoint only. */
export const SAMPLE_JOURNEYS: SampleJourney[] = [
  {
    id: 'western-med',
    label: 'London → Barcelona',
    summary: 'A rail-and-ferry run through Paris to the Mediterranean.',
    mode: 'Rail + ferry',
    waypoints: [
      { name: 'London', lat: 51.5072, lng: -0.1276 },
      { name: 'Paris', lat: 48.8566, lng: 2.3522 },
      { name: 'Barcelona', lat: 41.3874, lng: 2.1686 },
    ],
  },
  {
    id: 'japan',
    label: 'Tokyo → Kyoto',
    summary: 'Neon crossings give way to temple lanes on the Tokaido line.',
    mode: 'Rail',
    waypoints: [
      { name: 'Tokyo', lat: 35.6762, lng: 139.6503 },
      { name: 'Kyoto', lat: 35.0116, lng: 135.7681 },
    ],
  },
  {
    id: 'aegean',
    label: 'Amalfi → Santorini',
    summary: 'Cliffside lemon groves across the Aegean to caldera sunsets.',
    mode: 'Ferry + flight',
    waypoints: [
      { name: 'Amalfi', lat: 40.634, lng: 14.6027 },
      { name: 'Santorini', lat: 36.4618, lng: 25.3753 },
    ],
  },
];

/**
 * Small local gazetteer for instant lookups before any network geocoding.
 * Keys are lowercase city names, matched against the first comma-separated part.
 */
export const PLACE_GAZETTEER: Record<string, { lat: number; lng: number; name: string }> = {
  london: { lat: 51.5072, lng: -0.1276, name: 'London' },
  paris: { lat: 48.8566, lng: 2.3522, name: 'Paris' },
  barcelona: { lat: 41.3874, lng: 2.1686, name: 'Barcelona' },
  rome: { lat: 41.9028, lng: 12.4964, name: 'Rome' },
  venice: { lat: 45.4408, lng: 12.3155, name: 'Venice' },
  florence: { lat: 43.7696, lng: 11.2558, name: 'Florence' },
  madrid: { lat: 40.4168, lng: -3.7038, name: 'Madrid' },
  seville: { lat: 37.3891, lng: -5.9845, name: 'Seville' },
  athens: { lat: 37.9838, lng: 23.7275, name: 'Athens' },
  istanbul: { lat: 41.0082, lng: 28.9784, name: 'Istanbul' },
  cairo: { lat: 30.0444, lng: 31.2357, name: 'Cairo' },
  dubai: { lat: 25.2048, lng: 55.2708, name: 'Dubai' },
  'new delhi': { lat: 28.6139, lng: 77.209, name: 'New Delhi' },
  delhi: { lat: 28.6139, lng: 77.209, name: 'Delhi' },
  mumbai: { lat: 19.076, lng: 72.8777, name: 'Mumbai' },
  bangkok: { lat: 13.7563, lng: 100.5018, name: 'Bangkok' },
  singapore: { lat: 1.3521, lng: 103.8198, name: 'Singapore' },
  bali: { lat: -8.4095, lng: 115.1889, name: 'Bali' },
  sydney: { lat: -33.8688, lng: 151.2093, name: 'Sydney' },
  melbourne: { lat: -37.8136, lng: 144.9631, name: 'Melbourne' },
  auckland: { lat: -36.8509, lng: 174.7645, name: 'Auckland' },
  'cape town': { lat: -33.9249, lng: 18.4241, name: 'Cape Town' },
  nairobi: { lat: -1.2921, lng: 36.8219, name: 'Nairobi' },
  'new york': { lat: 40.7128, lng: -74.006, name: 'New York' },
  'san francisco': { lat: 37.7749, lng: -122.4194, name: 'San Francisco' },
  'los angeles': { lat: 34.0522, lng: -118.2437, name: 'Los Angeles' },
  vancouver: { lat: 49.2827, lng: -123.1207, name: 'Vancouver' },
  mexico: { lat: 19.4326, lng: -99.1332, name: 'Mexico City' },
  'mexico city': { lat: 19.4326, lng: -99.1332, name: 'Mexico City' },
  lima: { lat: -12.0464, lng: -77.0428, name: 'Lima' },
  cusco: { lat: -13.5319, lng: -71.9675, name: 'Cusco' },
  'buenos aires': { lat: -34.6037, lng: -58.3816, name: 'Buenos Aires' },
  'rio de janeiro': { lat: -22.9068, lng: -43.1729, name: 'Rio de Janeiro' },
  santiago: { lat: -33.4489, lng: -70.6693, name: 'Santiago' },
  osaka: { lat: 34.6937, lng: 135.5023, name: 'Osaka' },
  seoul: { lat: 37.5665, lng: 126.978, name: 'Seoul' },
  beijing: { lat: 39.9042, lng: 116.4074, name: 'Beijing' },
  shanghai: { lat: 31.2304, lng: 121.4737, name: 'Shanghai' },
  hongkong: { lat: 22.3193, lng: 114.1694, name: 'Hong Kong' },
  'hong kong': { lat: 22.3193, lng: 114.1694, name: 'Hong Kong' },
};

for (const destination of DESTINATIONS) {
  PLACE_GAZETTEER[destination.name.toLowerCase()] = {
    lat: destination.lat,
    lng: destination.lng,
    name: destination.name,
  };
  PLACE_GAZETTEER[destination.slug] = {
    lat: destination.lat,
    lng: destination.lng,
    name: destination.name,
  };
}

export function lookupCoordinate(query: string): { lat: number; lng: number; name: string } | null {
  if (!query) return null;
  const normalized = query.trim().toLowerCase();
  if (PLACE_GAZETTEER[normalized]) return PLACE_GAZETTEER[normalized];
  // Try each comma-separated fragment, so "Kyoto, Japan" resolves to Kyoto.
  for (const part of normalized.split(',')) {
    const key = part.trim();
    if (key && PLACE_GAZETTEER[key]) return PLACE_GAZETTEER[key];
    // Also try dropping trailing country words for known cities like "Reykjavik, Iceland".
    if (key) {
      const found = Object.keys(PLACE_GAZETTEER).find(
        (candidate) => candidate.length > 3 && key.startsWith(candidate),
      );
      if (found) return PLACE_GAZETTEER[found];
    }
  }
  return null;
}
