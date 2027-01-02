// Pure helpers for the Destination Compare lab (/compare). No DOM / React.
import type { GlobeFocus, GlobePoint, GlobeRoute } from '../components/globeTypes';

export type CompareBudgetTier = 'Essential' | 'Premier' | 'Elite' | 'Legendary';

export const COMPARE_TIERS: CompareBudgetTier[] = ['Essential', 'Premier', 'Elite', 'Legendary'];

export const COMPARE_MONTHS = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
];

export interface CompareWeather {
  month: number;
  month_name: string;
  avg_high_c: number;
  avg_low_c: number;
  condition: string;
  temperature_label: string;
  rain_index: number;
  summary: string;
}

export interface CompareDailyCost {
  tier: string;
  usd_low: number;
  usd_high: number;
  local_low: number;
  local_high: number;
  symbol: string;
  code: string;
  currency_name: string;
}

export interface CompareDistance {
  from: string;
  km: number;
  flight_hours: number;
}

export interface CompareBestSeason {
  months: number[];
  label: string;
  peak_label: string;
  summary: string;
}

export interface CompareSafety {
  score: number;
  label: string;
}

export interface CompareCrowd {
  level: 'low' | 'medium' | 'high' | string;
  label: string;
  note: string;
}

export interface CompareResult {
  name: string;
  country: string;
  lat: number;
  lng: number;
  currency: { symbol: string; code: string; name: string };
  weather: CompareWeather;
  daily_cost: CompareDailyCost;
  distance: CompareDistance | null;
  best_season: CompareBestSeason;
  safety: CompareSafety;
  crowd: CompareCrowd;
  vibes: string[];
  /** 'atlas' = curated dataset, 'web_search' = live web research on the backend. */
  source?: 'atlas' | 'web_search' | string;
  source_label?: string;
  sources?: Array<{ title: string; url: string }>;
  research_notes?: string[];
}

export interface CompareOrigin {
  name: string;
  country: string;
  lat: number;
  lng: number;
}

export interface CompareHighlights {
  cheapest: string | null;
  closest: string | null;
  calmest: string | null;
  warmest: string | null;
}

export interface CompareResponse {
  month: number;
  month_name: string;
  budget_tier: string;
  origin: CompareOrigin | null;
  results: CompareResult[];
  highlights: CompareHighlights;
  generated_on?: string;
}

export interface CompareCatalogItem {
  name: string;
  country: string;
  lat: number;
  lng: number;
  currency: string;
  vibes: string[];
}

/** Frontend copy of the backend atlas pick-list (used before the catalog call returns). */
export const FALLBACK_DESTINATION_NAMES = [
  'Kyoto', 'Tokyo', 'Santorini', 'Athens', 'Rome', 'Amalfi', 'Lisbon', 'Barcelona',
  'Paris', 'London', 'Reykjavík', 'Marrakech', 'Istanbul', 'Dubai', 'Petra',
  'New Delhi', 'Jaipur', 'Bangkok', 'Bali', 'Singapore', 'Hanoi', 'Seoul',
  'Cape Town', 'Sydney', 'Queenstown', 'New York', 'Mexico City', 'Cusco',
  'Patagonia', 'Banff',
];

/** Validate the picker input before posting to the backend. Returns an error string or null. */
export function validateComparePicks(picks: string[]): string | null {
  const cleaned = picks.map((p) => (p || '').trim()).filter(Boolean);
  if (cleaned.length < 2) return 'Pick at least 2 destinations to compare.';
  if (cleaned.length > 3) return 'Compare up to 3 destinations at once.';
  if (new Set(cleaned.map((p) => p.toLowerCase())).size !== cleaned.length) {
    return 'Each destination must be different.';
  }
  if (cleaned.some((p) => p.length > 80)) return 'Destination names must be 80 characters or fewer.';
  return null;
}

/** Resolve a pick to a catalog entry (case-insensitive, tolerates "City, Country"). */
export function matchDestination(
  query: string,
  catalog: string[],
): string | null {
  const q = (query || '').trim().toLowerCase();
  if (!q) return null;
  const exact = catalog.find((name) => name.toLowerCase() === q);
  if (exact) return exact;
  const first = q.split(',')[0].trim();
  if (!first) return null;
  // Exact match only: any other typed place goes to live web research instead
  // of being silently mapped to a different atlas city.
  return catalog.find((name) => name.toLowerCase() === first) ?? null;
}

export function formatLocalCost(symbol: string, value: number): string {
  const rounded = Math.round(value);
  const formatted = rounded.toLocaleString('en-US');
  return `${symbol}${formatted}`;
}

export function formatUsd(low: number, high: number): string {
  return `$${Math.round(low).toLocaleString('en-US')}–$${Math.round(high).toLocaleString('en-US')}`;
}

export function formatFlightHours(hours: number): string {
  if (!Number.isFinite(hours) || hours <= 0) return '—';
  if (hours < 1) return `${Math.round(hours * 60)} min`;
  const whole = Math.floor(hours);
  const minutes = Math.round((hours - whole) * 60);
  return minutes >= 5 ? `${whole} h ${minutes} min` : `${whole} h`;
}

/** 0..1 ratio used to draw the comparison bars (cheaper/closer = longer bar). */
export function costBarRatio(costUsdLow: number, allCostsUsdLow: number[]): number {
  const valid = allCostsUsdLow.filter((n) => Number.isFinite(n) && n > 0);
  if (!valid.length || !Number.isFinite(costUsdLow) || costUsdLow <= 0) return 0;
  const max = Math.max(...valid);
  return Math.max(0.08, Math.min(1, costUsdLow / max));
}

export function weatherTone(rainIndex: number): string {
  if (rainIndex >= 3) return 'text-negative';
  if (rainIndex === 2) return 'text-ink-soft';
  return 'text-positive';
}

/**
 * Plot the origin and every candidate on the globe, with one arc from the
 * origin to each candidate. Without an origin the cities are pinned without arcs.
 */
export function buildCompareGlobe(
  origin: CompareOrigin | null,
  results: CompareResult[],
): { points: GlobePoint[]; routes: GlobeRoute[]; focus: GlobeFocus | null } {
  const points: GlobePoint[] = [];
  const routes: GlobeRoute[] = [];

  if (origin) {
    points.push({
      id: 'origin',
      name: origin.name,
      lat: origin.lat,
      lng: origin.lng,
      meta: 'Origin',
    });
  }

  results.forEach((result, index) => {
    const id = `candidate-${index}`;
    points.push({
      id,
      name: result.name,
      lat: result.lat,
      lng: result.lng,
      meta: result.country,
    });
    if (origin) {
      routes.push({
        id: `arc-${index}`,
        label: `${origin.name} → ${result.name}`,
        waypoints: [
          { name: origin.name, lat: origin.lat, lng: origin.lng },
          { name: result.name, lat: result.lat, lng: result.lng },
        ],
      });
    }
  });

  if (!points.length) return { points, routes, focus: null };

  const lat = points.reduce((sum, p) => sum + p.lat, 0) / points.length;
  const lng = points.reduce((sum, p) => sum + p.lng, 0) / points.length;
  return {
    points,
    routes,
    focus: {
      lat: Math.max(-55, Math.min(65, lat)),
      lng,
      key: `compare:${points.map((p) => `${p.lat.toFixed(2)},${p.lng.toFixed(2)}`).join('|')}`,
    },
  };
}
