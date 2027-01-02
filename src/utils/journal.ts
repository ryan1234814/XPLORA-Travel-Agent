// Pure helpers for the Travel Journal & Passport (/journal). No DOM / React.
import { haversineKm } from './geo.ts';
import type { GlobeFocus, GlobePoint } from '../components/globeTypes';

export interface JournalEntry {
  id: number;
  destination: string;
  country?: string | null;
  start_date?: string | null;
  end_date?: string | null;
  story?: string | null;
  highlights?: string[] | null;
  rating?: number | null;
  photo_url?: string | null;
  lat?: number | null;
  lng?: number | null;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface JournalDraft {
  destination: string;
  country: string;
  start_date: string;
  end_date: string;
  story: string;
  highlightsText: string;
  rating: number | null;
  photo_url: string;
}

export const EMPTY_JOURNAL_DRAFT: JournalDraft = {
  destination: '',
  country: '',
  start_date: '',
  end_date: '',
  story: '',
  highlightsText: '',
  rating: null,
  photo_url: '',
};

export const MAX_HIGHLIGHTS = 8;
export const MAX_HIGHLIGHT_LENGTH = 200;

/** Only http(s) images may be embedded — blocks javascript:/data: URL tricks. */
export function isSafePhotoUrl(value: string | null | undefined): boolean {
  if (!value) return false;
  if (value.length > 1000) return false;
  try {
    const parsed = new URL(value);
    return (parsed.protocol === 'http:' || parsed.protocol === 'https:') && Boolean(parsed.hostname);
  } catch {
    return false;
  }
}

const ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

export function isValidIsoDate(value: string): boolean {
  if (!ISO_DATE_RE.test(value)) return false;
  const date = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(date.getTime()) && date.toISOString().slice(0, 10) === value;
}

export function parseHighlights(text: string): string[] {
  return text
    .split(/\r?\n|,|;/)
    .map((item) => item.trim().replace(/\s+/g, ' '))
    .filter(Boolean)
    .slice(0, MAX_HIGHLIGHTS)
    .map((item) => item.slice(0, MAX_HIGHLIGHT_LENGTH));
}

/** Returns field -> message map; empty when the draft can be saved. */
export function validateJournalDraft(draft: JournalDraft): Record<string, string> {
  const errors: Record<string, string> = {};
  const destination = draft.destination.trim();
  if (!destination) {
    errors.destination = 'Destination is required.';
  } else if (destination.length > 120) {
    errors.destination = 'Destination must be 120 characters or fewer.';
  }
  if (draft.country.trim().length > 80) {
    errors.country = 'Country must be 80 characters or fewer.';
  }
  if (draft.start_date && !isValidIsoDate(draft.start_date)) {
    errors.start_date = 'Enter a valid start date.';
  }
  if (draft.end_date && !isValidIsoDate(draft.end_date)) {
    errors.end_date = 'Enter a valid end date.';
  }
  if (
    !errors.start_date &&
    !errors.end_date &&
    draft.start_date &&
    draft.end_date &&
    draft.end_date < draft.start_date
  ) {
    errors.end_date = 'End date must be on or after the start date.';
  }
  if (draft.story.length > 4000) {
    errors.story = 'Story must be 4,000 characters or fewer.';
  }
  if (draft.rating !== null && (!Number.isInteger(draft.rating) || draft.rating < 1 || draft.rating > 5)) {
    errors.rating = 'Rating must be between 1 and 5 stars.';
  }
  const rawHighlights = draft.highlightsText
    .split(/\r?\n|,|;/)
    .map((item) => item.trim())
    .filter(Boolean);
  if (rawHighlights.length > MAX_HIGHLIGHTS) {
    errors.highlightsText = `Add up to ${MAX_HIGHLIGHTS} highlights.`;
  } else if (rawHighlights.some((item) => item.length > MAX_HIGHLIGHT_LENGTH)) {
    errors.highlightsText = `Each highlight must be ${MAX_HIGHLIGHT_LENGTH} characters or fewer.`;
  }
  if (draft.photo_url.trim() && !isSafePhotoUrl(draft.photo_url.trim())) {
    errors.photo_url = 'Photo URL must start with http:// or https://';
  }
  return errors;
}

/** Convert a saved entry back into the editable draft shape. */
export function entryToDraft(entry: JournalEntry): JournalDraft {
  return {
    destination: entry.destination || '',
    country: entry.country || '',
    start_date: entry.start_date || '',
    end_date: entry.end_date || '',
    story: entry.story || '',
    highlightsText: (entry.highlights || []).join('\n'),
    rating: typeof entry.rating === 'number' ? entry.rating : null,
    photo_url: entry.photo_url || '',
  };
}

/** Order entries newest-trip-first, falling back to created_at. */
export function sortJournalEntries(entries: JournalEntry[]): JournalEntry[] {
  return [...entries].sort((a, b) => {
    const aDate = a.start_date || (a.created_at ? a.created_at.slice(0, 10) : '');
    const bDate = b.start_date || (b.created_at ? b.created_at.slice(0, 10) : '');
    if (aDate !== bDate) return aDate < bDate ? 1 : -1;
    const aCreated = a.created_at || '';
    const bCreated = b.created_at || '';
    if (aCreated !== bCreated) return aCreated < bCreated ? 1 : -1;
    return b.id - a.id;
  });
}

export interface PassportStamp {
  country: string;
  visits: number;
  years: number[];
  lastVisit: string | null;
  destinations: string[];
}

export interface JournalStats {
  trips: number;
  countries: number;
  days: number;
  distanceKm: number;
  averageRating: number | null;
  stamps: PassportStamp[];
}

function tripDays(entry: JournalEntry): number {
  if (entry.start_date && entry.end_date) {
    const start = Date.parse(`${entry.start_date}T00:00:00Z`);
    const end = Date.parse(`${entry.end_date}T00:00:00Z`);
    if (Number.isFinite(start) && Number.isFinite(end) && end >= start) {
      return Math.round((end - start) / 86_400_000) + 1;
    }
  }
  return entry.start_date ? 1 : 0;
}

function hasCoords(entry: JournalEntry): entry is JournalEntry & { lat: number; lng: number } {
  return (
    typeof entry.lat === 'number' &&
    typeof entry.lng === 'number' &&
    Number.isFinite(entry.lat) &&
    Number.isFinite(entry.lng) &&
    Math.abs(entry.lat) <= 90 &&
    Math.abs(entry.lng) <= 180
  );
}

/** Sum the great-circle legs between consecutive located trips in date order. */
export function totalDistanceKm(entries: JournalEntry[]): number {
  const located = entries
    .filter(hasCoords)
    .slice()
    .sort((a, b) => {
      const aDate = a.start_date || '';
      const bDate = b.start_date || '';
      if (aDate !== bDate) return aDate < bDate ? -1 : 1;
      return a.id - b.id;
    });
  let total = 0;
  for (let i = 1; i < located.length; i += 1) {
    total += haversineKm(
      { lat: located[i - 1].lat, lng: located[i - 1].lng },
      { lat: located[i].lat, lng: located[i].lng },
    );
  }
  return total;
}

export function buildPassportStamps(entries: JournalEntry[]): PassportStamp[] {
  const byCountry = new Map<string, PassportStamp>();
  for (const entry of entries) {
    const country = (entry.country || '').trim() || (entry.destination || '').trim();
    if (!country) continue;
    const key = country.toLowerCase();
    const existing = byCountry.get(key) ?? {
      country,
      visits: 0,
      years: [],
      lastVisit: null,
      destinations: [],
    };
    existing.visits += 1;
    const year = (entry.start_date || entry.created_at || '').slice(0, 4);
    if (/^\d{4}$/.test(year) && !existing.years.includes(Number(year))) {
      existing.years.push(Number(year));
    }
    if (entry.start_date && (!existing.lastVisit || entry.start_date > existing.lastVisit)) {
      existing.lastVisit = entry.start_date;
    }
    if (entry.destination && !existing.destinations.includes(entry.destination)) {
      existing.destinations.push(entry.destination);
    }
    byCountry.set(key, existing);
  }
  return Array.from(byCountry.values()).sort(
    (a, b) => b.visits - a.visits || a.country.localeCompare(b.country),
  );
}

export function computeJournalStats(entries: JournalEntry[]): JournalStats {
  const rated = entries.filter(
    (entry) => typeof entry.rating === 'number' && entry.rating >= 1 && entry.rating <= 5,
  );
  const stamps = buildPassportStamps(entries);
  return {
    trips: entries.length,
    countries: stamps.length,
    days: entries.reduce((sum, entry) => sum + tripDays(entry), 0),
    distanceKm: totalDistanceKm(entries),
    averageRating: rated.length
      ? Math.round((rated.reduce((sum, entry) => sum + (entry.rating as number), 0) / rated.length) * 10) / 10
      : null,
    stamps,
  };
}

export function formatJournalDateRange(start?: string | null, end?: string | null): string {
  const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  const fmt = (value?: string | null) => {
    if (!value || !isValidIsoDate(value)) return '';
    const [y, m, d] = value.split('-').map(Number);
    return `${monthNames[m - 1]} ${d}, ${y}`;
  };
  const s = fmt(start);
  const e = fmt(end);
  if (s && e && s !== e) return `${s} – ${e}`;
  return s || e || 'No dates added';
}

/** Plot every located memory as a pin on the personal globe. */
export function buildJournalGlobe(
  entries: JournalEntry[],
): { points: GlobePoint[]; focus: GlobeFocus | null } {
  const points: GlobePoint[] = [];
  for (const entry of entries) {
    if (!hasCoords(entry)) continue;
    points.push({
      id: `memory-${entry.id}`,
      name: entry.destination,
      lat: entry.lat,
      lng: entry.lng,
      meta: entry.country || undefined,
    });
  }
  if (!points.length) return { points, focus: null };
  const lat = points.reduce((sum, p) => sum + p.lat, 0) / points.length;
  const lng = points.reduce((sum, p) => sum + p.lng, 0) / points.length;
  return {
    points,
    focus: {
      lat: Math.max(-55, Math.min(65, lat)),
      lng,
      key: `journal:${points.map((p) => `${p.lat.toFixed(2)},${p.lng.toFixed(2)}`).join('|')}`,
    },
  };
}
