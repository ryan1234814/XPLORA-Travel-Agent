import type {
  RadarCategory,
  RadarLevel,
  RadarRegion,
  SeasonalEvent,
} from '../data/festivals';

export const MONTH_NAMES = [
  'January', 'February', 'March', 'April', 'May', 'June',
  'July', 'August', 'September', 'October', 'November', 'December',
];

export const MONTH_SHORT = [
  'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec',
];

export const RADAR_CATEGORIES: RadarCategory[] = ['festival', 'culture', 'music', 'nature'];

export const CATEGORY_LABELS: Record<RadarCategory, string> = {
  festival: 'Festivals & lights',
  culture: 'Culture',
  music: 'Music',
  nature: 'Natural phenomena',
};

export const RADAR_LEVELS: RadarLevel[] = ['low', 'medium', 'high'];

export const LEVEL_LABELS: Record<RadarLevel, string> = {
  low: 'Low',
  medium: 'Medium',
  high: 'High',
};

export type RadarFilters = {
  month: number | 'all';
  region: RadarRegion | 'all';
  category: RadarCategory | 'all';
  crowd: RadarLevel | 'all';
  budget: RadarLevel | 'all';
  query: string;
};

export const DEFAULT_RADAR_FILTERS: RadarFilters = {
  month: 'all',
  region: 'all',
  category: 'all',
  crowd: 'all',
  budget: 'all',
  query: '',
};

/** Months covered by an event window. Handles ranges that wrap past December. */
export function eventMonths(event: Pick<SeasonalEvent, 'startMonth' | 'endMonth'>): number[] {
  const { startMonth, endMonth } = event;
  if (startMonth <= endMonth) {
    const months: number[] = [];
    for (let month = startMonth; month <= endMonth; month += 1) months.push(month);
    return months;
  }
  const months: number[] = [];
  for (let month = startMonth; month <= 12; month += 1) months.push(month);
  for (let month = 1; month <= endMonth; month += 1) months.push(month);
  return months;
}

export function eventActiveInMonth(
  event: Pick<SeasonalEvent, 'startMonth' | 'endMonth'>,
  month: number,
): boolean {
  return eventMonths(event).includes(month);
}

export function eventMatches(event: SeasonalEvent, filters: RadarFilters): boolean {
  if (filters.month !== 'all' && !eventActiveInMonth(event, filters.month)) return false;
  if (filters.region !== 'all' && event.region !== filters.region) return false;
  if (filters.category !== 'all' && event.category !== filters.category) return false;
  if (filters.crowd !== 'all' && event.crowd !== filters.crowd) return false;
  if (filters.budget !== 'all' && event.budget !== filters.budget) return false;
  const query = filters.query.trim().toLowerCase();
  if (query) {
    const haystack = `${event.name} ${event.place} ${event.country} ${event.region} ${event.window} ${event.description}`.toLowerCase();
    if (!haystack.includes(query)) return false;
  }
  return true;
}

export function filterEvents(events: SeasonalEvent[], filters: RadarFilters): SeasonalEvent[] {
  return events.filter((event) => eventMatches(event, filters));
}

/** Order events by the next time their window opens from the current month. */
export function sortByUpcoming(events: SeasonalEvent[], currentMonth: number): SeasonalEvent[] {
  const safeMonth = Math.min(12, Math.max(1, Math.round(currentMonth || 1)));
  return [...events].sort((a, b) => {
    const aDiff = (a.startMonth - safeMonth + 12) % 12;
    const bDiff = (b.startMonth - safeMonth + 12) % 12;
    if (aDiff !== bDiff) return aDiff - bDiff;
    if (a.startMonth !== b.startMonth) return a.startMonth - b.startMonth;
    return a.name.localeCompare(b.name);
  });
}

export function eventsInMonth(events: SeasonalEvent[], month: number): SeasonalEvent[] {
  return events.filter((event) => eventActiveInMonth(event, month));
}

/** Number of events active in each month, January first. */
export function monthEventCounts(events: SeasonalEvent[]): number[] {
  return MONTH_NAMES.map((_, index) => eventsInMonth(events, index + 1).length);
}

export function isFilterActive(filters: RadarFilters): boolean {
  return (
    filters.month !== 'all' ||
    filters.region !== 'all' ||
    filters.category !== 'all' ||
    filters.crowd !== 'all' ||
    filters.budget !== 'all' ||
    filters.query.trim().length > 0
  );
}
