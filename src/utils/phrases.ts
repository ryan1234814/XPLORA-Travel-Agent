import type { Phrase, PhraseCategory, PhrasePack } from '../data/phrases';

export const PHRASE_CATEGORY_ORDER: PhraseCategory[] = [
  'greetings',
  'transit',
  'dining',
  'emergencies',
  'shopping',
];

export const CATEGORY_LABELS: Record<PhraseCategory, string> = {
  greetings: 'Polite Greetings',
  transit: 'Transit',
  dining: 'Dining',
  emergencies: 'Emergencies',
  shopping: 'Shopping',
};

export type PhraseFilter = 'all' | PhraseCategory;

export function filterPhrases(phrases: Phrase[], filter: PhraseFilter): Phrase[] {
  if (filter === 'all') return phrases;
  return phrases.filter((phrase) => phrase.category === filter);
}

export type BookmarkMap = Record<string, string[]>;

const STORAGE_KEY = 'xplora.phraseCheatSheet.v1';

export function loadBookmarks(): BookmarkMap {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return {};
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    const result: BookmarkMap = {};
    for (const [packId, ids] of Object.entries(parsed as Record<string, unknown>)) {
      if (Array.isArray(ids)) {
        const clean = ids.filter((id): id is string => typeof id === 'string');
        if (clean.length > 0) result[packId] = clean;
      }
    }
    return result;
  } catch {
    return {};
  }
}

export function saveBookmarks(map: BookmarkMap): void {
  try {
    if (typeof window === 'undefined' || !window.localStorage) return;
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(map));
  } catch {
    // Private mode or full storage: bookmarks still work for this session.
  }
}

export function isBookmarked(map: BookmarkMap, packId: string, phraseId: string): boolean {
  return (map[packId] ?? []).includes(phraseId);
}

/** Return a new map with the phrase added or removed (never mutates the input). */
export function toggleBookmark(map: BookmarkMap, packId: string, phraseId: string): BookmarkMap {
  const current = map[packId] ?? [];
  const next = current.includes(phraseId)
    ? current.filter((id) => id !== phraseId)
    : [...current, phraseId];
  const copy: BookmarkMap = { ...map };
  if (next.length === 0) delete copy[packId];
  else copy[packId] = next;
  return copy;
}

export function countBookmarks(map: BookmarkMap): number {
  return Object.values(map).reduce((sum, ids) => sum + ids.length, 0);
}

export function resolvePack(packs: PhrasePack[], id: string | null | undefined): PhrasePack {
  if (!packs || packs.length === 0) throw new Error('No phrase packs available');
  return packs.find((pack) => pack.id === id) ?? packs[0];
}

export function parseCheatSheetMode(params: URLSearchParams | string): boolean {
  const search = typeof params === 'string' ? new URLSearchParams(params) : params;
  return search.get('sheet') === '1';
}

/** Shareable, bookmarkable link that opens the cheat sheet for one language. */
export function cheatSheetPath(packId: string): string {
  return `/phrases?lang=${encodeURIComponent(packId)}&sheet=1`;
}
