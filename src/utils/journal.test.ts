import test from 'node:test';
import assert from 'node:assert/strict';
import {
  EMPTY_JOURNAL_DRAFT,
  buildJournalGlobe,
  buildPassportStamps,
  computeJournalStats,
  entryToDraft,
  formatJournalDateRange,
  isSafePhotoUrl,
  isValidIsoDate,
  parseHighlights,
  sortJournalEntries,
  totalDistanceKm,
  validateJournalDraft,
  type JournalEntry,
} from './journal.ts';

function entry(overrides: Partial<JournalEntry>): JournalEntry {
  return {
    id: 1,
    destination: 'Kyoto',
    country: 'Japan',
    start_date: '2025-04-01',
    end_date: '2025-04-05',
    story: 'Temple mornings.',
    highlights: ['Fushimi Inari'],
    rating: 5,
    photo_url: null,
    lat: 35.0116,
    lng: 135.7681,
    created_at: '2025-04-06T00:00:00Z',
    ...overrides,
  };
}

test('journal draft validation catches missing fields and bad dates', () => {
  const errors = validateJournalDraft(EMPTY_JOURNAL_DRAFT);
  assert.ok(errors.destination);

  assert.deepEqual(
    validateJournalDraft({
      ...EMPTY_JOURNAL_DRAFT,
      destination: 'Kyoto',
      start_date: '2025-04-01',
      end_date: '2025-04-05',
    }),
    {},
  );

  const badDates = validateJournalDraft({
    ...EMPTY_JOURNAL_DRAFT,
    destination: 'Kyoto',
    start_date: '2025-04-05',
    end_date: '2025-04-01',
  });
  assert.ok(badDates.end_date);

  const badDate = validateJournalDraft({
    ...EMPTY_JOURNAL_DRAFT,
    destination: 'Kyoto',
    start_date: '2025-02-31',
  });
  assert.ok(badDate.start_date);
});

test('photo URLs only allow http and https', () => {
  assert.equal(isSafePhotoUrl('https://example.com/photo.jpg'), true);
  assert.equal(isSafePhotoUrl('http://example.com/a.png'), true);
  assert.equal(isSafePhotoUrl('javascript:alert(1)'), false);
  assert.equal(isSafePhotoUrl('data:image/png;base64,AAAA'), false);
  assert.equal(isSafePhotoUrl('ftp://example.com/a.jpg'), false);
  assert.equal(isSafePhotoUrl(''), false);
  assert.equal(isSafePhotoUrl(null), false);
});

test('journal validation rejects unsafe photo URLs and oversized input', () => {
  const errors = validateJournalDraft({
    ...EMPTY_JOURNAL_DRAFT,
    destination: 'Kyoto',
    photo_url: 'javascript:alert(1)',
    story: 'x'.repeat(4001),
    highlightsText: Array.from({ length: 9 }, (_, i) => `Stop ${i}`).join('\n'),
  });
  assert.ok(errors.photo_url);
  assert.ok(errors.story);
  assert.ok(errors.highlightsText);
});

test('highlights parse commas and new lines with limits', () => {
  assert.deepEqual(parseHighlights('Temples, Food\nHot springs; Sunsets'), [
    'Temples', 'Food', 'Hot springs', 'Sunsets',
  ]);
  assert.equal(parseHighlights(Array.from({ length: 12 }, (_, i) => `h${i}`).join(',')).length, 8);
});

test('ISO date helper accepts real dates only', () => {
  assert.equal(isValidIsoDate('2025-12-31'), true);
  assert.equal(isValidIsoDate('2024-02-29'), true);
  assert.equal(isValidIsoDate('2025-02-29'), false);
  assert.equal(isValidIsoDate('31-12-2025'), false);
});

test('journal stats compute trips, countries, days and rating', () => {
  const entries = [
    entry({ id: 1, destination: 'Kyoto', country: 'Japan', start_date: '2025-04-01', end_date: '2025-04-05', rating: 5 }),
    entry({ id: 2, destination: 'Tokyo', country: 'Japan', start_date: '2025-04-06', end_date: '2025-04-08', rating: 4, lat: 35.6762, lng: 139.6503 }),
    entry({ id: 3, destination: 'Lisbon', country: 'Portugal', start_date: '2024-09-10', end_date: '2024-09-12', rating: 5, lat: 38.7223, lng: -9.1393 }),
  ];
  const stats = computeJournalStats(entries);
  assert.equal(stats.trips, 3);
  assert.equal(stats.countries, 2);
  assert.equal(stats.days, 5 + 3 + 3);
  assert.equal(stats.averageRating, 4.7);
  assert.equal(stats.stamps.length, 2);
  assert.equal(stats.stamps.find((s) => s.country === 'Japan')?.visits, 2);
});

test('passport stamps collect years and last visit per country', () => {
  const stamps = buildPassportStamps([
    entry({ id: 1, country: 'Japan', start_date: '2024-04-01' }),
    entry({ id: 2, country: 'Japan', start_date: '2025-11-10', destination: 'Tokyo' }),
    entry({ id: 3, country: '', destination: 'Marrakech' }),
  ]);
  const japan = stamps.find((s) => s.country === 'Japan');
  assert.deepEqual(japan?.years, [2024, 2025]);
  assert.equal(japan?.lastVisit, '2025-11-10');
  assert.equal(japan?.visits, 2);
  assert.ok(stamps.some((s) => s.country === 'Marrakech'));
});

test('total distance sums great-circle legs in date order', () => {
  const entries = [
    entry({ id: 1, start_date: '2025-04-01', lat: 35.0116, lng: 135.7681 }),
    entry({ id: 2, start_date: '2025-04-06', lat: 35.6762, lng: 139.6503 }),
    entry({ id: 3, start_date: '2025-01-01', lat: null, lng: null }),
  ];
  const km = totalDistanceKm(entries);
  assert.ok(km > 300 && km < 450, `expected ~360 km, got ${km}`);
  assert.equal(totalDistanceKm([entry({ lat: null, lng: null })]), 0);
});

test('journal entries sort newest trip first and round-trip to a draft', () => {
  const sorted = sortJournalEntries([
    entry({ id: 1, start_date: '2024-01-01' }),
    entry({ id: 2, start_date: '2025-05-01' }),
    entry({ id: 3, start_date: null, created_at: '2025-06-01T00:00:00Z' }),
  ]);
  assert.deepEqual(sorted.map((e) => e.id), [3, 2, 1]);

  const draft = entryToDraft(entry({ highlights: ['A', 'B'], rating: 4 }));
  assert.equal(draft.highlightsText, 'A\nB');
  assert.equal(draft.rating, 4);
});

test('date range formatting and personal globe pins', () => {
  assert.equal(formatJournalDateRange('2025-04-01', '2025-04-05'), 'Apr 1, 2025 – Apr 5, 2025');
  assert.equal(formatJournalDateRange('2025-04-01', null), 'Apr 1, 2025');
  assert.equal(formatJournalDateRange(null, null), 'No dates added');

  const globe = buildJournalGlobe([
    entry({ id: 1, destination: 'Kyoto', lat: 35.0116, lng: 135.7681 }),
    entry({ id: 2, destination: 'Unknown', lat: null, lng: null }),
  ]);
  assert.equal(globe.points.length, 1);
  assert.equal(globe.points[0].id, 'memory-1');
  assert.ok(globe.focus);
  assert.equal(buildJournalGlobe([]).focus, null);
});
