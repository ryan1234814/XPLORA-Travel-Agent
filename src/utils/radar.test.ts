import test from 'node:test';
import assert from 'node:assert/strict';
import { RADAR_REGIONS, SEASONAL_EVENTS, type SeasonalEvent } from '../data/festivals.ts';
import {
  DEFAULT_RADAR_FILTERS,
  MONTH_NAMES,
  RADAR_CATEGORIES,
  RADAR_LEVELS,
  eventActiveInMonth,
  eventMonths,
  eventsInMonth,
  filterEvents,
  isFilterActive,
  monthEventCounts,
  sortByUpcoming,
} from './radar.ts';

test('single-month events cover only that month', () => {
  const event = { startMonth: 4, endMonth: 4 };
  assert.deepEqual(eventMonths(event), [4]);
  assert.equal(eventActiveInMonth(event, 4), true);
  assert.equal(eventActiveInMonth(event, 5), false);
});

test('year-wrapping windows cover both ends of the year', () => {
  const aurora = { startMonth: 9, endMonth: 3 };
  assert.deepEqual(eventMonths(aurora), [9, 10, 11, 12, 1, 2, 3]);
  assert.equal(eventActiveInMonth(aurora, 1), true);
  assert.equal(eventActiveInMonth(aurora, 12), true);
  assert.equal(eventActiveInMonth(aurora, 6), false);
});

test('filterEvents combines month, region, crowd, budget, category and query', () => {
  const byMonth = filterEvents(SEASONAL_EVENTS, { ...DEFAULT_RADAR_FILTERS, month: 4 });
  assert.ok(byMonth.length > 0);
  assert.ok(byMonth.every((event) => eventActiveInMonth(event, 4)));

  const combined = filterEvents(SEASONAL_EVENTS, {
    ...DEFAULT_RADAR_FILTERS,
    region: 'Europe',
    crowd: 'high',
    budget: 'high',
  });
  assert.ok(combined.length > 0);
  assert.ok(combined.every((event) => event.region === 'Europe' && event.crowd === 'high' && event.budget === 'high'));

  const byQuery = filterEvents(SEASONAL_EVENTS, { ...DEFAULT_RADAR_FILTERS, query: 'kyoto' });
  assert.ok(byQuery.some((event) => event.id === 'gion-matsuri'));
  assert.ok(byQuery.every((event) => `${event.name} ${event.place} ${event.country}`.toLowerCase().includes('kyoto')));

  const none = filterEvents(SEASONAL_EVENTS, {
    ...DEFAULT_RADAR_FILTERS,
    region: 'Oceania',
    category: 'nature',
    crowd: 'high',
  });
  assert.equal(none.length, 0);
});

test('sortByUpcoming starts with events soonest from the current month', () => {
  const sorted = sortByUpcoming(SEASONAL_EVENTS, 7);
  assert.ok(sorted.length === SEASONAL_EVENTS.length);
  assert.equal(sorted[0].startMonth, 7);
  const rank = (start: number) => (start - 7 + 12) % 12;
  for (let i = 1; i < sorted.length; i += 1) {
    assert.ok(rank(sorted[i - 1].startMonth) <= rank(sorted[i].startMonth));
  }

  const fromJanuary = sortByUpcoming(SEASONAL_EVENTS, 1);
  assert.equal(fromJanuary[0].startMonth, 1);
});

test('monthEventCounts and eventsInMonth agree for every month', () => {
  const counts = monthEventCounts(SEASONAL_EVENTS);
  assert.equal(counts.length, MONTH_NAMES.length);
  counts.forEach((count, index) => {
    assert.equal(eventsInMonth(SEASONAL_EVENTS, index + 1).length, count);
    assert.ok(count > 0, `${MONTH_NAMES[index]} has at least one event`);
  });
});

test('isFilterActive detects any selected filter or query', () => {
  assert.equal(isFilterActive(DEFAULT_RADAR_FILTERS), false);
  assert.equal(isFilterActive({ ...DEFAULT_RADAR_FILTERS, month: 7 }), true);
  assert.equal(isFilterActive({ ...DEFAULT_RADAR_FILTERS, region: 'Asia' }), true);
  assert.equal(isFilterActive({ ...DEFAULT_RADAR_FILTERS, query: ' jazz ' }), true);
});

test('seed dataset is complete and well formed', () => {
  const ids = new Set<string>();
  for (const event of SEASONAL_EVENTS as SeasonalEvent[]) {
    assert.ok(!ids.has(event.id), `duplicate id ${event.id}`);
    ids.add(event.id);
    assert.ok(event.name.trim().length > 0);
    assert.ok(event.startMonth >= 1 && event.startMonth <= 12, `${event.id} start month`);
    assert.ok(event.endMonth >= 1 && event.endMonth <= 12, `${event.id} end month`);
    assert.ok(RADAR_REGIONS.includes(event.region), `${event.id} region`);
    assert.ok(RADAR_CATEGORIES.includes(event.category), `${event.id} category`);
    assert.ok(RADAR_LEVELS.includes(event.crowd), `${event.id} crowd`);
    assert.ok(RADAR_LEVELS.includes(event.budget), `${event.id} budget`);
    assert.ok(event.priceNote.trim().length > 0, `${event.id} price note`);
    assert.ok(event.shoulder.trim().length > 0, `${event.id} shoulder alternative`);
  }
  for (const region of RADAR_REGIONS) {
    assert.ok(SEASONAL_EVENTS.some((event) => event.region === region), `has events for ${region}`);
  }
  for (const category of RADAR_CATEGORIES) {
    assert.ok(SEASONAL_EVENTS.some((event) => event.category === category), `has events for ${category}`);
  }
});
