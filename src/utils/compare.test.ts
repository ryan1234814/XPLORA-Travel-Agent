import test from 'node:test';
import assert from 'node:assert/strict';
import {
  FALLBACK_DESTINATION_NAMES,
  buildCompareGlobe,
  costBarRatio,
  formatFlightHours,
  formatLocalCost,
  formatUsd,
  matchDestination,
  validateComparePicks,
  type CompareResult,
} from './compare.ts';

function result(name: string, lat: number, lng: number): CompareResult {
  return {
    name,
    country: 'Testland',
    lat,
    lng,
    currency: { symbol: '$', code: 'USD', name: 'US Dollar' },
    weather: {
      month: 4, month_name: 'April', avg_high_c: 20, avg_low_c: 10,
      condition: 'Mostly dry', temperature_label: 'Mild', rain_index: 1, summary: 'Mild',
    },
    daily_cost: {
      tier: 'Premier', usd_low: 100, usd_high: 140, local_low: 100, local_high: 140,
      symbol: '$', code: 'USD', currency_name: 'US Dollar',
    },
    distance: null,
    best_season: { months: [4], label: 'Apr', peak_label: 'Apr', summary: 'Best in Apr' },
    safety: { score: 4, label: 'Safe' },
    crowd: { level: 'low', label: 'Quiet', note: '' },
    vibes: ['Food'],
  };
}

test('compare pick validation accepts 2-3 unique destinations only', () => {
  assert.equal(validateComparePicks(['Kyoto', 'Lisbon']), null);
  assert.equal(validateComparePicks(['Kyoto', 'Lisbon', 'Rome']), null);
  assert.match(validateComparePicks(['Kyoto']) ?? '', /at least 2/);
  assert.match(validateComparePicks(['Kyoto', 'Lisbon', 'Rome', 'Paris']) ?? '', /up to 3/);
  assert.match(validateComparePicks(['Kyoto', ' kyoto ']) ?? '', /different/);
  assert.match(validateComparePicks(['', '   ']) ?? '', /at least 2/);
});

test('destination matching is case-insensitive and tolerates country suffixes', () => {
  assert.equal(matchDestination('kyoto', FALLBACK_DESTINATION_NAMES), 'Kyoto');
  assert.equal(matchDestination('  Kyoto, Japan ', FALLBACK_DESTINATION_NAMES), 'Kyoto');
  assert.equal(matchDestination('new delhi, india', FALLBACK_DESTINATION_NAMES), 'New Delhi');
  assert.equal(matchDestination('Atlantis', FALLBACK_DESTINATION_NAMES), null);
  // Arbitrary places stay as typed so the backend can research them live.
  assert.equal(matchDestination('Pari', FALLBACK_DESTINATION_NAMES), null);
  assert.equal(matchDestination('Ljubljana', FALLBACK_DESTINATION_NAMES), null);
  assert.equal(matchDestination('', FALLBACK_DESTINATION_NAMES), null);
});

test('cost and travel formatters render readable values', () => {
  assert.equal(formatLocalCost('¥', 12345.6), '¥12,346');
  assert.equal(formatUsd(120, 180.4), '$120–$180');
  assert.equal(formatFlightHours(7.428), '7 h 26 min');
  assert.equal(formatFlightHours(0.5), '30 min');
  assert.equal(formatFlightHours(0), '—');
  assert.equal(formatFlightHours(9), '9 h');
});

test('cost bar ratio stays bounded and proportional', () => {
  assert.equal(costBarRatio(100, [100, 200]), 0.5);
  assert.equal(costBarRatio(200, [100, 200]), 1);
  assert.equal(costBarRatio(1, [100, 200]), 0.08);
  assert.equal(costBarRatio(100, []), 0);
});

test('compare globe pins origin and candidates with arcs from origin', () => {
  const origin = { name: 'New Delhi', country: 'India', lat: 28.6139, lng: 77.209 };
  const results = [result('Kyoto', 35.0116, 135.7681), result('Lisbon', 38.7223, -9.1393)];
  const globe = buildCompareGlobe(origin, results);

  assert.equal(globe.points.length, 3);
  assert.equal(globe.points[0].id, 'origin');
  assert.equal(globe.routes.length, 2);
  assert.equal(globe.routes[0].waypoints[0].name, 'New Delhi');
  assert.equal(globe.routes[0].waypoints[1].name, 'Kyoto');
  assert.equal(globe.routes[1].waypoints[1].name, 'Lisbon');
  assert.ok(globe.focus);
});

test('compare globe skips arcs when no origin is given', () => {
  const results = [result('Kyoto', 35.0116, 135.7681), result('Lisbon', 38.7223, -9.1393)];
  const globe = buildCompareGlobe(null, results);
  assert.equal(globe.points.length, 2);
  assert.equal(globe.routes.length, 0);
  assert.ok(globe.focus);
  assert.deepEqual(buildCompareGlobe(null, []).points, []);
});
