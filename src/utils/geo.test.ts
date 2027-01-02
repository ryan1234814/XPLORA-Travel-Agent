import test from 'node:test';
import assert from 'node:assert/strict';
import {
  bearingDegrees,
  formatCoordinate,
  latLngToVector3,
  shortestAngleDelta,
  toDegrees,
  toRadians,
} from './geo.ts';
import { DESTINATIONS, SAMPLE_JOURNEYS, lookupCoordinate } from '../data/destinations.ts';

test('prime meridian and equator map to +Z', () => {
  const [x, y, z] = latLngToVector3(0, 0, 2);
  assert.ok(Math.abs(x) < 1e-9);
  assert.ok(Math.abs(y) < 1e-9);
  assert.ok(Math.abs(z - 2) < 1e-9);
});

test('north pole maps to +Y and east longitude maps to +X', () => {
  const [nx, ny, nz] = latLngToVector3(90, 0);
  assert.ok(Math.abs(nx) < 1e-9);
  assert.ok(Math.abs(ny - 1) < 1e-9);
  assert.ok(Math.abs(nz) < 1e-9);

  const [ex, ey, ez] = latLngToVector3(0, 90);
  assert.ok(Math.abs(ex - 1) < 1e-9);
  assert.ok(Math.abs(ey) < 1e-9);
  assert.ok(Math.abs(ez) < 1e-9);
});

test('bearings follow cardinal and diagonal directions', () => {
  assert.ok(Math.abs(bearingDegrees({ lat: 0, lng: 0 }, { lat: 1, lng: 0 }) - 0) < 1e-6);
  assert.ok(Math.abs(bearingDegrees({ lat: 0, lng: 0 }, { lat: 0, lng: 1 }) - 90) < 1e-6);
  const londonToParis = bearingDegrees(
    { lat: 51.5072, lng: -0.1276 },
    { lat: 48.8566, lng: 2.3522 },
  );
  assert.ok(londonToParis > 140 && londonToParis < 160);
});

test('shortestAngleDelta wraps across the antimeridian', () => {
  assert.ok(Math.abs(shortestAngleDelta(Math.PI * 1.9, Math.PI * 0.1) - Math.PI * 0.2) < 1e-9);
  assert.ok(Math.abs(shortestAngleDelta(Math.PI * 0.1, Math.PI * 1.9) + Math.PI * 0.2) < 1e-9);
});

test('angle conversions round-trip and coordinates format for both hemispheres', () => {
  const radians = toRadians(123.456);
  assert.ok(Math.abs(toDegrees(radians) - 123.456) < 1e-9);
  assert.equal(formatCoordinate(-33.8688, 151.2093), '33.87° S · 151.21° E');
  assert.equal(formatCoordinate(40.7128, -74.006), '40.71° N · 74.01° W');
});

test('every featured destination has usable coordinates', () => {
  assert.equal(DESTINATIONS.length, 12);
  for (const destination of DESTINATIONS) {
    assert.ok(Number.isFinite(destination.lat) && Math.abs(destination.lat) <= 90, destination.name);
    assert.ok(Number.isFinite(destination.lng) && Math.abs(destination.lng) <= 180, destination.name);
  }
});

test('sample journeys have at least two stops with valid coordinates', () => {
  for (const journey of SAMPLE_JOURNEYS) {
    assert.ok(journey.waypoints.length >= 2, journey.id);
    for (const stop of journey.waypoints) {
      assert.ok(Math.abs(stop.lat) <= 90 && Math.abs(stop.lng) <= 180, stop.name);
    }
  }
});

test('gazetteer resolves city names with or without country', () => {
  assert.equal(lookupCoordinate('Kyoto')?.name, 'Kyoto');
  assert.equal(lookupCoordinate('Kyoto, Japan')?.name, 'Kyoto');
  assert.equal(lookupCoordinate('  lisbon , portugal ')?.name, 'Lisbon');
  assert.equal(lookupCoordinate('Unknown Place'), null);
});
