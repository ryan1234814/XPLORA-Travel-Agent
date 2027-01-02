import type { LatLng } from './geo';

export type GeocodedPlace = LatLng & {
  name: string;
  displayName: string;
};

const cache = new Map<string, Promise<GeocodedPlace | null>>();
let queue: Promise<unknown> = Promise.resolve();
let lastRequest = 0;

/**
 * Nominatim's public endpoint asks for at most one request per second. Tasks
 * are queued sequentially and spaced from the last actual request so the
 * route map and the 3D globe can ask for the same place without duplicate calls.
 */
function enqueue<T>(task: () => Promise<T>): Promise<T> {
  const run = queue.then(task, task);
  queue = run.then(
    () => undefined,
    () => undefined,
  );
  return run;
}

async function fetchPlace(query: string): Promise<GeocodedPlace | null> {
  const wait = Math.max(0, 1100 - (Date.now() - lastRequest));
  if (wait > 0) await new Promise((resolve) => window.setTimeout(resolve, wait));
  lastRequest = Date.now();
  try {
    const response = await fetch(
      `https://nominatim.openstreetmap.org/search?format=jsonv2&limit=1&q=${encodeURIComponent(query)}`,
    );
    if (!response.ok) return null;
    const result = (await response.json()) as Array<{ lat: string; lon: string; display_name: string }>;
    const top = result[0];
    if (!top) return null;
    const lat = Number(top.lat);
    const lng = Number(top.lon);
    if (!Number.isFinite(lat) || !Number.isFinite(lng)) return null;
    return {
      name: query.split(',')[0].trim() || query,
      lat,
      lng,
      displayName: top.display_name,
    };
  } catch {
    return null;
  }
}

/** Geocode a place name, sharing in-flight and completed lookups. */
export function geocodePlace(query: string): Promise<GeocodedPlace | null> {
  const key = query.trim().toLowerCase();
  if (!key) return Promise.resolve(null);
  const existing = cache.get(key);
  if (existing) return existing;
  const request = enqueue(() => fetchPlace(query.trim()));
  cache.set(key, request);
  return request;
}

export async function geocodePlaces(names: string[]): Promise<Array<GeocodedPlace | null>> {
  return Promise.all(names.map((name) => geocodePlace(name)));
}
