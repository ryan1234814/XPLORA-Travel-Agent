import { useEffect, useMemo, useState } from 'react';
import { Bus, Plane, Route, Train } from 'lucide-react';
import type { TransitLeg, TripStop } from '../App';
import AtlasGlobe from './AtlasGlobe';
import ContourField from './ContourField';
import type { GlobeFocus, GlobePoint, GlobeRoute } from './globeTypes';
import { geocodePlace } from '../utils/geocode';
import { getCurrencyForDestination } from '../utils/currency';

type CityPoint = { name: string; lat: number; lng: number };

function ModeIcon({ mode }: { mode: string }) {
  const value = mode.toLowerCase();
  if (value.includes('flight') || value.includes('fly') || value.includes('air')) return <Plane className="h-3.5 w-3.5" />;
  if (value.includes('train') || value.includes('rail')) return <Train className="h-3.5 w-3.5" />;
  if (value.includes('bus') || value.includes('coach')) return <Bus className="h-3.5 w-3.5" />;
  return <Route className="h-3.5 w-3.5" />;
}

function legCurrency(leg: TransitLeg): { symbol: string; code: string } {
  const [fallbackSymbol, fallbackCode] = getCurrencyForDestination(leg.to_city || '');
  return {
    symbol: leg.currency_symbol || fallbackSymbol,
    code: leg.currency || fallbackCode,
  };
}

/**
 * All cities of a multi-city trip on one 3D globe. Every leg is drawn as a
 * connected arc, and each leg card shows its own local currency.
 */
export default function TripLegsGlobe({ stops, legs }: { stops: TripStop[]; legs: TransitLeg[] }) {
  const uniqueCities = useMemo(() => {
    const seen = new Set<string>();
    const list: string[] = [];
    for (const stop of stops) {
      const city = stop.city.trim();
      const key = city.toLowerCase();
      if (city && !seen.has(key)) {
        seen.add(key);
        list.push(city);
      }
    }
    return list;
  }, [stops]);
  const cityKey = uniqueCities.join('|');
  const [points, setPoints] = useState<CityPoint[] | null>(null);

  useEffect(() => {
    let cancelled = false;
    setPoints(null);
    const cities = cityKey ? cityKey.split('|') : [];
    (async () => {
      const found = await Promise.all(cities.map(async (city) => {
        const place = await geocodePlace(city);
        return place ? { name: city, lat: place.lat, lng: place.lng } : null;
      }));
      if (!cancelled) setPoints(found.filter((point): point is CityPoint => Boolean(point)));
    })();
    return () => { cancelled = true; };
  }, [cityKey]);

  // Keep trip order: stops order decides the arc sequence.
  const ordered = useMemo(() => {
    if (!points) return [];
    const byName = new Map(points.map((point) => [point.name.toLowerCase(), point]));
    return uniqueCities
      .map((city) => byName.get(city.toLowerCase()))
      .filter((point): point is CityPoint => Boolean(point));
  }, [points, uniqueCities]);

  const globePoints: GlobePoint[] = useMemo(
    () => ordered.map((point, index) => ({ id: String(index), name: point.name, lat: point.lat, lng: point.lng })),
    [ordered],
  );

  const globeRoutes: GlobeRoute[] = useMemo(
    () => (ordered.length >= 2
      ? [{
          id: 'trip-legs',
          label: 'Trip route',
          waypoints: ordered.map((point) => ({ name: point.name, lat: point.lat, lng: point.lng })),
        }]
      : []),
    [ordered],
  );

  const focus: GlobeFocus | null = useMemo(() => {
    if (ordered.length === 0) return null;
    const lat = ordered.reduce((sum, point) => sum + point.lat, 0) / ordered.length;
    const lng = ordered.reduce((sum, point) => sum + point.lng, 0) / ordered.length;
    return {
      lat: Math.max(-55, Math.min(65, lat)),
      lng,
      key: `trip:${ordered.map((point) => `${point.lat.toFixed(2)},${point.lng.toFixed(2)}`).join('|')}`,
    };
  }, [ordered]);

  return (
    <section className="flat-card overflow-hidden" aria-label="Multi-city trip route">
      <div className="flex flex-wrap items-end justify-between gap-4 px-5 pb-4 pt-5 sm:px-6">
        <div>
          <p className="text-[12px] text-ink-muted">Trip route</p>
          <h3 className="mt-1 font-display text-[24px] leading-tight text-ink">
            {stops.map((stop) => stop.city).filter(Boolean).join(' → ')}
          </h3>
        </div>
        <span className="inline-flex items-center gap-2 text-[12px] text-ink-muted">
          <span className="h-1.5 w-1.5 rounded-full bg-accent" />
          {globePoints.length} {globePoints.length === 1 ? 'city' : 'cities'} · {legs.length} {legs.length === 1 ? 'leg' : 'legs'}
        </span>
      </div>

      <div className="atlas-stage relative h-[320px] border-y border-line sm:h-[360px]">
        <ContourField className="text-[#f2e4cd]" opacity={0.08} />
        <div className="absolute inset-0">
          <AtlasGlobe
            points={globePoints}
            routes={globeRoutes}
            activeRouteId={globeRoutes.length > 0 ? 'trip-legs' : null}
            focus={focus}
            autoRotate={globePoints.length === 0}
            interactive
            compact
            ariaLabel={`Multi-city trip route on a 3D globe with ${globePoints.length} cities`}
          />
        </div>
        {points === null && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-[13px] text-white/65">
            Locating your cities
          </div>
        )}
        <div className="pointer-events-none absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-black/55 px-2.5 py-1.5 font-mono text-[10px] text-white/80 backdrop-blur-sm">
          <Route className="h-3 w-3" />
          All legs on one globe
        </div>
      </div>

      <ol className="grid gap-3 p-5 sm:grid-cols-2 sm:p-6">
        {legs.map((leg, index) => {
          const { symbol, code } = legCurrency(leg);
          const cost = leg.cost || 'See carrier';
          const costHasSymbol = /[0-9]/.test(cost) && !cost.includes(symbol) && !cost.includes(code);
          return (
            <li key={`${leg.from_city}-${leg.to_city}-${index}`} className="rounded-xl border border-line bg-paper p-4">
              <div className="flex items-center gap-2 text-[12px] text-ink-muted">
                <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-line text-ink-soft">
                  <ModeIcon mode={leg.mode || ''} />
                </span>
                <span className="font-medium text-ink">{leg.mode || 'Transit'}</span>
                <span aria-hidden="true">·</span>
                <span>{leg.duration || '—'}</span>
                {typeof leg.distance_km === 'number' && leg.distance_km > 0 && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className="tnum">{Math.round(leg.distance_km)} km</span>
                  </>
                )}
              </div>
              <div className="mt-2 flex flex-wrap items-baseline gap-1.5 text-[15px] font-medium text-ink">
                <span>{leg.from_city}</span>
                <span className="text-ink-muted" aria-hidden="true">→</span>
                <span>{leg.to_city}</span>
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-2 text-[13px] text-ink-soft">
                <span className="tnum font-medium text-ink">{costHasSymbol ? `${symbol}${cost}` : cost}</span>
                <span className="rounded-full border border-line px-2 py-0.5 font-mono text-[10px] text-ink-muted">
                  {code}
                </span>
              </div>
              {leg.booking_tip && (
                <p className="mt-2 text-[12px] leading-relaxed text-ink-muted">{leg.booking_tip}</p>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
