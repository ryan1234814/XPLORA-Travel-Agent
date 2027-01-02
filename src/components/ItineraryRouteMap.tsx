import { useEffect, useMemo, useRef, useState } from 'react';
import { Globe2, Map as MapIcon, Mountain, MousePointer2, Play, Square } from 'lucide-react';
import type { ActivityData } from '../App';
import AtlasGlobe from './AtlasGlobe';
import JourneyMap3D from './JourneyMap3D';
import ContourField from './ContourField';
import type { GlobeFocus, GlobePoint, GlobeRoute } from './globeTypes';
import { geocodePlaces } from '../utils/geocode';
import { formatCoordinate, formatDistanceKm, haversineKm } from '../utils/geo';
import { usePrefersReducedMotion } from '../utils/usePrefersReducedMotion';
import { get3DPalette, useTheme } from '../utils/theme';

type Stop = { name: string; lat: number; lng: number };
type ViewMode = 'relief' | 'map' | 'globe';
type StopMeta = { time: string; summary: string; mode: string };

function stopNameFor(activity: ActivityData, destination: string): string {
  const raw = activity.place_name || activity.location || activity.map_query || activity.title || '';
  if (!raw) return '';
  return raw.includes(',') ? raw : `${raw}, ${destination}`;
}

function getStopNames(activities: ActivityData[], destination: string) {
  return Array.from(new Set(activities
    .map((activity) => stopNameFor(activity, destination))
    .filter(Boolean),
  )).slice(0, 5);
}

/** Time, short summary and transfer mode for each stop of the day. */
function getStopMeta(activities: ActivityData[], destination: string): Record<string, StopMeta> {
  const meta: Record<string, StopMeta> = {};
  for (const activity of activities) {
    const name = stopNameFor(activity, destination);
    if (!name || meta[name]) continue;
    meta[name] = {
      time: activity.time || '',
      summary: activity.title || activity.description || '',
      mode: activity.transport_to_next?.mode || '',
    };
  }
  return meta;
}

/** City names for a day's activities, in visit order. */
function shortStopName(name: string) {
  return name.split(',')[0].trim() || name;
}

/**
 * The stops of the selected day on two maps: a flat OpenStreetMap route and a
 * rendered 3D globe. Both views share the same geocoded coordinates.
 */
export default function ItineraryRouteMap({ activities, destination, dayLabel }: { activities: ActivityData[]; destination: string; dayLabel: string }) {
  const node = useRef<HTMLDivElement>(null);
  const theme = useTheme();
  const palette = useMemo(() => get3DPalette(theme), [theme]);
  const [view, setView] = useState<ViewMode>('relief');
  const [stops, setStops] = useState<Stop[] | null>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'fallback' | 'empty'>('loading');
  const [selectedStopId, setSelectedStopId] = useState<string | null>(null);
  const [reliefStopIndex, setReliefStopIndex] = useState<number | null>(0);
  const names = useMemo(() => getStopNames(activities, destination), [activities, destination]);
  const stopMeta = useMemo(() => getStopMeta(activities, destination), [activities, destination]);
  const prefersReduced = usePrefersReducedMotion();

  // Journey Replay: pause on each stop, then glide the camera to the next one.
  const [replayState, setReplayState] = useState<'idle' | 'pause' | 'transit'>('idle');
  const [replayIndex, setReplayIndex] = useState(0);
  const replaying = replayState !== 'idle';

  // Geocode once; the shared cache also feeds the dashboard atlas and the planner preview.
  useEffect(() => {
    let cancelled = false;
    setStops(null);
    setSelectedStopId(null);
    setStatus('loading');

    async function locate() {
      const places = await geocodePlaces(names);
      if (cancelled) return;
      const found = places
        .map((place, index) => (place ? { name: names[index], lat: place.lat, lng: place.lng } : null))
        .filter((place): place is Stop => Boolean(place));
      setStops(found);
      setStatus(found.length === 0 ? 'empty' : 'loading');
    }

    void locate();
    return () => { cancelled = true; };
  }, [names]);

  // Reset replay whenever the day's stops change.
  useEffect(() => {
    setReplayState('idle');
    setReplayIndex(0);
  }, [names, dayLabel]);

  useEffect(() => {
    if (replayState === 'idle' || !stops || stops.length === 0) return;
    if (replayState === 'pause') {
      const timer = window.setTimeout(() => {
        if (replayIndex >= stops.length - 1) {
          setReplayState('idle');
          return;
        }
        setReplayState('transit');
      }, 3400);
      return () => window.clearTimeout(timer);
    }
    const timer = window.setTimeout(() => {
      setReplayIndex((index) => Math.min(index + 1, (stops?.length ?? 1) - 1));
      setReplayState('pause');
    }, prefersReduced ? 450 : 2600);
    return () => window.clearTimeout(timer);
  }, [replayState, replayIndex, stops, prefersReduced]);

  const startReplay = () => {
    if (!stops || stops.length < 2) return;
    setView('relief');
    setReplayIndex(0);
    setReplayState('pause');
  };

  const stopReplay = () => {
    setReplayState('idle');
    setReplayIndex(0);
    setReliefStopIndex(0);
  };

  // Flat 2D route map (mounted only while its tab is active).
  useEffect(() => {
    if (view !== 'map' || stops === null || !node.current) return;
    let cancelled = false;
    let instance: import('leaflet').Map | null = null;

    async function draw() {
      const L = await import('leaflet');
      if (cancelled || !node.current) return;

      instance = L.map(node.current, { zoomControl: false, attributionControl: true, scrollWheelZoom: false });
      L.control.zoom({ position: 'bottomright' }).addTo(instance);
      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 18,
        attribution: '© OpenStreetMap contributors',
      }).addTo(instance);

      if (stops === null || stops.length === 0) {
        instance.setView([20, 0], 2);
        return;
      }

      const points = stops.map((stop) => [stop.lat, stop.lng] as [number, number]);
      const bounds = L.latLngBounds(points);
      instance.fitBounds(bounds, { padding: [48, 48], maxZoom: 12 });
      stops.forEach((stop, index) => {
        const icon = L.divIcon({
          className: 'xplora-route-marker-wrap',
          html: `<span class="xplora-route-marker${index === 0 ? ' xplora-route-marker-start' : ''}">${index + 1}</span>`,
          iconSize: [28, 28],
          iconAnchor: [14, 14],
        });
        L.marker([stop.lat, stop.lng], { icon }).addTo(instance!).bindTooltip(`<strong>${stop.name.split(',')[0]}</strong>`, { direction: 'top', offset: [0, -14] });
      });

      const drawFallback = () => {
        L.polyline(points, { color: '#a8461f', weight: 2.5, opacity: 0.8, dashArray: '4 8', lineCap: 'round' }).addTo(instance!);
        setStatus('fallback');
      };
      if (stops.length < 2) { setStatus('ready'); return; }

      try {
        const coordinates = stops.map((stop) => `${stop.lng},${stop.lat}`).join(';');
        const response = await fetch(`https://router.project-osrm.org/route/v1/driving/${coordinates}?overview=full&geometries=geojson`);
        const data = await response.json() as { routes?: Array<{ geometry?: GeoJSON.GeoJsonObject }> };
        if (!data.routes?.[0]?.geometry || cancelled) { drawFallback(); return; }
        L.geoJSON(data.routes[0].geometry, { style: { color: '#a8461f', weight: 3, opacity: 0.9, lineCap: 'round' } }).addTo(instance!);
        setStatus('ready');
      } catch { drawFallback(); }
    }

    void draw();
    return () => { cancelled = true; instance?.remove(); };
  }, [stops, view]);

  const globePoints: GlobePoint[] = useMemo(
    () => (stops ?? []).map((stop, index) => ({
      id: String(index),
      name: shortStopName(stop.name),
      lat: stop.lat,
      lng: stop.lng,
    })),
    [stops],
  );

  const globeRoutes: GlobeRoute[] = useMemo(
    () => (stops && stops.length >= 2
      ? [{
          id: dayLabel,
          label: `${dayLabel} route`,
          waypoints: stops.map((stop) => ({ name: shortStopName(stop.name), lat: stop.lat, lng: stop.lng })),
        }]
      : []),
    [stops, dayLabel],
  );

  const focus: GlobeFocus | null = useMemo(() => {
    if (!stops || stops.length === 0) return null;
    const count = stops.length;
    const lat = stops.reduce((sum, stop) => sum + stop.lat, 0) / count;
    const lng = stops.reduce((sum, stop) => sum + stop.lng, 0) / count;
    return {
      lat: Math.max(-55, Math.min(65, lat)),
      lng,
      key: `${dayLabel}:${stops.map((stop) => `${stop.lat.toFixed(2)},${stop.lng.toFixed(2)}`).join('|')}`,
    };
  }, [stops, dayLabel]);

  const selectedStop = selectedStopId !== null && stops ? stops[Number(selectedStopId)] : null;
  const reliefWaypoints = useMemo(
    () => (stops ?? []).map((stop) => ({ name: shortStopName(stop.name), lat: stop.lat, lng: stop.lng })),
    [stops],
  );
  const selectedReliefStop = reliefStopIndex !== null && stops ? stops[reliefStopIndex] : null;
  const replayStop = replaying && stops ? stops[replayIndex] ?? null : null;
  const replayMeta = replayStop ? stopMeta[replayStop.name] : undefined;
  const replayNext = replaying && stops && replayIndex < stops.length - 1 ? stops[replayIndex + 1] : null;
  const replayDistanceKm = replayStop && replayNext ? haversineKm(replayStop, replayNext) : null;
  const label = status === 'ready' ? 'Road route' : status === 'fallback' ? 'Stop sequence' : status === 'empty' ? 'Map unavailable' : 'Locating stops';

  return (
    <section className="flat-card overflow-hidden" aria-label={`${dayLabel} route map`}>
      <div className="flex flex-wrap items-end justify-between gap-4 px-5 pb-4 pt-5 sm:px-6">
        <div>
          <p className="text-[12px] text-ink-muted">Route view</p>
          <h3 className="mt-1 font-display text-[24px] leading-tight text-ink">{dayLabel}, mapped out</h3>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-0.5 rounded-lg border border-line bg-paper p-0.5" role="tablist" aria-label="Route view mode">
            <button
              type="button"
              role="tab"
              aria-selected={view === 'relief'}
              onClick={() => setView('relief')}
              className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-[12px] font-medium transition-colors duration-150 ${
                view === 'relief' ? 'bg-surface text-ink shadow-soft' : 'text-ink-muted hover:text-ink'
              }`}
            >
              <Mountain className="h-3.5 w-3.5" />
              3D map
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={view === 'map'}
              onClick={() => setView('map')}
              className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-[12px] font-medium transition-colors duration-150 ${
                view === 'map' ? 'bg-surface text-ink shadow-soft' : 'text-ink-muted hover:text-ink'
              }`}
            >
              <MapIcon className="h-3.5 w-3.5" />
              Map
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={view === 'globe'}
              onClick={() => setView('globe')}
              className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-[12px] font-medium transition-colors duration-150 ${
                view === 'globe' ? 'bg-surface text-ink shadow-soft' : 'text-ink-muted hover:text-ink'
              }`}
            >
              <Globe2 className="h-3.5 w-3.5" />
              3D globe
            </button>
          </div>
          <button
            type="button"
            onClick={replaying ? stopReplay : startReplay}
            disabled={!replaying && (!stops || stops.length < 2)}
            aria-pressed={replaying}
            className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-3 text-[12px] font-medium transition-colors duration-150 disabled:cursor-not-allowed disabled:opacity-40 ${
              replaying
                ? 'border-accent bg-accent text-white hover:bg-accent/90'
                : 'border-line-strong bg-surface text-ink hover:border-accent hover:text-accent'
            }`}
          >
            {replaying ? <Square className="h-3 w-3 fill-current" /> : <Play className="h-3 w-3 fill-current" />}
            {replaying ? 'Stop replay' : 'Play journey'}
          </button>
          <span className="inline-flex items-center gap-2 text-[12px] text-ink-muted">
            <span className={`h-1.5 w-1.5 rounded-full ${status === 'empty' ? 'bg-ink-muted' : status === 'fallback' ? 'bg-warning' : 'bg-accent'}`} />
            {view !== 'map' && stops && stops.length > 0 ? `${stops.length} ${stops.length === 1 ? 'stop' : 'stops'}` : label}
          </span>
        </div>
      </div>

      {view === 'relief' ? (
        <div
          className="atlas-stage relative h-[340px] border-y border-line sm:h-[380px]"
          style={{ backgroundColor: palette.stageBg }}
        >
          <div className="absolute inset-0">
            <JourneyMap3D
              waypoints={reliefWaypoints}
              selectedWaypoint={replaying ? replayIndex : reliefStopIndex}
              onSelectWaypoint={replaying ? undefined : setReliefStopIndex}
              focusWaypoint={replaying ? replayIndex : null}
              seed={`${destination}-${dayLabel}`}
              ariaLabel={`${dayLabel} interactive 3D relief map with ${reliefWaypoints.length} stops`}
            />
          </div>
          {reliefWaypoints.length > 0 && !replaying && (
            <div className="pointer-events-none absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-black/55 px-2.5 py-1.5 font-mono text-[10px] text-white/80 backdrop-blur-sm">
              <MousePointer2 className="h-3 w-3" />
              Drag to orbit · Scroll to zoom
            </div>
          )}
          {replaying && replayStop && (
            <div
              className="pointer-events-none absolute bottom-4 left-4 right-16 z-10 rounded-xl border border-white/15 bg-black/70 p-4 text-white shadow-lg backdrop-blur-md"
              role="status"
              aria-live="polite"
            >
              <div className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-wider text-white/60">
                <span>{replayState === 'transit' ? 'In transit' : 'Journey replay'}</span>
                <span aria-hidden="true">·</span>
                <span className="tnum">Stop {replayIndex + 1} of {stops?.length ?? 0}</span>
              </div>
              {replayState === 'pause' ? (
                <>
                  <div className="mt-1.5 flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
                    {replayMeta?.time && (
                      <span className="font-mono text-[11px] text-[#ffd0a4]">{replayMeta.time}</span>
                    )}
                    <span className="text-[15px] font-medium">{shortStopName(replayStop.name)}</span>
                  </div>
                  {replayMeta?.summary && (
                    <p className="mt-1 line-clamp-2 text-[12px] leading-relaxed text-white/75">{replayMeta.summary}</p>
                  )}
                  <p className="mt-2 text-[11px] text-white/70">
                    {replayNext
                      ? `${replayMeta?.mode ? `${replayMeta.mode} · ` : ''}${formatDistanceKm(replayDistanceKm ?? 0)} to next stop`
                      : 'Final stop of the day'}
                  </p>
                </>
              ) : (
                replayNext && (
                  <>
                    <div className="mt-1.5 text-[15px] font-medium">Heading to {shortStopName(replayNext.name)}</div>
                    <p className="mt-1 text-[12px] text-white/75">
                      {replayMeta?.mode ? `${replayMeta.mode} · ` : ''}
                      {formatDistanceKm(replayDistanceKm ?? 0)}
                    </p>
                  </>
                )
              )}
            </div>
          )}
          {selectedReliefStop && !replaying && (
            <div className="pointer-events-none absolute bottom-4 left-4 right-14 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/15 bg-black/60 px-3.5 py-2.5 text-white backdrop-blur-sm">
              <span className="text-[13px] font-medium">{shortStopName(selectedReliefStop.name)}</span>
              <span className="font-mono text-[10px] text-white/70">{formatCoordinate(selectedReliefStop.lat, selectedReliefStop.lng)}</span>
            </div>
          )}
          {stops === null && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-[13px] text-white/65">
              Locating your day&apos;s stops
            </div>
          )}
        </div>
      ) : view === 'map' ? (
        <div className="relative border-y border-line bg-raised">
          <div ref={node} className="itinerary-route-map h-[300px] sm:h-[330px]" />
          {stops === null && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-raised/80 text-[13px] text-ink-muted">
              Locating your day&apos;s stops
            </div>
          )}
        </div>
      ) : (
        <div
          className="atlas-stage relative h-[340px] border-y border-line sm:h-[370px]"
          style={{ backgroundColor: palette.stageBg }}
        >
          <ContourField className="text-[#f2e4cd]" opacity={0.08} />
          <div className="absolute inset-0">
            <AtlasGlobe
              points={globePoints}
              routes={globeRoutes}
              activeRouteId={globeRoutes.length > 0 ? dayLabel : null}
              selectedPointId={selectedStopId}
              onSelectPoint={setSelectedStopId}
              focus={focus}
              autoRotate={globePoints.length === 0}
              interactive
              compact
              ariaLabel={`${dayLabel} route on a 3D globe with ${globePoints.length} mapped stops`}
            />
          </div>
          {globePoints.length > 0 && (
            <div className="pointer-events-none absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-black/55 px-2.5 py-1.5 font-mono text-[10px] text-white/80 backdrop-blur-sm">
              <MousePointer2 className="h-3 w-3" />
              Drag to turn · select a stop
            </div>
          )}
          {selectedStop && (
            <div className="pointer-events-none absolute bottom-4 left-4 right-4 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-white/15 bg-black/60 px-3.5 py-2.5 text-white backdrop-blur-sm">
              <span className="text-[13px] font-medium">{shortStopName(selectedStop.name)}</span>
              <span className="font-mono text-[10px] text-white/70">{formatCoordinate(selectedStop.lat, selectedStop.lng)}</span>
            </div>
          )}
          {stops === null && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-[13px] text-white/65">
              Locating your day&apos;s stops
            </div>
          )}
        </div>
      )}

      <p className="px-5 py-3.5 text-[12px] leading-relaxed text-ink-muted sm:px-6">
        {view === 'relief'
          ? 'Real-time 3D terrain diorama of your day’s stops. Drag to orbit, zoom in, and click any pin to inspect its coordinates.'
          : view === 'map'
            ? 'Drag to explore and zoom in on any stop. The line follows the driving route between your day’s places.'
            : 'The same day of stops as a rendered globe: drag to turn the world, then select a pin to read its coordinates.'}
      </p>
    </section>
  );
}
