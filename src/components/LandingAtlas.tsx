import { useCallback, useMemo, useState } from 'react';
import { ArrowRight, Globe2, LocateFixed, Mountain, MousePointer2, Pause, Play, RotateCcw } from 'lucide-react';
import AtlasGlobe from './AtlasGlobe';
import JourneyMap3D from './JourneyMap3D';
import ContourField from './ContourField';
import { DESTINATIONS, SAMPLE_JOURNEYS } from '../data/destinations';
import type { GlobeFocus, GlobePoint, GlobeRoute } from './globeTypes';
import { formatCoordinate } from '../utils/geo';
import { get3DPalette, useTheme } from '../utils/theme';

type Selection = { type: 'place'; id: string } | { type: 'journey'; id: string } | null;
type AtlasView = 'map' | 'globe';

const GLOBE_POINTS: GlobePoint[] = DESTINATIONS.map((destination) => ({
  id: destination.slug,
  name: destination.name,
  lat: destination.lat,
  lng: destination.lng,
  meta: destination.country,
}));

const GLOBE_ROUTES: GlobeRoute[] = SAMPLE_JOURNEYS.map((journey) => ({
  id: journey.id,
  label: journey.label,
  waypoints: journey.waypoints,
}));

function journeyCenter(journeyId: string) {
  const journey = SAMPLE_JOURNEYS.find((item) => item.id === journeyId) ?? SAMPLE_JOURNEYS[0];
  const count = journey.waypoints.length || 1;
  const lat = journey.waypoints.reduce((sum, stop) => sum + stop.lat, 0) / count;
  const lng = journey.waypoints.reduce((sum, stop) => sum + stop.lng, 0) / count;
  return { lat, lng };
}

export default function LandingAtlas({
  onPlanDestination,
  onStartPlanning,
}: {
  onPlanDestination: (destination: string) => void;
  onStartPlanning: () => void;
}) {
  const theme = useTheme();
  const palette = useMemo(() => get3DPalette(theme), [theme]);
  const [selection, setSelection] = useState<Selection>({ type: 'journey', id: 'western-med' });
  const [view, setView] = useState<AtlasView>('map');
  const [mapStop, setMapStop] = useState<number | null>(0);
  const [spin, setSpin] = useState(false);
  const [focusNonce, setFocusNonce] = useState(0);

  const selectedPlace = selection?.type === 'place'
    ? DESTINATIONS.find((destination) => destination.slug === selection.id) ?? null
    : null;
  const selectedJourney = selection?.type === 'journey'
    ? SAMPLE_JOURNEYS.find((journey) => journey.id === selection.id) ?? null
    : null;

  const choosePlace = useCallback((slug: string) => {
    setSpin(false);
    setSelection({ type: 'place', id: slug });
    setMapStop(0);
    setFocusNonce((value) => value + 1);
  }, []);

  const chooseJourney = useCallback((id: string) => {
    setSpin(false);
    setSelection({ type: 'journey', id });
    setMapStop(0);
    setFocusNonce((value) => value + 1);
  }, []);

  const toggleSpin = useCallback(() => {
    if (spin) {
      setSpin(false);
      return;
    }
    setSelection(null);
    setMapStop(null);
    setSpin(true);
  }, [spin]);

  const focus: GlobeFocus | null = useMemo(() => {
    if (selectedPlace) {
      return { lat: selectedPlace.lat, lng: selectedPlace.lng, key: `place:${selectedPlace.slug}:${focusNonce}` };
    }
    if (selectedJourney) {
      const center = journeyCenter(selectedJourney.id);
      return { ...center, key: `journey:${selectedJourney.id}:${focusNonce}` };
    }
    return null;
  }, [selectedPlace, selectedJourney, focusNonce]);

  const mapWaypoints = selectedPlace
    ? [{ name: selectedPlace.name, lat: selectedPlace.lat, lng: selectedPlace.lng, caption: selectedPlace.country }]
    : selectedJourney?.waypoints ?? [];
  const selectedMapWaypoint = mapStop !== null ? mapWaypoints[mapStop] : null;
  const readout = selectedMapWaypoint
    ? `${selectedMapWaypoint.name} · ${formatCoordinate(selectedMapWaypoint.lat, selectedMapWaypoint.lng)}`
    : focus
      ? formatCoordinate(focus.lat, focus.lng)
      : 'Spin to explore · 12 places';
  const planTarget = selectedPlace?.name ?? selectedJourney?.waypoints[selectedJourney.waypoints.length - 1]?.name;

  return (
    <section id="atlas" aria-labelledby="atlas-title" className="scroll-mt-16 border-t border-line px-6 py-20 sm:py-28">
      <div className="mx-auto grid max-w-wide items-start gap-10 lg:grid-cols-[0.78fr_1.22fr] lg:gap-14">
        {/* Copy + selectors */}
        <div>
          <p className="font-mono text-[12px] text-accent">Interactive 3D atlas</p>
          <h2 id="atlas-title" className="mt-3 font-display text-display-lg text-ink">
            Turn the world in your hands
          </h2>
          <p className="mt-5 max-w-md text-[15px] leading-relaxed text-ink-soft">
            Explore a rendered relief map, then switch to the globe. Orbit, zoom and select stops
            to feel the shape of a journey before you plan it.
          </p>

          <div className="mt-8">
            <p className="mb-2.5 text-[13px] font-medium text-ink">Sample journeys</p>
            <div className="flex flex-wrap gap-2" role="group" aria-label="Choose a sample journey">
              {SAMPLE_JOURNEYS.map((journey) => {
                const active = selectedJourney?.id === journey.id;
                return (
                  <button
                    key={journey.id}
                    type="button"
                    onClick={() => chooseJourney(journey.id)}
                    aria-pressed={active}
                    className={`choice inline-flex items-center gap-2 rounded-lg px-3 py-2 text-[13px] font-medium ${active ? 'choice-on' : ''}`}
                  >
                    <span className={`h-1.5 w-1.5 rounded-full ${active ? 'bg-accent' : 'bg-ink-muted/50'}`} />
                    {journey.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="mt-7">
            <p className="mb-2.5 text-[13px] font-medium text-ink">Or jump to a place</p>
            <div className="flex flex-wrap gap-1.5" role="group" aria-label="Choose a destination">
              {DESTINATIONS.map((destination) => {
                const active = selectedPlace?.slug === destination.slug;
                return (
                  <button
                    key={destination.slug}
                    type="button"
                    onClick={() => choosePlace(destination.slug)}
                    aria-pressed={active}
                    className={`rounded-full border px-3 py-1.5 text-[12px] transition-colors duration-150 ${
                      active
                        ? 'border-accent/50 bg-accent-soft font-medium text-ink'
                        : 'border-line bg-surface text-ink-soft hover:border-line-strong hover:text-ink'
                    }`}
                  >
                    {destination.name}
                  </button>
                );
              })}
            </div>
          </div>

          <p className="mt-7 max-w-sm text-[13px] leading-relaxed text-ink-muted">
            Both views are real-time 3D, not video. Inside the planner, every itinerary day gets the
            same relief map alongside its street map and route globe.
          </p>
        </div>

        {/* Globe card */}
        <div className="overflow-hidden rounded-2xl border border-line bg-surface shadow-soft">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-4 py-3 sm:px-5">
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-0.5 rounded-lg border border-line bg-paper p-0.5" role="tablist" aria-label="Atlas view">
                <button
                  type="button"
                  role="tab"
                  aria-selected={view === 'map'}
                  onClick={() => setView('map')}
                  className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-[12px] font-medium transition-colors duration-150 ${
                    view === 'map' ? 'bg-surface text-ink shadow-soft' : 'text-ink-muted hover:text-ink'
                  }`}
                >
                  <Mountain className="h-3.5 w-3.5" />
                  3D map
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
                  Globe
                </button>
              </div>
              <span className="hidden items-center gap-1.5 text-[12px] text-ink-muted md:inline-flex">
                <span className="h-1 w-1 rounded-full bg-accent" aria-hidden="true" />
                Open map data
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={toggleSpin}
                className="btn-secondary inline-flex h-8 items-center gap-1.5 px-2.5 text-[12px] font-medium"
                aria-pressed={spin}
              >
                {spin ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                {spin ? 'Pause spin' : view === 'map' ? 'Orbit map' : 'Spin globe'}
              </button>
              {view === 'globe' && (
                <button
                  type="button"
                  onClick={() => setFocusNonce((value) => value + 1)}
                  className="btn-secondary inline-flex h-8 w-8 items-center justify-center"
                  aria-label="Recentre the globe on the current selection"
                  title="Recentre the globe"
                >
                  {selectedPlace || selectedJourney ? <LocateFixed className="h-3.5 w-3.5" /> : <RotateCcw className="h-3.5 w-3.5" />}
                </button>
              )}
            </div>
          </div>

          <div
            className="atlas-stage relative h-[360px] sm:h-[440px] lg:h-[500px]"
            style={{ backgroundColor: palette.stageBg }}
          >
            {view === 'globe' && <ContourField className="text-[#f2e4cd]" opacity={0.09} />}
            <div className="absolute inset-0">
              {view === 'map' ? (
                <JourneyMap3D
                  waypoints={mapWaypoints}
                  selectedWaypoint={mapStop}
                  onSelectWaypoint={setMapStop}
                  autoRotate={spin}
                  seed={selectedPlace?.slug ?? selectedJourney?.id ?? 'atlas'}
                  ariaLabel={`Interactive 3D relief map of ${selectedPlace?.name ?? selectedJourney?.label ?? 'a sample journey'}. Drag to orbit, scroll to zoom, and select a stop.`}
                />
              ) : (
                <AtlasGlobe
                  points={GLOBE_POINTS}
                  routes={GLOBE_ROUTES}
                  activeRouteId={selectedJourney?.id ?? null}
                  selectedPointId={selectedPlace?.slug ?? null}
                  onSelectPoint={choosePlace}
                  focus={focus}
                  autoRotate={spin}
                  interactive
                  ariaLabel="Interactive 3D globe showing twelve destinations and three sample journeys. Use the journey and place buttons alongside it to focus the map."
                />
              )}
            </div>

            <div className="pointer-events-none absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-[#0f1b17]/80 px-2.5 py-1.5 font-mono text-[10px] text-white/75">
              <MousePointer2 className="h-3 w-3" />
              {view === 'map' ? 'Drag to orbit · Scroll to zoom' : 'Drag to turn'}
            </div>
            <div className="pointer-events-none absolute bottom-4 left-4 hidden font-mono text-[10px] text-white/55 sm:block">
              {readout}
            </div>
          </div>

          {/* Selection panel */}
          <div className="border-t border-line bg-surface px-5 py-5 sm:px-6" aria-live="polite">
            {selectedPlace ? (
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div className="min-w-0">
                  <p className="font-mono text-[11px] text-ink-muted">
                    {selectedPlace.country} · {formatCoordinate(selectedPlace.lat, selectedPlace.lng)}
                  </p>
                  <h3 className="mt-1.5 font-display text-[28px] leading-tight text-ink">{selectedPlace.name}</h3>
                  <p className="mt-1 text-[14px] text-ink-soft">{selectedPlace.blurb}</p>
                </div>
                <button
                  type="button"
                  onClick={() => onPlanDestination(selectedPlace.name)}
                  className="btn-accent inline-flex h-10 items-center gap-1.5 rounded-lg px-4 text-[13px] font-medium"
                >
                  Plan a trip to {selectedPlace.name}
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            ) : selectedJourney ? (
              <div>
                <p className="font-mono text-[11px] text-ink-muted">Sample journey · {selectedJourney.mode}</p>
                <div className="mt-1.5 flex flex-wrap items-end justify-between gap-4">
                  <div className="min-w-0">
                    <h3 className="font-display text-[26px] leading-tight text-ink">{selectedJourney.label}</h3>
                    <p className="mt-1 max-w-md text-[14px] leading-relaxed text-ink-soft">{selectedJourney.summary}</p>
                  </div>
                  {planTarget && (
                    <button
                      type="button"
                      onClick={() => onPlanDestination(planTarget)}
                      className="btn-accent inline-flex h-10 items-center gap-1.5 rounded-lg px-4 text-[13px] font-medium"
                    >
                      Plan a trip to {planTarget}
                      <ArrowRight className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
                <ol className="mt-4 flex flex-wrap items-center gap-x-2 gap-y-2">
                  {selectedJourney.waypoints.map((stop, index) => (
                    <li key={stop.name} className="flex items-center gap-2">
                      <span className="flex items-center gap-1.5 rounded-full border border-line bg-paper px-2.5 py-1 text-[12px] text-ink-soft">
                        <span className="font-mono text-[10px] text-accent">{String(index + 1).padStart(2, '0')}</span>
                        {stop.name}
                      </span>
                      {index < selectedJourney.waypoints.length - 1 && (
                        <span className="h-px w-4 border-t border-dashed border-line-strong" aria-hidden="true" />
                      )}
                    </li>
                  ))}
                </ol>
              </div>
            ) : (
              <div className="flex flex-wrap items-end justify-between gap-4">
                <div>
                  <p className="font-mono text-[11px] text-ink-muted">Free exploration</p>
                  <h3 className="mt-1.5 font-display text-[26px] leading-tight text-ink">
                    {spin ? 'The globe is turning' : 'Ready when you are'}
                  </h3>
                  <p className="mt-1 max-w-md text-[14px] leading-relaxed text-ink-soft">
                    {spin
                      ? 'Pick a journey or a place to pause the spin and zoom in.'
                      : 'Choose a journey or a place above, or start spinning the globe again.'}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={onStartPlanning}
                  className="btn-accent inline-flex h-10 items-center gap-1.5 rounded-lg px-4 text-[13px] font-medium"
                >
                  Create an account
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
