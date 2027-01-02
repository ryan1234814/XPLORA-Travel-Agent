import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  ArrowRight, BookOpen, CalendarDays, CalendarRange, Compass, Globe2, Languages, Loader2, LogOut, MapPin, Plus, Trash2,
} from 'lucide-react';
import BrandMark from '../components/BrandMark';
import ThemeToggle from '../components/ThemeToggle';
import AtlasGlobe from '../components/AtlasGlobe';
import ContourField from '../components/ContourField';
import Reveal from '../components/Reveal';
import StampSeal from '../components/StampSeal';
import { lookupCoordinate } from '../data/destinations';
import type { GlobePoint } from '../components/globeTypes';
import { formatCoordinate } from '../utils/geo';
import { get3DPalette, useTheme } from '../utils/theme';
import { geocodePlace } from '../utils/geocode';
import {
  apiError, deleteSavedItinerary, fetchSavedItineraries, signOut, useAuth,
  type SavedItinerarySummary,
} from '../utils/auth';
import { describeDuration, formatSavedOn } from '../utils/savedTrips';

function TripCard({
  trip,
  onOpen,
  onDelete,
}: {
  trip: SavedItinerarySummary;
  onOpen: (id: number) => void;
  onDelete: (id: number) => void;
}) {
  const headline = trip.title || (trip.destination ? `Trip to ${trip.destination}` : 'Saved itinerary');
  const chips = [
    trip.travel_dates,
    describeDuration(trip.duration),
    trip.budget,
    trip.group_type ? `${trip.group_type}${trip.group_size ? ` · ${trip.group_size}` : ''}` : null,
    trip.pace,
    ...(Array.isArray(trip.interests) ? trip.interests.slice(0, 2) : []),
  ].filter((c): c is string => !!c && String(c).trim().length > 0);

  return (
    <article className="flat-card group flex h-full flex-col p-5 transition-[transform,border-color] duration-300 ease-nice hover:-translate-y-0.5 hover:border-line-strong">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="flex items-center gap-1.5 text-[13px] text-ink-muted">
            <MapPin className="h-4 w-4 shrink-0" />
            <span className="truncate">{trip.destination || 'Unknown destination'}</span>
          </p>
          <h3 className="mt-1.5 truncate text-[17px] font-medium leading-snug text-ink" title={headline}>
            {headline}
          </h3>
        </div>
        <button
          type="button"
          onClick={() => onDelete(trip.id)}
          title="Delete this saved trip"
          aria-label={`Delete ${headline}`}
          className="shrink-0 rounded-lg border border-line p-2 text-ink-muted opacity-60 transition-colors duration-150 hover:border-negative/30 hover:text-negative group-hover:opacity-100 focus-visible:opacity-100"
        >
          <Trash2 className="h-4 w-4" />
        </button>
      </div>

      {chips.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {chips.map((c) => (
            <span
              key={c}
              className="rounded-md border border-line-soft bg-raised px-2 py-0.5 text-[12px] text-ink-soft"
            >
              {c}
            </span>
          ))}
        </div>
      )}

      <div className="min-h-4 flex-1" />

      <div className="flex items-center justify-between gap-3 border-t border-line-soft pt-4">
        <p className="flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[12px] text-ink-muted">
          <span className="inline-flex items-center gap-1.5">
            <CalendarDays className="h-3.5 w-3.5" />
            Saved {formatSavedOn(trip.created_at) || 'recently'}
          </span>
          {trip.origin ? (
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true">·</span>
              from {trip.origin}
            </span>
          ) : null}
        </p>
        <button
          type="button"
          onClick={() => onOpen(trip.id)}
          className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-lg border border-line bg-surface px-3.5 text-[13px] font-medium text-ink transition-colors duration-150 hover:bg-raised"
        >
          Open trip
          <ArrowRight className="h-3.5 w-3.5 text-ink-muted" />
        </button>
      </div>
    </article>
  );
}

function DashboardAtlas({
  trips,
  loading,
}: {
  trips: SavedItinerarySummary[] | null;
  loading: boolean;
}) {
  const theme = useTheme();
  const palette = useMemo(() => get3DPalette(theme), [theme]);
  const destinations = useMemo(
    () => Array.from(new Set(
      (trips ?? [])
        .map((trip) => (trip.destination || '').trim())
        .filter((name) => name.length > 0),
    )),
    [trips],
  );
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const destinationKey = destinations.join('|');
  const [resolved, setResolved] = useState<{ key: string; points: GlobePoint[] }>({ key: '', points: [] });

  useEffect(() => {
    let cancelled = false;
    if (destinations.length === 0) return;

    async function locate() {
      const found = await Promise.all(
        destinations.slice(0, 12).map(async (name, index): Promise<GlobePoint | null> => {
          const local = lookupCoordinate(name);
          if (local) {
            return { id: `trip-place-${index}`, name: local.name, lat: local.lat, lng: local.lng };
          }
          const remote = await geocodePlace(name);
          if (!remote) return null;
          return { id: `trip-place-${index}`, name: name.split(',')[0].trim() || remote.name, lat: remote.lat, lng: remote.lng };
        }),
      );
      if (cancelled) return;
      setResolved({ key: destinationKey, points: found.filter((point): point is GlobePoint => Boolean(point)) });
    }

    void locate();
    return () => { cancelled = true; };
  }, [destinations, destinationKey]);

  const resolving = destinations.length > 0 && resolved.key !== destinationKey;
  const points = useMemo(
    () => (resolved.key === destinationKey && destinations.length > 0 ? resolved.points : []),
    [resolved, destinationKey, destinations.length],
  );
  const selected = points.find((point) => point.id === selectedId) ?? null;

  const focus = useMemo(() => {
    if (points.length === 0) return null;
    const target = selected ?? points[0];
    return { lat: target.lat, lng: target.lng, key: `${target.id}:${target.lat}:${target.lng}` };
  }, [points, selected]);

  return (
    <section aria-labelledby="atlas-heading" className="relative mb-10 overflow-hidden rounded-2xl border border-line bg-surface">
      <ContourField className="text-ink" opacity={0.05} />
      <div className="relative grid items-center gap-8 p-6 sm:p-8 lg:grid-cols-[0.95fr_1.05fr] lg:gap-12">
        <div>
          <p className="font-mono text-[12px] text-accent">3D trip atlas</p>
          <h2 id="atlas-heading" className="mt-2.5 font-display text-display-md text-ink">
            {points.length > 0 ? 'Your journeys, plotted on one globe' : 'A world of trips starts here'}
          </h2>
          <p className="mt-3 max-w-md text-[14px] leading-relaxed text-ink-soft">
            {points.length > 0
              ? 'Every saved destination is pinned on this rendered globe. Drag to turn it, or select a pin to read its coordinates.'
              : 'Save your first itinerary and its destination will appear on this globe. Until then, take it for a spin.'}
          </p>
          <div className="mt-5 flex flex-wrap items-center gap-x-4 gap-y-2 font-mono text-[11px] text-ink-muted">
            <span className="inline-flex items-center gap-1.5">
              <Globe2 className="h-3.5 w-3.5" />
              {loading || resolving ? 'Locating destinations' : `${points.length} ${points.length === 1 ? 'place' : 'places'} pinned`}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-1.5 w-1.5 rounded-full bg-accent" />
              Open map data
            </span>
          </div>
        </div>

        <div className="overflow-hidden rounded-xl border border-line" style={{ backgroundColor: palette.stageBg }}>
          <div className="atlas-stage relative h-[280px] sm:h-[320px]">
            <ContourField className="text-[#f2e4cd]" opacity={0.09} />
            <div className="absolute inset-0">
              <AtlasGlobe
                points={points}
                selectedPointId={selectedId}
                onSelectPoint={setSelectedId}
                focus={focus}
                autoRotate={points.length === 0}
                interactive
                compact
                ariaLabel={
                  points.length > 0
                    ? `3D globe with ${points.length} saved destinations pinned`
                    : '3D globe of the world'
                }
              />
            </div>
          </div>
          <div
            className="relative flex items-center justify-between gap-3 border-t border-white/10 px-4 py-3 font-mono text-[10px] text-white/65"
            style={{ backgroundColor: palette.stageBg }}
          >
            <span className="truncate">
              {selected
                ? selected.name
                : points.length > 0
                  ? 'Drag to turn · select a pin'
                  : 'World view · drag to turn'}
            </span>
            <span className="shrink-0 text-white/45">
              {selected ? formatCoordinate(selected.lat, selected.lng) : `${points.length} / ${destinations.length} mapped`}
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

export default function Dashboard() {
  const navigate = useNavigate();
  const { user } = useAuth();
  const [trips, setTrips] = useState<SavedItinerarySummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setTrips(await fetchSavedItineraries());
    } catch (err) {
      setError(apiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const onDelete = async (id: number) => {
    if (!window.confirm('Delete this saved trip? The itinerary will be removed from your account.')) return;
    // Optimistic removal; restored below if the request fails.
    const previous = trips ?? [];
    setTrips(previous.filter((t) => t.id !== id));
    try {
      await deleteSavedItinerary(id);
    } catch (err) {
      setTrips(previous);
      setError(apiError(err));
    }
  };

  const totalDays = (trips ?? []).reduce((sum, t) => sum + (t.duration || 0), 0);
  const destinations = new Set((trips ?? []).map((t) => (t.destination || '').toLowerCase()).filter(Boolean));

  return (
    <div className="main-gradient min-h-screen text-ink">
      <header className="sticky top-0 z-30 border-b border-line bg-paper/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-wide items-center justify-between gap-4 px-4 sm:px-6">
          <Link to="/" className="flex items-center gap-2.5 text-ink">
            <BrandMark className="h-4 w-4 text-accent" />
            <span className="text-[17px] font-semibold tracking-[-0.01em]">XPLORA</span>
          </Link>

          <div className="flex shrink-0 items-center gap-2 sm:gap-3">
            <Link
              to="/compare"
              className="hidden h-9 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-surface hover:text-ink lg:flex"
            >
              <Compass className="h-4 w-4" />
              Compare
            </Link>
            <Link
              to="/journal"
              className="hidden h-9 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-surface hover:text-ink lg:flex"
            >
              <BookOpen className="h-4 w-4" />
              Journal
            </Link>
            <Link
              to="/radar"
              className="hidden h-9 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-surface hover:text-ink md:flex"
            >
              <CalendarRange className="h-4 w-4" />
              Radar
            </Link>
            <Link
              to="/phrases"
              className="hidden h-9 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-surface hover:text-ink md:flex"
            >
              <Languages className="h-4 w-4" />
              Phrasebook
            </Link>
            <ThemeToggle />
            <span className="mr-1 hidden max-w-[180px] truncate text-[13px] text-ink-muted sm:block">
              {user?.display_name || user?.email}
            </span>
            <button
              onClick={() => navigate('/app')}
              className="btn-accent flex h-9 items-center gap-1.5 rounded-lg px-3.5 text-[14px] font-medium"
            >
              <Plus className="h-4 w-4" />
              <span className="hidden sm:inline">Plan a trip</span>
              <span className="sm:hidden">Plan</span>
            </button>
            <button
              onClick={async () => {
                await signOut();
                navigate('/login', { replace: true });
              }}
              title="Sign out"
              aria-label="Sign out"
              className="flex h-9 w-9 items-center justify-center rounded-lg border border-line text-ink-soft transition-colors duration-150 hover:bg-surface hover:text-ink"
            >
              <LogOut className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-wide px-4 py-10 sm:px-6 sm:py-14">
        <div className="mb-8 max-w-xl">
          <p className="font-mono text-[12px] text-accent">Your atlas</p>
          <h1 className="mt-2 font-display text-[40px] leading-tight text-ink sm:text-[44px]">Saved trips</h1>
          <p className="mt-2 text-[15px] leading-relaxed text-ink-soft">
            Every plan the agents generated while you were signed in lives here. Open one to pick up
            exactly where you left off.
          </p>
        </div>

        <DashboardAtlas trips={trips} loading={loading} />

        {!loading && trips && trips.length > 0 && (
          <div className="mb-10 grid grid-cols-2 gap-4 md:grid-cols-4">
            {[
              { label: 'Trips saved', value: trips.length },
              { label: 'Destinations', value: destinations.size },
              { label: 'Days planned', value: totalDays, },
              { label: 'Latest trip', value: formatSavedOn(trips[0].created_at) || '—', small: true },
            ].map((s) => (
              <div key={s.label} className="rounded-xl border border-line bg-surface px-5 py-4">
                <p className="text-[13px] text-ink-soft">{s.label}</p>
                <p
                  className={`mt-1.5 font-medium tabular-nums text-ink ${
                    s.small ? 'text-[16px] leading-[28px]' : 'text-[28px] leading-[28px]'
                  }`}
                >
                  {s.value}
                </p>
              </div>
            ))}
          </div>
        )}

        {error && (
          <div className="mb-6 flex items-center justify-between gap-3 rounded-xl border border-negative/25 bg-negative/[0.05] px-4 py-3 text-[13px] text-negative">
            <span>{error}</span>
            <button
              onClick={load}
              className="shrink-0 rounded-lg border border-negative/30 px-3 py-1.5 text-[13px] font-medium transition-colors hover:bg-negative/10"
            >
              Retry
            </button>
          </div>
        )}

        {loading ? (
          <div className="flex items-center justify-center gap-2.5 py-24 text-ink-muted">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span className="text-[13px]">Loading your trips</span>
          </div>
        ) : !trips || trips.length === 0 ? (
          <div className="relative max-w-xl overflow-hidden rounded-2xl border border-line bg-surface p-8 sm:p-10">
            <ContourField className="text-ink" opacity={0.07} />
            <StampSeal className="pointer-events-none absolute -right-10 -top-10 h-40 w-40 text-accent/20" />
            <div className="relative">
              <p className="font-mono text-[12px] text-accent">Empty atlas</p>
              <h2 className="mt-2 text-[22px] font-medium text-ink">No saved trips yet</h2>
              <p className="mt-2 max-w-md text-[14px] leading-relaxed text-ink-soft">
                Plan your first journey and it will be archived here automatically — day-by-day schedule,
                costs, transport and local insights included.
              </p>
              <button
                onClick={() => navigate('/app')}
                className="btn-accent mt-6 inline-flex h-11 items-center gap-2 rounded-lg px-5 text-[14px] font-medium"
              >
                <Plus className="h-4 w-4" />
                Plan your first trip
              </button>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {trips.map((trip, index) => (
              <Reveal key={trip.id} delay={(index % 3) * 70} className="h-full">
                <TripCard
                  trip={trip}
                  onOpen={(id) => navigate(`/app?trip=${id}`)}
                  onDelete={onDelete}
                />
              </Reveal>
            ))}
          </div>
        )}
      </main>
    </div>
  );
}
