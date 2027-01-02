import { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  ArrowRight, CalendarDays, Loader2, LogOut, MapPin, Plus, Trash2,
} from 'lucide-react';
import BrandMark from '../components/BrandMark';
import ThemeToggle from '../components/ThemeToggle';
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
    <article className="flat-card group flex flex-col p-5">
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
        <div className="mb-10 max-w-xl">
          <h1 className="font-display text-[40px] leading-tight text-ink sm:text-[44px]">Saved trips</h1>
          <p className="mt-2 text-[15px] leading-relaxed text-ink-soft">
            Every plan the agents generated while you were signed in lives here. Open one to pick up
            exactly where you left off.
          </p>
        </div>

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
          <div className="max-w-xl rounded-2xl border border-line bg-surface p-8 sm:p-10">
            <h2 className="text-[20px] font-medium text-ink">No saved trips yet</h2>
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
        ) : (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
            {trips.map((trip) => (
              <TripCard
                key={trip.id}
                trip={trip}
                onOpen={(id) => navigate(`/app?trip=${id}`)}
                onDelete={onDelete}
              />
            ))}
          </div>
        )}
      </main>
    </div>
  );
}
