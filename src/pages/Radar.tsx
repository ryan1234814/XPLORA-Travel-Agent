import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  CalendarRange,
  MapPin,
  RotateCcw,
  Search,
  Sparkles,
  TrendingUp,
  Users,
  Wallet,
} from 'lucide-react';
import SectionHeader from '../components/SectionHeader';
import { RADAR_REGIONS, SEASONAL_EVENTS, type SeasonalEvent } from '../data/festivals';
import {
  CATEGORY_LABELS,
  DEFAULT_RADAR_FILTERS,
  LEVEL_LABELS,
  MONTH_NAMES,
  MONTH_SHORT,
  RADAR_CATEGORIES,
  RADAR_LEVELS,
  filterEvents,
  isFilterActive,
  monthEventCounts,
  sortByUpcoming,
  type RadarFilters,
} from '../utils/radar';

const CROWD_HINT: Record<string, string> = {
  low: 'Quiet',
  medium: 'Busy',
  high: 'Very busy',
};

function levelTone(level: string): string {
  if (level === 'high') return 'border-negative/25 bg-negative/[0.06] text-negative';
  if (level === 'medium') return 'border-warning/30 bg-warning/[0.08] text-ink-soft';
  return 'border-positive/25 bg-positive/[0.07] text-ink-soft';
}

function EventCard({ event }: { event: SeasonalEvent }) {
  return (
    <article className="flat-card flex flex-col p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="rounded-full border border-line px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-ink-muted">
          {CATEGORY_LABELS[event.category]}
        </span>
        <span className="font-mono text-[11px] text-accent">{event.window}</span>
      </div>

      <h3 className="mt-3 font-display text-[25px] leading-tight text-ink">{event.name}</h3>
      <p className="mt-1.5 flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[13px] font-medium text-ink-soft">
        <MapPin className="h-3.5 w-3.5 shrink-0 text-accent" />
        {event.place}
        <span className="text-ink-muted">· {event.country}</span>
        <span className="text-ink-muted">· {event.region}</span>
      </p>
      <p className="mt-2.5 text-[13px] leading-relaxed text-ink-soft">{event.description}</p>

      <div className="mt-3 flex flex-wrap gap-2">
        <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${levelTone(event.crowd)}`}>
          <Users className="h-3 w-3" />
          Crowd: {LEVEL_LABELS[event.crowd]} · {CROWD_HINT[event.crowd]}
        </span>
        <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${levelTone(event.budget)}`}>
          <Wallet className="h-3 w-3" />
          Budget: {LEVEL_LABELS[event.budget]}
        </span>
      </div>

      <div className="mt-auto space-y-2 pt-4">
        <div className="rounded-lg border border-line bg-paper p-3">
          <p className="flex items-center gap-1.5 text-[11px] font-medium text-ink">
            <TrendingUp className="h-3.5 w-3.5 text-negative" />
            Price watch
          </p>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">{event.priceNote}</p>
        </div>
        <div className="rounded-lg border border-line bg-paper p-3">
          <p className="flex items-center gap-1.5 text-[11px] font-medium text-ink">
            <Sparkles className="h-3.5 w-3.5 text-positive" />
            Shoulder-season idea
          </p>
          <p className="mt-1 text-[12px] leading-relaxed text-ink-soft">{event.shoulder}</p>
        </div>
      </div>
    </article>
  );
}

export default function Radar() {
  const currentMonth = useMemo(() => new Date().getMonth() + 1, []);
  const [filters, setFilters] = useState<RadarFilters>(DEFAULT_RADAR_FILTERS);

  const baseEvents = useMemo(
    () => filterEvents(SEASONAL_EVENTS, { ...filters, month: 'all' }),
    [filters],
  );
  const counts = useMemo(() => monthEventCounts(baseEvents), [baseEvents]);
  const results = useMemo(
    () =>
      sortByUpcoming(
        filterEvents(SEASONAL_EVENTS, filters),
        filters.month === 'all' ? currentMonth : filters.month,
      ),
    [filters, currentMonth],
  );
  const active = isFilterActive(filters);

  const update = (patch: Partial<RadarFilters>) => {
    setFilters((prev) => ({ ...prev, ...patch }));
  };

  const clear = () => setFilters(DEFAULT_RADAR_FILTERS);

  return (
    <div className="min-h-screen bg-paper text-ink">
      <SectionHeader current="radar" />

      <main id="main" className="mx-auto max-w-wide px-4 py-10 sm:px-6 sm:py-14">
        <div className="max-w-2xl">
          <p className="font-mono text-[12px] text-accent">Festival &amp; Seasonal Radar</p>
          <h1 className="mt-2 font-display text-[clamp(2.4rem,5vw,3.5rem)] leading-[1.05] text-ink">
            Pick the season before the flight.
          </h1>
          <p className="mt-3 text-[15px] leading-relaxed text-ink-soft">
            A year-round calendar of festivals, cultural moments, music events and natural
            phenomena. Filter by month, region, crowd level and budget. Each card flags the
            price spike and a calmer shoulder-season idea.
          </p>
        </div>

        {/* Month timeline */}
        <section aria-label="Month timeline" className="mt-8">
          <div className="mb-2 flex items-baseline justify-between gap-3">
            <h2 className="text-[13px] font-medium text-ink-soft">When are you travelling?</h2>
            <span className="text-[12px] text-ink-muted">Counts follow the other filters</span>
          </div>
          <div className="no-scrollbar flex gap-2 overflow-x-auto pb-1">
            <button
              type="button"
              onClick={() => update({ month: 'all' })}
              aria-pressed={filters.month === 'all'}
              className={`choice flex min-w-[86px] flex-1 flex-col items-start rounded-xl px-3 py-2.5 text-left ${
                filters.month === 'all' ? 'choice-on' : ''
              }`}
            >
              <span className="text-[12px] font-medium">All year</span>
              <span className={`tnum mt-0.5 font-mono text-[10px] ${filters.month === 'all' ? 'text-paper/75' : 'text-ink-muted'}`}>
                {baseEvents.length} events
              </span>
            </button>
            {MONTH_SHORT.map((label, index) => {
              const month = index + 1;
              const selected = filters.month === month;
              const isNow = month === currentMonth;
              return (
                <button
                  key={label}
                  type="button"
                  onClick={() => update({ month: selected ? 'all' : month })}
                  aria-pressed={selected}
                  aria-label={`${MONTH_NAMES[index]}: ${counts[index]} ${counts[index] === 1 ? 'event' : 'events'}`}
                  className={`choice relative flex min-w-[74px] flex-1 flex-col items-start rounded-xl px-3 py-2.5 text-left ${
                    selected ? 'choice-on' : ''
                  }`}
                >
                  <span className="flex items-center gap-1.5 text-[12px] font-medium">
                    {label}
                    {isNow && (
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${selected ? 'bg-paper' : 'bg-accent'}`}
                        title="Current month"
                      />
                    )}
                  </span>
                  <span className={`tnum mt-0.5 font-mono text-[10px] ${selected ? 'text-paper/75' : 'text-ink-muted'}`}>
                    {counts[index]} {counts[index] === 1 ? 'event' : 'events'}
                  </span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Filters */}
        <section aria-label="Filters" className="mt-6 rounded-2xl border border-line bg-surface p-4 sm:p-5">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            <label className="block">
              <span className="mb-1 block text-[12px] text-ink-muted">Region</span>
              <select
                value={filters.region}
                onChange={(e) => update({ region: e.target.value as RadarFilters['region'] })}
                className="field h-10 w-full px-3 text-[13px] outline-none"
              >
                <option value="all">All regions</option>
                {RADAR_REGIONS.map((region) => (
                  <option key={region} value={region}>{region}</option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[12px] text-ink-muted">Type</span>
              <select
                value={filters.category}
                onChange={(e) => update({ category: e.target.value as RadarFilters['category'] })}
                className="field h-10 w-full px-3 text-[13px] outline-none"
              >
                <option value="all">All types</option>
                {RADAR_CATEGORIES.map((category) => (
                  <option key={category} value={category}>{CATEGORY_LABELS[category]}</option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[12px] text-ink-muted">Crowd level</span>
              <select
                value={filters.crowd}
                onChange={(e) => update({ crowd: e.target.value as RadarFilters['crowd'] })}
                className="field h-10 w-full px-3 text-[13px] outline-none"
              >
                <option value="all">Any crowd</option>
                {RADAR_LEVELS.map((level) => (
                  <option key={level} value={level}>{LEVEL_LABELS[level]}</option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[12px] text-ink-muted">Budget level</span>
              <select
                value={filters.budget}
                onChange={(e) => update({ budget: e.target.value as RadarFilters['budget'] })}
                className="field h-10 w-full px-3 text-[13px] outline-none"
              >
                <option value="all">Any budget</option>
                {RADAR_LEVELS.map((level) => (
                  <option key={level} value={level}>{LEVEL_LABELS[level]}</option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[12px] text-ink-muted">Search</span>
              <div className="relative">
                <Search aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-muted" />
                <input
                  type="search"
                  value={filters.query}
                  onChange={(e) => update({ query: e.target.value })}
                  placeholder="City, country or event"
                  className="field h-10 w-full pl-8 pr-3 text-[13px] outline-none"
                />
              </div>
            </label>
          </div>

          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <p className="flex items-center gap-1.5 text-[12px] text-ink-muted">
              <CalendarRange className="h-3.5 w-3.5" />
              {results.length} {results.length === 1 ? 'event' : 'events'}
              {filters.month !== 'all' ? ` in ${MONTH_NAMES[filters.month - 1]}` : ' across the year'}
            </p>
            {active && (
              <button
                type="button"
                onClick={clear}
                className="btn-secondary inline-flex h-8 items-center gap-1.5 px-3 text-[12px] font-medium"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Clear filters
              </button>
            )}
          </div>
        </section>

        {/* Results */}
        {results.length === 0 ? (
          <div className="mt-8 rounded-2xl border border-dashed border-line-strong px-6 py-12 text-center">
            <CalendarRange className="mx-auto h-6 w-6 text-ink-muted" />
            <p className="mt-3 text-[15px] font-medium text-ink">No events match these filters</p>
            <p className="mx-auto mt-1 max-w-sm text-[13px] leading-relaxed text-ink-muted">
              Try another month or region, or clear the filters to see the full calendar.
            </p>
            <button
              type="button"
              onClick={clear}
              className="btn-accent mt-4 inline-flex h-9 items-center gap-1.5 px-4 text-[13px] font-medium"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Show all events
            </button>
          </div>
        ) : (
          <div className="mt-7 grid gap-5 md:grid-cols-2 xl:grid-cols-3">
            {results.map((event) => (
              <EventCard key={event.id} event={event} />
            ))}
          </div>
        )}

        <div className="mt-8 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-line bg-surface px-5 py-4 text-[13px] text-ink-soft">
          <p>
            Dates follow each event&apos;s usual yearly window and can shift by a week or two. Confirm
            local listings before you book.
          </p>
          <Link
            to="/phrases"
            className="inline-flex items-center gap-1.5 font-medium text-accent transition-colors hover:text-accent-hover"
          >
            Learn local phrases for the trip
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </main>
    </div>
  );
}
