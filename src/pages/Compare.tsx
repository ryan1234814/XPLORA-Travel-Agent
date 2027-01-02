import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  AlertCircle,
  CalendarRange,
  Compass,
  Globe2,
  Loader2,
  MapPin,
  Plane,
  ShieldCheck,
  Sparkles,
  Thermometer,
  Users,
  Wallet,
} from 'lucide-react';
import SectionHeader from '../components/SectionHeader';
import AtlasGlobe from '../components/AtlasGlobe';
import ContourField from '../components/ContourField';
import { formatCoordinate, formatDistanceKm } from '../utils/geo';
import { apiError } from '../utils/auth';
import { fetchCompareCatalog, postCompare } from '../utils/compareApi';
import {
  COMPARE_MONTHS,
  COMPARE_TIERS,
  FALLBACK_DESTINATION_NAMES,
  buildCompareGlobe,
  costBarRatio,
  formatFlightHours,
  formatLocalCost,
  formatUsd,
  matchDestination,
  validateComparePicks,
  weatherTone,
  type CompareBudgetTier,
  type CompareCatalogItem,
  type CompareResponse,
  type CompareResult,
} from '../utils/compare';

const HIGHLIGHT_LABELS: Array<{ key: keyof CompareResponse['highlights']; label: string }> = [
  { key: 'cheapest', label: 'Best value' },
  { key: 'closest', label: 'Closest to home' },
  { key: 'warmest', label: 'Warmest' },
  { key: 'calmest', label: 'Calmest' },
];

const CROWD_TONE: Record<string, string> = {
  low: 'border-positive/25 bg-positive/[0.07] text-ink-soft',
  medium: 'border-warning/30 bg-warning/[0.08] text-ink-soft',
  high: 'border-negative/25 bg-negative/[0.06] text-negative',
};

function Row({ label, icon, children }: { label: string; icon: ReactNode; children: ReactNode }) {
  return (
    <div className="border-t border-line-soft px-5 py-3.5">
      <p className="flex items-center gap-1.5 text-[11px] font-medium uppercase tracking-wider text-ink-muted">
        {icon}
        {label}
      </p>
      <div className="mt-1.5">{children}</div>
    </div>
  );
}

function CompareCard({
  result,
  maxCost,
  highlights,
  selected,
  onSelect,
}: {
  result: CompareResult;
  maxCost: number;
  highlights: CompareResponse['highlights'];
  selected: boolean;
  onSelect: () => void;
}) {
  const badges = HIGHLIGHT_LABELS.filter(({ key }) => highlights[key] === result.name).map(({ label }) => label);
  const ratio = costBarRatio(result.daily_cost.usd_low, [result.daily_cost.usd_low, maxCost]);

  return (
    <article
      className={`flat-card flex flex-col transition-[border-color,box-shadow] duration-200 ${
        selected ? 'border-accent/50 shadow-soft' : ''
      }`}
    >
      <button
        type="button"
        onClick={onSelect}
        className="flex items-start justify-between gap-3 px-5 pt-5 text-left"
        aria-pressed={selected}
      >
        <span className="min-w-0">
          <span className="block font-display text-[28px] leading-tight text-ink">{result.name}</span>
          <span className="mt-1 flex items-center gap-1.5 text-[13px] text-ink-muted">
            <MapPin className="h-3.5 w-3.5 shrink-0 text-accent" />
            {result.country}
          </span>
        </span>
        <span className="flex shrink-0 flex-col items-end gap-1">
          <span className="rounded-full border border-line px-2.5 py-0.5 font-mono text-[10px] text-ink-muted">
            {result.currency.code}
          </span>
          <span
            className={`rounded-full border px-2 py-0.5 font-mono text-[10px] ${
              result.source === 'web_search'
                ? 'border-accent/30 bg-accent-soft text-accent'
                : 'border-line text-ink-muted'
            }`}
          >
            {result.source === 'web_search' ? 'Web research' : 'Atlas'}
          </span>
        </span>
      </button>

      {badges.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-1.5 px-5">
          {badges.map((badge) => (
            <span
              key={badge}
              className="inline-flex items-center gap-1 rounded-full border border-accent/30 bg-accent-soft px-2.5 py-0.5 text-[11px] font-medium text-accent"
            >
              <Sparkles className="h-3 w-3" />
              {badge}
            </span>
          ))}
        </div>
      )}

      <div className="mt-4 flex flex-wrap gap-1.5 px-5">
        {result.vibes.map((vibe) => (
          <span
            key={vibe}
            className="rounded-md border border-line-soft bg-raised px-2 py-0.5 text-[12px] text-ink-soft"
          >
            {vibe}
          </span>
        ))}
      </div>

      <div className="mt-4 flex-1">
        <Row label="Weather in travel month" icon={<Thermometer className="h-3.5 w-3.5" />}>
          <p className="text-[15px] font-medium text-ink">
            {result.weather.avg_high_c}° / {result.weather.avg_low_c}°C
            <span className="ml-2 text-[12px] font-normal text-ink-muted">{result.weather.month_name}</span>
          </p>
          <p className={`mt-1 text-[13px] leading-relaxed ${weatherTone(result.weather.rain_index)}`}>
            {result.weather.temperature_label} · {result.weather.condition}
          </p>
        </Row>

        <Row label="Daily cost estimate" icon={<Wallet className="h-3.5 w-3.5" />}>
          <p className="tnum text-[15px] font-medium text-ink">
            {formatUsd(result.daily_cost.usd_low, result.daily_cost.usd_high)}
            <span className="ml-1 text-[12px] font-normal text-ink-muted">/ person / day</span>
          </p>
          <p className="tnum mt-0.5 text-[13px] text-ink-soft">
            {formatLocalCost(result.daily_cost.symbol, result.daily_cost.local_low)}–
            {formatLocalCost(result.daily_cost.symbol, result.daily_cost.local_high)}{' '}
            <span className="text-ink-muted">{result.daily_cost.code} · {result.daily_cost.tier}</span>
          </p>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-raised" aria-hidden="true">
            <div
              className="h-full rounded-full bg-accent transition-[width] duration-500"
              style={{ width: `${Math.round(ratio * 100)}%` }}
            />
          </div>
        </Row>

        <Row label="Distance from home" icon={<Plane className="h-3.5 w-3.5" />}>
          {result.distance ? (
            <>
              <p className="tnum text-[15px] font-medium text-ink">
                {formatDistanceKm(result.distance.km)}
                <span className="ml-2 text-[12px] font-normal text-ink-muted">
                  from {result.distance.from}
                </span>
              </p>
              <p className="tnum mt-0.5 text-[13px] text-ink-soft">
                About {formatFlightHours(result.distance.flight_hours)} by air
              </p>
            </>
          ) : (
            <p className="text-[13px] text-ink-muted">Add a home city to see distance and flight time.</p>
          )}
        </Row>

        <Row label="Best season" icon={<CalendarRange className="h-3.5 w-3.5" />}>
          <p className="text-[15px] font-medium text-ink">{result.best_season.label}</p>
          <p className="mt-0.5 text-[13px] text-ink-soft">Peak season: {result.best_season.peak_label}</p>
        </Row>

        <Row label="Safety & crowd" icon={<ShieldCheck className="h-3.5 w-3.5" />}>
          <div className="flex flex-wrap gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-paper px-2.5 py-1 text-[12px] font-medium text-ink-soft">
              <ShieldCheck className="h-3 w-3 text-positive" />
              {result.safety.label} · {result.safety.score}/5
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[12px] font-medium ${
                CROWD_TONE[result.crowd.level] ?? 'border-line bg-paper text-ink-soft'
              }`}
            >
              <Users className="h-3 w-3" />
              {result.crowd.label}
            </span>
          </div>
          <p className="mt-1.5 text-[12px] leading-relaxed text-ink-muted">{result.crowd.note}</p>
        </Row>
      </div>

      {(result.source === 'web_search' || (result.sources && result.sources.length > 0)) && (
        <div className="border-t border-line-soft px-5 py-3.5">
          {result.sources && result.sources.length > 0 && (
            <>
              <p className="text-[11px] font-medium uppercase tracking-wider text-ink-muted">
                Web sources
              </p>
              <ul className="mt-1.5 space-y-1">
                {result.sources.slice(0, 3).map((source) => (
                  <li key={source.url} className="truncate text-[12px]">
                    <a
                      href={source.url}
                      target="_blank"
                      rel="noopener noreferrer nofollow"
                      className="text-accent underline-offset-2 transition-colors hover:text-accent-hover hover:underline"
                    >
                      {source.title || source.url}
                    </a>
                  </li>
                ))}
              </ul>
            </>
          )}
          {result.research_notes && result.research_notes.length > 0 && (
            <ul className="mt-2 space-y-1">
              {result.research_notes.map((note) => (
                <li key={note} className="text-[11px] leading-relaxed text-ink-muted">
                  {note}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </article>
  );
}

export default function Compare() {
  const currentMonth = useMemo(() => new Date().getMonth() + 1, []);
  const [searchParams] = useSearchParams();
  const initialA = searchParams.get('a') || '';
  const initialB = searchParams.get('b') || '';
  const initialC = searchParams.get('c') || '';

  const [picks, setPicks] = useState<string[]>([initialA, initialB, initialC || '']);
  const [origin, setOrigin] = useState(searchParams.get('origin') || '');
  const [month, setMonth] = useState<number>(() => {
    const raw = Number(searchParams.get('month'));
    return raw >= 1 && raw <= 12 ? raw : currentMonth;
  });
  const [tier, setTier] = useState<CompareBudgetTier>('Premier');
  const [catalog, setCatalog] = useState<CompareCatalogItem[]>([]);
  const [data, setData] = useState<CompareResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [selectedPointId, setSelectedPointId] = useState<string | null>(null);
  const resultsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    fetchCompareCatalog()
      .then((items) => {
        if (!cancelled) setCatalog(items);
      })
      .catch(() => {
        /* catalog is a convenience; the fallback name list still works */
      });
    return () => { cancelled = true; };
  }, []);

  const names = useMemo(
    () => (catalog.length ? catalog.map((item) => item.name) : FALLBACK_DESTINATION_NAMES),
    [catalog],
  );

  const updatePick = (index: number, value: string) => {
    setPicks((prev) => {
      const next = [...prev];
      next[index] = value;
      return next;
    });
    setError(null);
  };

  const handleCompare = async () => {
    const cleaned = picks.map((p) => p.trim());
    const pickError = validateComparePicks(cleaned);
    if (pickError) {
      setError(pickError);
      return;
    }
    const canonical = cleaned.filter(Boolean).map((p) => matchDestination(p, names) ?? p);
    const canonicalError = validateComparePicks(canonical);
    if (canonicalError) {
      setError(canonicalError);
      return;
    }
    const canonicalOrigin = origin.trim() ? matchDestination(origin, names) ?? origin.trim() : '';

    setLoading(true);
    setError(null);
    setSelectedPointId(null);
    try {
      const response = await postCompare({
        destinations: canonical,
        origin: canonicalOrigin || undefined,
        month,
        budgetTier: tier,
      });
      setData(response);
      requestAnimationFrame(() => {
        resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    } catch (err) {
      setData(null);
      setError(apiError(err));
    } finally {
      setLoading(false);
    }
  };

  const globe = useMemo(
    () => (data ? buildCompareGlobe(data.origin, data.results) : null),
    [data],
  );
  const selectedPoint = useMemo(
    () => globe?.points.find((point) => point.id === selectedPointId) ?? null,
    [globe, selectedPointId],
  );
  const maxCost = useMemo(
    () => (data?.results.length ? Math.max(...data.results.map((r) => r.daily_cost.usd_low)) : 0),
    [data],
  );

  return (
    <div className="min-h-screen bg-paper text-ink">
      <SectionHeader current="compare" />

      <main id="main" className="mx-auto max-w-wide px-4 py-10 sm:px-6 sm:py-14">
        <div className="max-w-2xl">
          <p className="font-mono text-[12px] text-accent">Destination Compare</p>
          <h1 className="mt-2 font-display text-[clamp(2.4rem,5vw,3.5rem)] leading-[1.05] text-ink">
            Pick the place before the flight.
          </h1>
          <p className="mt-3 text-[15px] leading-relaxed text-ink-soft">
            Not sure where to go yet? Put 2 or 3 places side by side and compare weather for your
            travel month, daily cost, distance from home, best season, safety, crowd level and vibe.
            Any place you type works: atlas cities answer instantly, and every other place is
            researched live from the web by the backend. Every candidate is plotted on one 3D globe
            with arcs from your origin.
          </p>
        </div>

        {/* Picker */}
        <section aria-label="Choose destinations" className="mt-8 rounded-2xl border border-line bg-surface p-4 sm:p-5">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {[0, 1, 2].map((index) => (
              <label key={index} className="block">
                <span className="mb-1 block text-[12px] text-ink-muted">
                  {index === 2 ? 'Third destination (optional)' : `Destination ${index + 1}`}
                </span>
                <div className="relative">
                  <MapPin aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-muted" />
                  <input
                    type="text"
                    list="compare-destinations"
                    value={picks[index] ?? ''}
                    onChange={(e) => updatePick(index, e.target.value)}
                    placeholder={index === 0 ? 'e.g. Kyoto' : index === 1 ? 'e.g. Ljubljana' : 'e.g. Valparaíso'}
                    aria-label={index === 2 ? 'Third destination (optional)' : `Destination ${index + 1}`}
                    className="field h-10 w-full pl-8 pr-3 text-[13px] outline-none"
                  />
                </div>
              </label>
            ))}

            <label className="block">
              <span className="mb-1 block text-[12px] text-ink-muted">Leaving from (optional)</span>
              <div className="relative">
                <Plane aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-muted" />
                <input
                  type="text"
                  list="compare-destinations"
                  value={origin}
                  onChange={(e) => setOrigin(e.target.value)}
                  placeholder="Any city, e.g. Jaipur"
                  className="field h-10 w-full pl-8 pr-3 text-[13px] outline-none"
                />
              </div>
            </label>
          </div>

          <datalist id="compare-destinations">
            {names.map((name) => (
              <option key={name} value={name} />
            ))}
          </datalist>

          <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <label className="block">
              <span className="mb-1 block text-[12px] text-ink-muted">Travel month</span>
              <select
                value={month}
                onChange={(e) => setMonth(Number(e.target.value))}
                className="field h-10 w-full px-3 text-[13px] outline-none"
              >
                {COMPARE_MONTHS.map((name, index) => (
                  <option key={name} value={index + 1}>
                    {name}
                    {index + 1 === currentMonth ? ' (this month)' : ''}
                  </option>
                ))}
              </select>
            </label>

            <label className="block">
              <span className="mb-1 block text-[12px] text-ink-muted">Budget tier</span>
              <select
                value={tier}
                onChange={(e) => setTier(e.target.value as CompareBudgetTier)}
                className="field h-10 w-full px-3 text-[13px] outline-none"
              >
                {COMPARE_TIERS.map((name) => (
                  <option key={name} value={name}>{name}</option>
                ))}
              </select>
            </label>

            <div className="flex items-end sm:col-span-2 lg:col-span-2">
              <button
                type="button"
                onClick={handleCompare}
                disabled={loading}
                className="btn-accent inline-flex h-10 w-full items-center justify-center gap-2 px-4 text-[13px] font-medium lg:w-auto"
              >
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Compass className="h-4 w-4" />}
                {loading ? 'Comparing' : 'Compare destinations'}
              </button>
            </div>
          </div>

          {error && (
            <div
              role="alert"
              className="mt-3 flex items-start gap-2.5 rounded-lg border border-negative/25 bg-negative/[0.05] px-4 py-3 text-[13px] text-negative"
            >
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          {loading && (
            <p className="mt-3 flex items-center gap-2 text-[12px] text-ink-muted">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Checking the atlas and researching any new places with live web search. This can take
              a few seconds.
            </p>
          )}
          <p className="mt-3 text-[12px] leading-relaxed text-ink-muted">
            Atlas cities use curated planning estimates. Any other typed place is geocoded and
            researched from live web results (no AI guesses); figures are estimates. Confirm
            opening hours, entry rules and local advisories before you book.
          </p>
        </section>

        {/* Results */}
        <div ref={resultsRef} className="scroll-mt-24">
          {data && globe ? (
            <>
              <div className="mt-10 flex flex-wrap items-end justify-between gap-3">
                <div>
                  <p className="font-mono text-[12px] text-accent">
                    {data.month_name} · {data.budget_tier} budget
                  </p>
                  <h2 className="mt-1 font-display text-[30px] leading-tight text-ink">
                    {data.results.map((r) => r.name).join(' vs ')}
                  </h2>
                </div>
                {data.origin && (
                  <p className="text-[13px] text-ink-muted">
                    Distances measured from <span className="font-medium text-ink-soft">{data.origin.name}</span>
                  </p>
                )}
              </div>

              <div className="mt-5 grid gap-5 md:grid-cols-2 xl:grid-cols-3">
                {data.results.map((result, index) => (
                  <CompareCard
                    key={result.name}
                    result={result}
                    maxCost={maxCost}
                    highlights={data.highlights}
                    selected={selectedPointId === `candidate-${index}`}
                    onSelect={() => setSelectedPointId(`candidate-${index}`)}
                  />
                ))}
              </div>

              {/* Globe */}
              <section aria-label="Candidates on the globe" className="flat-card mt-6 overflow-hidden">
                <div className="flex flex-wrap items-end justify-between gap-3 px-5 pb-4 pt-5 sm:px-6">
                  <div>
                    <p className="text-[12px] text-ink-muted">Candidate cities</p>
                    <h3 className="mt-1 font-display text-[24px] leading-tight text-ink">
                      One world, side by side
                    </h3>
                  </div>
                  <span className="inline-flex items-center gap-2 text-[12px] text-ink-muted">
                    <span className="h-1.5 w-1.5 rounded-full bg-accent" />
                    {globe.points.length} {globe.points.length === 1 ? 'place' : 'places'} · {globe.routes.length}{' '}
                    {globe.routes.length === 1 ? 'arc' : 'arcs'}
                  </span>
                </div>

                <div className="atlas-stage relative h-[320px] border-y border-line sm:h-[380px]">
                  <ContourField className="text-[#f2e4cd]" opacity={0.08} />
                  <div className="absolute inset-0">
                    <AtlasGlobe
                      points={globe.points}
                      routes={globe.routes}
                      selectedPointId={selectedPointId}
                      onSelectPoint={setSelectedPointId}
                      focus={globe.focus}
                      autoRotate={false}
                      interactive
                      compact
                      ariaLabel={`3D globe comparing ${data.results.map((r) => r.name).join(', ')}`}
                    />
                  </div>
                  <div className="pointer-events-none absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-black/55 px-2.5 py-1.5 font-mono text-[10px] text-white/80 backdrop-blur-sm">
                    <Globe2 className="h-3 w-3" />
                    {data.origin ? 'Arcs from your origin' : 'Candidates on one globe'}
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 font-mono text-[11px] text-ink-muted sm:px-6">
                  <span className="truncate">
                    {selectedPoint ? `${selectedPoint.name}${selectedPoint.meta ? ` · ${selectedPoint.meta}` : ''}` : 'Drag to turn · select a pin'}
                  </span>
                  <span className="shrink-0">
                    {selectedPoint
                      ? formatCoordinate(selectedPoint.lat, selectedPoint.lng)
                      : data.origin
                        ? `Origin: ${data.origin.name}`
                        : 'No origin set'}
                  </span>
                </div>
              </section>
            </>
          ) : (
            <div className="mt-10 grid items-center gap-8 rounded-2xl border border-dashed border-line-strong bg-surface p-6 sm:p-8 lg:grid-cols-[1fr_1fr]">
              <div>
                <p className="font-mono text-[12px] text-accent">Compare lab</p>
                <h2 className="mt-2 font-display text-[26px] leading-tight text-ink">
                  Two cities, one clear answer
                </h2>
                <p className="mt-2 max-w-md text-[14px] leading-relaxed text-ink-soft">
                  Choose two or three cities above, set your travel month and home city, then run the
                  comparison. You will see each city's weather, costs, distance, best season, safety,
                  crowd and vibe — plus every candidate on the globe.
                </p>
                <Link
                  to="/radar"
                  className="mt-4 inline-flex items-center gap-1.5 text-[13px] font-medium text-accent transition-colors hover:text-accent-hover"
                >
                  Check festivals for your month
                  <CalendarRange className="h-3.5 w-3.5" />
                </Link>
              </div>
              <div className="overflow-hidden rounded-xl border border-line">
                <div className="atlas-stage relative h-[240px] sm:h-[280px]">
                  <ContourField className="text-[#f2e4cd]" opacity={0.08} />
                  <div className="absolute inset-0">
                    <AtlasGlobe
                      autoRotate
                      interactive
                      compact
                      ariaLabel="3D globe preview. Pick destinations to compare them."
                    />
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}
