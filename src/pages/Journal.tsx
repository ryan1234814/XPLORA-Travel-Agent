import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertCircle,
  CalendarDays,
  Check,
  Compass,
  Globe2,
  Loader2,
  MapPin,
  Pencil,
  Plus,
  Star,
  Trash2,
  X,
} from 'lucide-react';
import SectionHeader from '../components/SectionHeader';
import AtlasGlobe from '../components/AtlasGlobe';
import ContourField from '../components/ContourField';
import StampSeal from '../components/StampSeal';
import { lookupCoordinate } from '../data/destinations';
import { geocodePlace } from '../utils/geocode';
import { apiError } from '../utils/auth';
import { formatCoordinate, formatDistanceKm } from '../utils/geo';
import {
  buildJournalGlobe,
  computeJournalStats,
  entryToDraft,
  formatJournalDateRange,
  isSafePhotoUrl,
  parseHighlights,
  sortJournalEntries,
  validateJournalDraft,
  EMPTY_JOURNAL_DRAFT,
  type JournalDraft,
  type JournalEntry,
} from '../utils/journal';
import {
  createJournalEntry,
  deleteJournalEntry,
  fetchJournalEntries,
  updateJournalEntry,
} from '../utils/journalApi';
import { FALLBACK_DESTINATION_NAMES } from '../utils/compare';

function RatingPicker({ value, onChange }: { value: number | null; onChange: (next: number | null) => void }) {
  return (
    <div className="flex items-center gap-1" role="group" aria-label="Trip rating">
      {[1, 2, 3, 4, 5].map((star) => {
        const active = value !== null && star <= value;
        return (
          <button
            key={star}
            type="button"
            onClick={() => onChange(value === star ? null : star)}
            aria-label={`${star} star${star === 1 ? '' : 's'}`}
            aria-pressed={value === star}
            className={`flex h-8 w-8 items-center justify-center rounded-lg border transition-colors duration-150 ${
              active
                ? 'border-accent/45 bg-accent-soft text-accent'
                : 'border-line bg-surface text-ink-muted hover:text-ink'
            }`}
          >
            <Star className={`h-4 w-4 ${active ? 'fill-current' : ''}`} />
          </button>
        );
      })}
      {value !== null && (
        <button
          type="button"
          onClick={() => onChange(null)}
          className="ml-1 text-[12px] text-ink-muted transition-colors hover:text-ink"
        >
          Clear
        </button>
      )}
    </div>
  );
}

function MemoryCard({
  entry,
  onEdit,
  onDelete,
  busy,
}: {
  entry: JournalEntry;
  onEdit: () => void;
  onDelete: () => void;
  busy: boolean;
}) {
  const photoOk = isSafePhotoUrl(entry.photo_url);
  const highlights = entry.highlights ?? [];
  return (
    <article className="flat-card flex flex-col overflow-hidden">
      {photoOk && (
        <img
          src={entry.photo_url as string}
          alt={`View of ${entry.destination}`}
          loading="lazy"
          referrerPolicy="no-referrer"
          className="h-44 w-full object-cover"
        />
      )}
      <div className="flex flex-1 flex-col p-5">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0">
            <h3 className="truncate font-display text-[24px] leading-tight text-ink">{entry.destination}</h3>
            <p className="mt-1 flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[13px] text-ink-muted">
              <MapPin className="h-3.5 w-3.5 shrink-0 text-accent" />
              {entry.country || 'Country not set'}
              <span aria-hidden="true">·</span>
              <CalendarDays className="h-3.5 w-3.5 shrink-0" />
              {formatJournalDateRange(entry.start_date, entry.end_date)}
            </p>
          </div>
          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              onClick={onEdit}
              aria-label={`Edit memory of ${entry.destination}`}
              className="rounded-lg border border-line p-2 text-ink-muted transition-colors hover:text-ink"
            >
              <Pencil className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onDelete}
              disabled={busy}
              aria-label={`Delete memory of ${entry.destination}`}
              className="rounded-lg border border-line p-2 text-ink-muted transition-colors hover:border-negative/30 hover:text-negative disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {typeof entry.rating === 'number' && entry.rating > 0 && (
          <div className="mt-2 flex items-center gap-0.5 text-accent" aria-label={`Rated ${entry.rating} out of 5`}>
            {[1, 2, 3, 4, 5].map((star) => (
              <Star key={star} className={`h-3.5 w-3.5 ${star <= (entry.rating ?? 0) ? 'fill-current' : 'opacity-25'}`} />
            ))}
          </div>
        )}

        {entry.story && (
          <p className="mt-3 whitespace-pre-line text-[13px] leading-relaxed text-ink-soft">{entry.story}</p>
        )}

        {highlights.length > 0 && (
          <ul className="mt-3 flex flex-wrap gap-1.5">
            {highlights.map((item, index) => (
              <li
                key={`${item}-${index}`}
                className="inline-flex items-center gap-1 rounded-md border border-line-soft bg-raised px-2 py-0.5 text-[12px] text-ink-soft"
              >
                <Check className="h-3 w-3 text-positive" />
                {item}
              </li>
            ))}
          </ul>
        )}
      </div>
    </article>
  );
}

export default function Journal() {
  const [entries, setEntries] = useState<JournalEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [draft, setDraft] = useState<JournalDraft>(EMPTY_JOURNAL_DRAFT);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [editingId, setEditingId] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [selectedPointId, setSelectedPointId] = useState<string | null>(null);
  const [formOpen, setFormOpen] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setEntries(sortJournalEntries(await fetchJournalEntries()));
    } catch (err) {
      setError(apiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const stats = useMemo(() => computeJournalStats(entries), [entries]);
  const globe = useMemo(() => buildJournalGlobe(entries), [entries]);
  const selectedPoint = useMemo(
    () => globe.points.find((point) => point.id === selectedPointId) ?? null,
    [globe, selectedPointId],
  );
  const selectedEntry = useMemo(
    () =>
      selectedPointId?.startsWith('memory-')
        ? entries.find((entry) => `memory-${entry.id}` === selectedPointId) ?? null
        : null,
    [entries, selectedPointId],
  );

  const resetForm = () => {
    setDraft(EMPTY_JOURNAL_DRAFT);
    setFieldErrors({});
    setEditingId(null);
  };

  const updateDraft = (patch: Partial<JournalDraft>) => {
    setDraft((prev) => ({ ...prev, ...patch }));
    setFieldErrors({});
  };

  const startEdit = (entry: JournalEntry) => {
    setDraft(entryToDraft(entry));
    setEditingId(entry.id);
    setFieldErrors({});
    setFormOpen(true);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    const errors = validateJournalDraft(draft);
    if (Object.keys(errors).length) {
      setFieldErrors(errors);
      return;
    }

    setSaving(true);
    setError(null);
    try {
      const destination = draft.destination.trim();
      let coords = lookupCoordinate(destination);
      if (!coords) {
        const geocoded = await geocodePlace(destination);
        if (geocoded) coords = { lat: geocoded.lat, lng: geocoded.lng, name: geocoded.name };
      }
      const payload = {
        destination,
        country: draft.country.trim() || null,
        start_date: draft.start_date || null,
        end_date: draft.end_date || null,
        story: draft.story.trim() || null,
        highlights: parseHighlights(draft.highlightsText),
        rating: draft.rating,
        photo_url: draft.photo_url.trim() || null,
        lat: coords?.lat ?? null,
        lng: coords?.lng ?? null,
      };

      if (editingId !== null) {
        const updated = await updateJournalEntry(editingId, payload);
        setEntries((prev) => sortJournalEntries(prev.map((e) => (e.id === updated.id ? updated : e))));
      } else {
        const created = await createJournalEntry(payload);
        setEntries((prev) => sortJournalEntries([created, ...prev]));
      }
      resetForm();
      setFormOpen(false);
    } catch (err) {
      setError(apiError(err));
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (entry: JournalEntry) => {
    if (!window.confirm(`Delete your memory of ${entry.destination}? This cannot be undone.`)) return;
    const previous = entries;
    setEntries(prev => prev.filter((e) => e.id !== entry.id));
    setBusyId(entry.id);
    try {
      await deleteJournalEntry(entry.id);
      if (editingId === entry.id) resetForm();
    } catch (err) {
      setEntries(previous);
      setError(apiError(err));
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="min-h-screen bg-paper text-ink">
      <SectionHeader current="journal" />

      <main id="main" className="mx-auto max-w-wide px-4 py-10 sm:px-6 sm:py-14">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="max-w-2xl">
            <p className="font-mono text-[12px] text-accent">Travel Journal &amp; Passport</p>
            <h1 className="mt-2 font-display text-[clamp(2.4rem,5vw,3.5rem)] leading-[1.05] text-ink">
              Keep every trip you have taken.
            </h1>
            <p className="mt-3 text-[15px] leading-relaxed text-ink-soft">
              Log past journeys with dates, a short story, highlights, a rating and a photo link.
              Your countries visited, total distance, passport stamps and a personal 3D memory globe
              build themselves from what you write.
            </p>
          </div>
          <button
            type="button"
            onClick={() => {
              if (formOpen && editingId === null) {
                setFormOpen(false);
              } else {
                resetForm();
                setFormOpen(true);
              }
            }}
            className="btn-accent inline-flex h-10 shrink-0 items-center gap-2 px-4 text-[13px] font-medium"
          >
            {formOpen && editingId === null ? <X className="h-4 w-4" /> : <Plus className="h-4 w-4" />}
            {formOpen && editingId === null ? 'Close form' : 'Add a memory'}
          </button>
        </div>

        {error && (
          <div
            role="alert"
            className="mt-5 flex items-center justify-between gap-3 rounded-xl border border-negative/25 bg-negative/[0.05] px-4 py-3 text-[13px] text-negative"
          >
            <span className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              {error}
            </span>
            <button
              type="button"
              onClick={load}
              className="shrink-0 rounded-lg border border-negative/30 px-3 py-1.5 text-[13px] font-medium transition-colors hover:bg-negative/10"
            >
              Retry
            </button>
          </div>
        )}

        {/* Stats */}
        {!loading && entries.length > 0 && (
          <div className="mt-8 grid grid-cols-2 gap-4 md:grid-cols-5">
            {[
              { label: 'Countries visited', value: stats.countries },
              { label: 'Trips logged', value: stats.trips },
              { label: 'Days travelled', value: stats.days },
              { label: 'Distance travelled', value: stats.distanceKm > 0 ? formatDistanceKm(stats.distanceKm) : '—' },
              { label: 'Average rating', value: stats.averageRating !== null ? `${stats.averageRating} / 5` : '—', small: true },
            ].map((item) => (
              <div key={item.label} className="rounded-xl border border-line bg-surface px-5 py-4">
                <p className="text-[13px] text-ink-soft">{item.label}</p>
                <p
                  className={`mt-1.5 font-medium tabular-nums text-ink ${
                    item.small ? 'text-[18px] leading-[28px]' : 'text-[26px] leading-[28px]'
                  }`}
                >
                  {item.value}
                </p>
              </div>
            ))}
          </div>
        )}

        {/* Entry form */}
        {(formOpen || editingId !== null) && (
          <section aria-label={editingId !== null ? 'Edit memory' : 'Add a memory'} className="flat-card mt-8 p-5 sm:p-7">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="font-mono text-[12px] text-accent">
                  {editingId !== null ? 'Edit memory' : 'New memory'}
                </p>
                <h2 className="mt-1.5 font-display text-[26px] leading-tight text-ink">
                  {editingId !== null ? 'Update this trip' : 'Where did you go?'}
                </h2>
              </div>
              <button
                type="button"
                onClick={() => { resetForm(); setFormOpen(false); }}
                className="btn-secondary inline-flex h-8 items-center gap-1.5 px-3 text-[12px] font-medium"
              >
                <X className="h-3.5 w-3.5" />
                Cancel
              </button>
            </div>

            <form onSubmit={handleSubmit} className="mt-5 grid gap-4 sm:grid-cols-2" noValidate>
              <div>
                <label htmlFor="journal-destination" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                  Destination
                </label>
                <input
                  id="journal-destination"
                  type="text"
                  list="journal-destinations"
                  value={draft.destination}
                  onChange={(e) => updateDraft({ destination: e.target.value })}
                  placeholder="e.g. Kyoto"
                  maxLength={120}
                  aria-invalid={!!fieldErrors.destination}
                  className={`field h-10 w-full px-3 text-[14px] outline-none ${
                    fieldErrors.destination ? 'border-negative' : ''
                  }`}
                />
                <datalist id="journal-destinations">
                  {FALLBACK_DESTINATION_NAMES.map((name) => (
                    <option key={name} value={name} />
                  ))}
                </datalist>
                {fieldErrors.destination && (
                  <p className="mt-1.5 text-[12px] text-negative">{fieldErrors.destination}</p>
                )}
              </div>

              <div>
                <label htmlFor="journal-country" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                  Country
                </label>
                <input
                  id="journal-country"
                  type="text"
                  value={draft.country}
                  onChange={(e) => updateDraft({ country: e.target.value })}
                  placeholder="e.g. Japan"
                  maxLength={80}
                  className={`field h-10 w-full px-3 text-[14px] outline-none ${
                    fieldErrors.country ? 'border-negative' : ''
                  }`}
                />
                {fieldErrors.country && (
                  <p className="mt-1.5 text-[12px] text-negative">{fieldErrors.country}</p>
                )}
              </div>

              <div>
                <label htmlFor="journal-start" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                  Start date
                </label>
                <input
                  id="journal-start"
                  type="date"
                  value={draft.start_date}
                  onChange={(e) => updateDraft({ start_date: e.target.value })}
                  aria-invalid={!!fieldErrors.start_date}
                  className={`field h-10 w-full px-3 text-[14px] outline-none ${
                    fieldErrors.start_date ? 'border-negative' : ''
                  }`}
                />
                {fieldErrors.start_date && (
                  <p className="mt-1.5 text-[12px] text-negative">{fieldErrors.start_date}</p>
                )}
              </div>

              <div>
                <label htmlFor="journal-end" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                  End date
                </label>
                <input
                  id="journal-end"
                  type="date"
                  value={draft.end_date}
                  onChange={(e) => updateDraft({ end_date: e.target.value })}
                  aria-invalid={!!fieldErrors.end_date}
                  className={`field h-10 w-full px-3 text-[14px] outline-none ${
                    fieldErrors.end_date ? 'border-negative' : ''
                  }`}
                />
                {fieldErrors.end_date && (
                  <p className="mt-1.5 text-[12px] text-negative">{fieldErrors.end_date}</p>
                )}
              </div>

              <div>
                <span className="mb-1.5 block text-[13px] font-medium text-ink-soft">Rating</span>
                <RatingPicker value={draft.rating} onChange={(rating) => updateDraft({ rating })} />
                {fieldErrors.rating && (
                  <p className="mt-1.5 text-[12px] text-negative">{fieldErrors.rating}</p>
                )}
              </div>

              <div>
                <label htmlFor="journal-photo" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                  Photo URL <span className="font-normal text-ink-muted">(https://…)</span>
                </label>
                <input
                  id="journal-photo"
                  type="url"
                  inputMode="url"
                  value={draft.photo_url}
                  onChange={(e) => updateDraft({ photo_url: e.target.value })}
                  placeholder="https://example.com/photo.jpg"
                  maxLength={1000}
                  aria-invalid={!!fieldErrors.photo_url}
                  className={`field h-10 w-full px-3 text-[14px] outline-none ${
                    fieldErrors.photo_url ? 'border-negative' : ''
                  }`}
                />
                {fieldErrors.photo_url && (
                  <p className="mt-1.5 text-[12px] text-negative">{fieldErrors.photo_url}</p>
                )}
              </div>

              <div className="sm:col-span-2">
                <label htmlFor="journal-story" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                  Short story
                </label>
                <textarea
                  id="journal-story"
                  value={draft.story}
                  onChange={(e) => updateDraft({ story: e.target.value })}
                  rows={4}
                  maxLength={4000}
                  placeholder="What made this trip memorable?"
                  className={`field w-full resize-y px-3 py-2.5 text-[14px] outline-none ${
                    fieldErrors.story ? 'border-negative' : ''
                  }`}
                />
                <div className="mt-1 flex items-center justify-between gap-3">
                  {fieldErrors.story ? (
                    <p className="text-[12px] text-negative">{fieldErrors.story}</p>
                  ) : (
                    <span />
                  )}
                  <span className="font-mono text-[11px] text-ink-muted">{draft.story.length} / 4000</span>
                </div>
              </div>

              <div className="sm:col-span-2">
                <label htmlFor="journal-highlights" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                  Highlights <span className="font-normal text-ink-muted">(one per line, up to 8)</span>
                </label>
                <textarea
                  id="journal-highlights"
                  value={draft.highlightsText}
                  onChange={(e) => updateDraft({ highlightsText: e.target.value })}
                  rows={3}
                  placeholder={'Fushimi Inari at dawn\nKaiseki dinner in Gion'}
                  className={`field w-full resize-y px-3 py-2.5 text-[14px] outline-none ${
                    fieldErrors.highlightsText ? 'border-negative' : ''
                  }`}
                />
                {fieldErrors.highlightsText && (
                  <p className="mt-1.5 text-[12px] text-negative">{fieldErrors.highlightsText}</p>
                )}
              </div>

              <div className="flex items-center gap-3 sm:col-span-2">
                <button
                  type="submit"
                  disabled={saving}
                  className="btn-accent inline-flex h-10 items-center gap-2 px-5 text-[13px] font-medium"
                >
                  {saving ? <Loader2 className="h-4 w-4 animate-spin" /> : <Check className="h-4 w-4" />}
                  {saving ? 'Saving' : editingId !== null ? 'Save changes' : 'Save memory'}
                </button>
                <p className="text-[12px] text-ink-muted">
                  Your journal is private to your account.
                </p>
              </div>
            </form>
          </section>
        )}

        {/* Loading */}
        {loading ? (
          <div className="flex items-center justify-center gap-2.5 py-24 text-ink-muted">
            <Loader2 className="h-4 w-4 animate-spin" />
            <span className="text-[13px]">Loading your journal</span>
          </div>
        ) : entries.length === 0 ? (
          <div className="relative mt-8 max-w-xl overflow-hidden rounded-2xl border border-line bg-surface p-8 sm:p-10">
            <ContourField className="text-ink" opacity={0.07} />
            <StampSeal className="pointer-events-none absolute -right-10 -top-10 h-40 w-40 text-accent/20" />
            <div className="relative">
              <p className="font-mono text-[12px] text-accent">Blank passport</p>
              <h2 className="mt-2 text-[22px] font-medium text-ink">No memories logged yet</h2>
              <p className="mt-2 max-w-md text-[14px] leading-relaxed text-ink-soft">
                Add a trip you have already taken. Countries visited, total distance, passport stamps
                and your personal 3D globe will fill in as you log more journeys.
              </p>
              <button
                type="button"
                onClick={() => { resetForm(); setFormOpen(true); }}
                className="btn-accent mt-6 inline-flex h-11 items-center gap-2 rounded-lg px-5 text-[14px] font-medium"
              >
                <Plus className="h-4 w-4" />
                Add your first memory
              </button>
            </div>
          </div>
        ) : (
          <>
            {/* Personal globe */}
            <section aria-label="Personal memory globe" className="flat-card mt-8 overflow-hidden">
              <div className="flex flex-wrap items-end justify-between gap-3 px-5 pb-4 pt-5 sm:px-6">
                <div>
                  <p className="text-[12px] text-ink-muted">Personal memory globe</p>
                  <h2 className="mt-1 font-display text-[26px] leading-tight text-ink">
                    Every trip, pinned in one place
                  </h2>
                </div>
                <span className="inline-flex items-center gap-2 text-[12px] text-ink-muted">
                  <span className="h-1.5 w-1.5 rounded-full bg-accent" />
                  {globe.points.length} {globe.points.length === 1 ? 'memory' : 'memories'} mapped
                </span>
              </div>
              <div className="atlas-stage relative h-[320px] border-y border-line sm:h-[380px]">
                <ContourField className="text-[#f2e4cd]" opacity={0.08} />
                <div className="absolute inset-0">
                  <AtlasGlobe
                    points={globe.points}
                    selectedPointId={selectedPointId}
                    onSelectPoint={setSelectedPointId}
                    focus={globe.focus}
                    autoRotate={globe.points.length === 0}
                    interactive
                    compact
                    ariaLabel={`Personal 3D globe with ${globe.points.length} memories pinned`}
                  />
                </div>
                <div className="pointer-events-none absolute left-4 top-4 inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-black/55 px-2.5 py-1.5 font-mono text-[10px] text-white/80 backdrop-blur-sm">
                  <Globe2 className="h-3 w-3" />
                  Your memories
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3 font-mono text-[11px] text-ink-muted sm:px-6">
                <span className="min-w-0 truncate">
                  {selectedPoint
                    ? `${selectedPoint.name}${selectedEntry ? ` · ${formatJournalDateRange(selectedEntry.start_date, selectedEntry.end_date)}` : ''}`
                    : globe.points.length > 0
                      ? 'Drag to turn · select a pin to read the memory'
                      : 'Add a destination we can locate to pin it'}
                </span>
                <span className="shrink-0">
                  {selectedPoint ? formatCoordinate(selectedPoint.lat, selectedPoint.lng) : `${globe.points.length} pinned`}
                </span>
              </div>
              {selectedEntry && (
                <div className="border-t border-line-soft px-5 py-4 sm:px-6">
                  <p className="font-display text-[20px] leading-tight text-ink">{selectedEntry.destination}</p>
                  {selectedEntry.story && (
                    <p className="mt-1 max-w-2xl text-[13px] leading-relaxed text-ink-soft">{selectedEntry.story}</p>
                  )}
                </div>
              )}
            </section>

            {/* Passport stamps */}
            {stats.stamps.length > 0 && (
              <section aria-label="Digital passport stamps" className="mt-8">
                <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
                  <div>
                    <p className="font-mono text-[12px] text-accent">Digital passport</p>
                    <h2 className="mt-1 font-display text-[26px] leading-tight text-ink">
                      {stats.countries} {stats.countries === 1 ? 'country' : 'countries'} stamped
                    </h2>
                  </div>
                  <p className="text-[12px] text-ink-muted">One stamp per country you have logged.</p>
                </div>
                <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                  {stats.stamps.map((stamp) => (
                    <div
                      key={stamp.country}
                      className="relative overflow-hidden rounded-2xl border border-line bg-surface p-5"
                    >
                      <StampSeal
                        className="pointer-events-none absolute -right-6 -top-6 h-28 w-28 text-accent/15"
                        label={`${stamp.country.toUpperCase()} · XPLORA · TRAVEL JOURNAL · `}
                      />
                      <div className="relative">
                        <p className="font-mono text-[10px] uppercase tracking-wider text-ink-muted">
                          Passport stamp
                        </p>
                        <h3 className="mt-1.5 font-display text-[24px] leading-tight text-ink">{stamp.country}</h3>
                        <p className="mt-1 text-[13px] text-ink-soft">
                          {stamp.visits} {stamp.visits === 1 ? 'trip' : 'trips'} logged
                        </p>
                        {stamp.destinations.length > 0 && (
                          <p className="mt-1 truncate text-[12px] text-ink-muted" title={stamp.destinations.join(', ')}>
                            {stamp.destinations.join(' · ')}
                          </p>
                        )}
                        {stamp.years.length > 0 && (
                          <p className="mt-2 font-mono text-[11px] text-accent">
                            {stamp.years.slice().sort().join(' · ')}
                          </p>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {/* Journal entries */}
            <section aria-label="Journal entries" className="mt-10">
              <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
                <div>
                  <p className="font-mono text-[12px] text-accent">Logbook</p>
                  <h2 className="mt-1 font-display text-[26px] leading-tight text-ink">
                    {entries.length} {entries.length === 1 ? 'memory' : 'memories'}
                  </h2>
                </div>
                <Link
                  to="/compare"
                  className="inline-flex items-center gap-1.5 text-[13px] font-medium text-accent transition-colors hover:text-accent-hover"
                >
                  <Compass className="h-3.5 w-3.5" />
                  Plan the next destination
                </Link>
              </div>
              <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
                {entries.map((entry) => (
                  <MemoryCard
                    key={entry.id}
                    entry={entry}
                    busy={busyId === entry.id}
                    onEdit={() => startEdit(entry)}
                    onDelete={() => handleDelete(entry)}
                  />
                ))}
              </div>
            </section>
          </>
        )}
      </main>
    </div>
  );
}
