import { useEffect, useState } from 'react';
import axios from 'axios';
import { Star, Send } from 'lucide-react';

import { API_BASE_URL } from '../utils/apiBase';

interface Props {
  destination: string;
  origin?: string;
  tripTitle?: string;
}

interface RecentRating {
  rating: number;
  feedback?: string;
  created_at: string;
}

export default function TripRating({ destination, origin, tripTitle }: Props) {
  const [rating, setRating] = useState(0);
  const [hover, setHover] = useState(0);
  const [feedback, setFeedback] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [stats, setStats] = useState<{ count: number; avg: number; distribution: Record<string, number> } | null>(null);
  const [recent, setRecent] = useState<RecentRating[]>([]);
  const [submitted, setSubmitted] = useState(false);

  const fetchStats = async () => {
    try {
      const res = await axios.get(`${API_BASE_URL}/api/trip-rating`, { params: { destination }, timeout: 60000, withCredentials: true });
      setStats(res.data.stats);
      setRecent(res.data.ratings || []);
    } catch { /* stats are best-effort; ignore fetch failures */ }
  };

  // fetchStats closes over `destination`; re-running on destination change is
  // the intended refetch, so we intentionally omit it from the deps array.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { if (destination) fetchStats(); }, [destination]);

  const submit = async () => {
    if (rating < 1) return;
    setSubmitting(true);
    try {
      await axios.post(`${API_BASE_URL}/api/trip-rating`, { destination, rating, feedback, origin, trip_title: tripTitle }, { timeout: 60000, withCredentials: true });
      setSubmitted(true);
      setFeedback('');
      await fetchStats();
      setTimeout(() => setSubmitted(false), 3000);
    } catch (e) { console.error(e); }
    finally { setSubmitting(false); }
  };

  return (
    <section className="flat-card space-y-5 p-6" aria-labelledby="rating-title">
      <div className="flex items-center gap-3">
        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line text-ink-muted">
          <Star className="h-4 w-4" />
        </span>
        <div>
          <h3 id="rating-title" className="text-[16px] font-medium text-ink">Rate this itinerary</h3>
          <p className="text-[13px] text-ink-soft">Your feedback shapes future trips.</p>
        </div>
      </div>

      {stats && stats.count > 0 && (
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3 rounded-xl border border-line bg-paper p-4">
          <div className="flex items-center gap-2">
            <span className="text-[24px] font-medium leading-none tabular-nums text-ink">{stats.avg.toFixed(1)}</span>
            <Star className="h-4 w-4 fill-accent text-accent" />
            <span className="text-[13px] text-ink-muted">
              {stats.count} {stats.count === 1 ? 'rating' : 'ratings'}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            {[5, 4, 3, 2, 1].map(s => (
              <span key={s} className="inline-flex items-center gap-1 text-[12px] tabular-nums text-ink-muted">
                <span>{s}</span>
                <Star className="h-3 w-3 text-ink-muted" />
                <span className="text-ink-soft">{stats.distribution[String(s)] || 0}</span>
              </span>
            ))}
          </div>
        </div>
      )}

      <div className="space-y-3">
        <div className="flex gap-1.5" role="group" aria-label="Choose a rating">
          {[1, 2, 3, 4, 5].map(n => (
            <button
              key={n}
              type="button"
              onClick={() => setRating(n)}
              onMouseEnter={() => setHover(n)}
              onMouseLeave={() => setHover(0)}
              aria-label={`Rate ${n} out of 5`}
              aria-pressed={rating === n}
              className="rounded-lg p-2 transition-colors duration-150 hover:bg-raised"
            >
              <Star className={`h-6 w-6 ${n <= (hover || rating) ? 'fill-accent text-accent' : 'text-ink-muted'}`} />
            </button>
          ))}
        </div>
        <textarea
          value={feedback}
          onChange={e => setFeedback(e.target.value)}
          placeholder="What worked well or what could improve? (optional)"
          className="field w-full p-3 text-[14px] leading-relaxed outline-none"
          rows={2}
        />
        <button
          type="button"
          onClick={submit}
          disabled={submitting || rating === 0}
          className="btn-accent inline-flex h-10 items-center gap-2 rounded-lg px-4 text-[14px] font-medium disabled:cursor-not-allowed"
        >
          <Send className="h-4 w-4" />
          {submitting ? 'Submitting' : submitted ? 'Submitted' : 'Submit rating'}
        </button>
        {submitted && <p className="text-[13px] text-ink-soft">Thanks — your rating is saved.</p>}
      </div>

      {recent.length > 0 && (
        <div className="space-y-3 border-t border-line pt-4">
          <p className="text-[13px] font-medium text-ink-soft">Recent ratings</p>
          {recent.slice(0, 3).map((r: RecentRating, i: number) => (
            <div key={i} className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-xl border border-line bg-paper p-3.5">
              <span className="flex shrink-0">
                {Array.from({ length: 5 }).map((_, k) => (
                  <Star key={k} className={`h-3.5 w-3.5 ${k < r.rating ? 'fill-accent text-accent' : 'text-ink-muted/40'}`} />
                ))}
              </span>
              <span className="min-w-0 flex-1 text-[13px] text-ink-soft">{r.feedback || '—'}</span>
              <span className="shrink-0 text-[12px] tabular-nums text-ink-muted">
                {new Date(r.created_at).toLocaleDateString()}
              </span>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
