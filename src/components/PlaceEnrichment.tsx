import { useEffect, useState } from 'react';
import axios from 'axios';
import { Star, MapPin, Camera, ExternalLink } from 'lucide-react';

import { API_BASE_URL, apiAssetUrl } from '../utils/apiBase';

interface PlaceData {
  query: string;
  place_name: string;
  rating: number | null;
  user_ratings_total: number;
  photos: string[];
  reviews: { author_name: string; rating: number; text: string; time: string; profile_photo?: string }[];
  google_maps_url: string;
  source: string;
}

const ATTRIBUTION: Record<string, string> = {
  google_places: 'Google Places',
  wikimedia: 'Wikimedia Commons',
};

export function PlaceEnrichment({ query, offset = 0 }: { query: string; offset?: number }) {
  const [data, setData] = useState<PlaceData | null>(null);
  // The place+offset the loaded data belongs to. Loading is derived from it, so a new
  // activity never needs a synchronous setState inside the effect.
  const [loadedKey, setLoadedKey] = useState<string | null>(null);
  const requestKey = `${offset}::${query}`;

  useEffect(() => {
    if (!query) return;
    let cancelled = false;
    axios.get(`${API_BASE_URL}/api/place-enrichment`, { params: { q: query, offset }, timeout: 60000, withCredentials: true })
      .then(res => { if (!cancelled) { setData(res.data); setLoadedKey(requestKey); } })
      // Unresolvable place: fall through to the guard below, which renders nothing
      // rather than invented imagery.
      .catch(() => { if (!cancelled) { setData(null); setLoadedKey(requestKey); } });
    return () => { cancelled = true; };
  }, [query, offset, requestKey]);

  if (!query) return null;

  if (loadedKey !== requestKey) {
    return (
      <div className="rounded-xl border border-line bg-surface p-4">
        <div className="mb-3 h-32 rounded-lg bg-raised" />
        <div className="h-3 w-1/2 rounded bg-raised" />
      </div>
    );
  }

  const photos = data?.photos ?? [];
  const reviews = data?.reviews ?? [];
  const hasRating = data != null && data.rating != null;
  // Nothing real to show — better an empty gap than invented imagery.
  if (!data || (photos.length === 0 && !hasRating && reviews.length === 0)) return null;

  const placeName = data.place_name || query;
  const reviewCount = data.user_ratings_total?.toLocaleString();

  return (
    <div className="overflow-hidden rounded-xl border border-line bg-surface">
      {photos.length > 0 && (
        <div className={`grid gap-px bg-line ${photos.length > 1 ? 'grid-cols-2' : 'grid-cols-1'}`}>
          {photos.slice(0, 2).map((src, i) => (
            <img
              key={`${src}-${i}`}
              src={apiAssetUrl(src)}
              alt={placeName}
              className="h-32 w-full object-cover"
              loading="lazy"
              onError={(e) => (e.currentTarget.style.display = 'none')}
            />
          ))}
        </div>
      )}
      <div className="space-y-3 p-4">
        {/* The actual place being visited */}
        <div className="flex items-start gap-2 text-[15px] font-medium text-ink">
          <MapPin className="mt-0.5 h-4 w-4 shrink-0 text-ink-muted" />
          <span className="line-clamp-2">{placeName}</span>
        </div>
        <div className="flex items-center justify-between gap-3">
          {hasRating ? (
            <div className="flex items-center gap-1.5">
              <Star className="h-4 w-4 fill-accent text-accent" />
              <span className="text-[14px] font-medium tabular-nums text-ink">{data.rating?.toFixed(1)}</span>
              {reviewCount && <span className="text-[12px] text-ink-muted">({reviewCount} reviews)</span>}
            </div>
          ) : (
            <span className="text-[12px] text-ink-muted">Rating not verified</span>
          )}
          <a
            href={data.google_maps_url}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex shrink-0 items-center gap-1 text-[12px] text-accent transition-colors hover:text-accent-hover"
          >
            Maps <ExternalLink className="h-3 w-3" />
          </a>
        </div>
        {reviews.length > 0 && (
          <div className="space-y-2">
            {reviews.slice(0, 2).map((r, i) => (
              <div key={i} className="rounded-lg border border-line-soft bg-paper p-3">
                <div className="mb-1.5 flex items-center gap-2">
                  <span className="truncate text-[13px] font-medium text-ink">{r.author_name}</span>
                  <span className="flex shrink-0">
                    {Array.from({ length: 5 }).map((_, k) => (
                      <Star
                        key={k}
                        className={`h-3 w-3 ${k < (r.rating || 0) ? 'fill-accent text-accent' : 'text-ink-muted/40'}`}
                      />
                    ))}
                  </span>
                  <span className="ml-auto shrink-0 text-[12px] text-ink-muted">{r.time}</span>
                </div>
                <p className="line-clamp-3 text-[13px] leading-relaxed text-ink-soft">{r.text}</p>
              </div>
            ))}
          </div>
        )}
        <div className="flex items-center gap-1.5 text-[12px] text-ink-muted">
          <Camera className="h-3.5 w-3.5" />
          {ATTRIBUTION[data.source] || 'Community'}
        </div>
      </div>
    </div>
  );
}
