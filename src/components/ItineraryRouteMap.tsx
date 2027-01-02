import { useEffect, useMemo, useRef, useState } from 'react';
import type { ActivityData } from '../App';

type Stop = { name: string; lat: number; lng: number };

const pause = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

function getStopNames(activities: ActivityData[], destination: string) {
  return Array.from(new Set(activities
    .map((activity) => activity.place_name || activity.location || activity.map_query || activity.title)
    .filter(Boolean)
    .map((name) => (name.includes(',') ? name : `${name}, ${destination}`)),
  )).slice(0, 5);
}

/** An OpenStreetMap plot of the stops in the selected day, connected by road. */
export default function ItineraryRouteMap({ activities, destination, dayLabel }: { activities: ActivityData[]; destination: string; dayLabel: string }) {
  const node = useRef<HTMLDivElement>(null);
  const map = useRef<import('leaflet').Map | null>(null);
  const [status, setStatus] = useState<'loading' | 'ready' | 'fallback' | 'empty'>('loading');
  const names = useMemo(() => getStopNames(activities, destination), [activities, destination]);

  useEffect(() => {
    let cancelled = false;
    let instance: import('leaflet').Map | null = null;

    async function showRoute() {
      const L = await import('leaflet');
      if (cancelled || !node.current) return;

      instance = L.map(node.current, { zoomControl: false, attributionControl: true, scrollWheelZoom: false });
      map.current = instance;
      L.control.zoom({ position: 'bottomright' }).addTo(instance);
      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 18,
        attribution: '© OpenStreetMap contributors',
      }).addTo(instance);

      const stops: Stop[] = [];
      for (const name of names) {
        if (cancelled) return;
        try {
          const response = await fetch(`https://nominatim.openstreetmap.org/search?format=jsonv2&limit=1&q=${encodeURIComponent(name)}`);
          const result = await response.json() as Array<{ lat: string; lon: string; display_name: string }>;
          if (result[0]) stops.push({ name, lat: Number(result[0].lat), lng: Number(result[0].lon) });
        } catch { /* One missing place should never make a trip unreadable. */ }
        await pause(1050);
      }

      if (cancelled || !instance) return;
      if (stops.length === 0) {
        instance.setView([20, 0], 2);
        setStatus('empty');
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

    showRoute();
    return () => { cancelled = true; instance?.remove(); map.current = null; };
  }, [names]);

  const label = status === 'ready' ? 'Road route' : status === 'fallback' ? 'Stop sequence' : status === 'empty' ? 'Map unavailable' : 'Locating stops';

  return (
    <section className="flat-card overflow-hidden" aria-label={`${dayLabel} route map`}>
      <div className="flex flex-wrap items-end justify-between gap-3 px-5 pb-4 pt-5 sm:px-6">
        <div>
          <p className="text-[12px] text-ink-muted">Route view</p>
          <h3 className="mt-1 font-display text-[24px] leading-tight text-ink">{dayLabel}, mapped out</h3>
        </div>
        <span className="inline-flex items-center gap-2 text-[12px] text-ink-muted">
          <span className={`h-1.5 w-1.5 rounded-full ${status === 'empty' ? 'bg-ink-muted' : status === 'fallback' ? 'bg-warning' : 'bg-accent'}`} />
          {label}
        </span>
      </div>
      <div ref={node} className="itinerary-route-map h-[300px] border-y border-line bg-raised sm:h-[330px]" />
      <p className="px-5 py-3.5 text-[12px] leading-relaxed text-ink-muted sm:px-6">
        Drag to explore and zoom in on any stop. The line follows the driving route between your day&apos;s places.
      </p>
    </section>
  );
}
