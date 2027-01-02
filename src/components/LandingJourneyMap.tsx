import { useEffect, useRef } from 'react';

type Point = [number, number];

const STOPS = [
  { name: 'London', point: [51.5072, -0.1276] as Point, side: 'top' },
  { name: 'Paris', point: [48.8566, 2.3522] as Point, side: 'right' },
  { name: 'Barcelona', point: [41.3874, 2.1686] as Point, side: 'bottom' },
];

function pointOnRoute(points: Point[], progress: number): Point {
  const segment = progress * (points.length - 1);
  const index = Math.min(Math.floor(segment), points.length - 2);
  const local = segment - index;
  const [latA, lngA] = points[index];
  const [latB, lngB] = points[index + 1];
  return [latA + (latB - latA) * local, lngA + (lngB - lngA) * local];
}

/** A zoomable example route from London to Barcelona, drawn from OSM + OSRM. */
export default function LandingJourneyMap() {
  const node = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    let frame = 0;
    let map: import('leaflet').Map | undefined;
    const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    async function draw() {
      const L = await import('leaflet');
      if (!node.current || cancelled) return;

      map = L.map(node.current, { zoomControl: false, scrollWheelZoom: false, attributionControl: true });
      L.control.zoom({ position: 'bottomright' }).addTo(map);
      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        maxZoom: 18,
        attribution: '© OpenStreetMap contributors',
      }).addTo(map);

      const basePoints = STOPS.map((stop) => stop.point);
      map.fitBounds(L.latLngBounds(basePoints), { padding: [42, 42], maxZoom: 6 });
      STOPS.forEach((stop, index) => {
        const icon = L.divIcon({
          className: 'landing-route-stop-wrap',
          html: `<span class="landing-route-stop landing-route-stop-${stop.side}"><b>${String(index + 1).padStart(2, '0')}</b>${stop.name}</span>`,
          iconSize: [0, 0],
          iconAnchor: [0, 0],
        });
        L.marker(stop.point, { icon, interactive: false }).addTo(map!);
      });

      let routePoints = basePoints;
      const route = L.polyline(routePoints, { color: '#a8461f', weight: 3, opacity: 0.9, lineCap: 'round', lineJoin: 'round' }).addTo(map);
      const traveller = L.marker(routePoints[0], {
        icon: L.divIcon({
          className: 'landing-route-traveller-wrap',
          html: '<span class="landing-route-traveller"><i></i></span>',
          iconSize: [24, 24],
          iconAnchor: [12, 12],
        }),
        interactive: false,
      }).addTo(map);
      L.marker([50.05, 0.95], {
        icon: L.divIcon({
          className: 'landing-route-mode-wrap',
          html: '<span class="landing-route-mode">Rail + ferry</span>',
          iconSize: [0, 0],
          iconAnchor: [0, 0],
        }),
        interactive: false,
      }).addTo(map);

      try {
        const coordinates = basePoints.map(([lat, lng]) => `${lng},${lat}`).join(';');
        const response = await fetch(`https://router.project-osrm.org/route/v1/driving/${coordinates}?overview=full&geometries=geojson`);
        const result = await response.json() as { routes?: Array<{ geometry?: { coordinates?: number[][] } }> };
        const coordinatesFromRoute = result.routes?.[0]?.geometry?.coordinates;
        if (coordinatesFromRoute?.length && !cancelled) {
          routePoints = coordinatesFromRoute.map(([lng, lat]) => [lat, lng] as Point);
          route.setLatLngs(routePoints);
        }
      } catch { /* The clean direct route remains useful if public routing is unavailable. */ }

      if (!reduced) {
        const started = performance.now();
        const animate = (now: number) => {
          const progress = ((now - started) % 13000) / 13000;
          traveller.setLatLng(pointOnRoute(routePoints, progress));
          frame = requestAnimationFrame(animate);
        };
        frame = requestAnimationFrame(animate);
      }
    }

    void draw();
    return () => {
      cancelled = true;
      cancelAnimationFrame(frame);
      map?.remove();
    };
  }, []);

  return <div ref={node} className="landing-journey-map h-[320px] bg-raised sm:h-[360px]" aria-label="Example rail journey from London to Barcelona" />;
}
