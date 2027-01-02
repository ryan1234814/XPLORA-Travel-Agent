import { Component, Suspense, lazy, type ReactNode } from 'react';
import { useInView } from '../utils/useInView';
import { usePrefersReducedMotion } from '../utils/usePrefersReducedMotion';
import type { JourneyMapCanvasProps } from './JourneyMapCanvas';

const JourneyMapCanvas = lazy(() => import('./JourneyMapCanvas'));

function supportsWebGL(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'));
  } catch {
    return false;
  }
}

class MapErrorBoundary extends Component<{ children: ReactNode; fallback: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

function MapFallback({ label }: { label: string }) {
  return (
    <div className="flex h-full w-full items-center justify-center bg-[#10201d]" role="img" aria-label={label}>
      <svg viewBox="0 0 460 250" className="h-full w-full" aria-hidden="true">
        <defs>
          <radialGradient id="map-fallback-glow" cx="50%" cy="45%" r="65%">
            <stop offset="0%" stopColor="#31584e" />
            <stop offset="100%" stopColor="#10201d" />
          </radialGradient>
        </defs>
        <rect width="460" height="250" fill="url(#map-fallback-glow)" />
        <g fill="none" stroke="#e8d9bf" strokeOpacity="0.2">
          <path d="M34 182c48-58 93-36 125-70 36-38 82-65 132-42 42 19 58 7 91-9 23-11 37-9 58 6" />
          <path d="M26 213c56-58 105-42 140-78 33-33 74-56 119-35 45 21 69 10 98-7 28-16 39-8 61 15" />
          <path d="M55 232c44-39 87-38 122-63 33-24 67-40 101-29 41 14 64 6 96-15 22-14 40-7 58 12" />
        </g>
        <path d="M104 178C174 78 263 73 354 126" fill="none" stroke="#e58a55" strokeWidth="3" strokeLinecap="round" />
        <circle cx="104" cy="178" r="6" fill="#f4ebdc" />
        <circle cx="230" cy="91" r="6" fill="#f4ebdc" />
        <circle cx="354" cy="126" r="6" fill="#f4d1ab" />
        <text x="20" y="28" fill="#f1e4cf" fillOpacity="0.62" fontFamily="IBM Plex Mono, monospace" fontSize="10">
          Static relief view
        </text>
      </svg>
    </div>
  );
}

/**
 * Lazily mounts the rendered 3D map only when it approaches the viewport. The
 * fallback remains useful without WebGL and the SVG keeps the scene legible.
 */
export default function JourneyMap3D(props: JourneyMapCanvasProps & { className?: string }) {
  const { className = '', ariaLabel, reduceMotion: reduceMotionProp, ...canvasProps } = props;
  const prefersReduced = usePrefersReducedMotion();
  const reduceMotion = reduceMotionProp ?? prefersReduced;
  const [ref, inView] = useInView<HTMLDivElement>('280px');
  const webgl = supportsWebGL();
  const label = ariaLabel || 'Interactive 3D route map';

  return (
    <div ref={ref} className={`relative h-full w-full overflow-hidden ${className}`}>
      {!webgl ? (
        <MapFallback label={label} />
      ) : inView ? (
        <MapErrorBoundary fallback={<MapFallback label={label} />}>
          <Suspense
            fallback={(
              <div className="flex h-full w-full items-center justify-center bg-[#10201d] text-[12px] text-white/55">
                Shaping the 3D relief
              </div>
            )}
          >
            <JourneyMapCanvas {...canvasProps} reduceMotion={reduceMotion} ariaLabel={label} />
          </Suspense>
        </MapErrorBoundary>
      ) : (
        <div className="h-full w-full bg-[#10201d]" aria-hidden="true" />
      )}
    </div>
  );
}