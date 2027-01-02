import { Component, Suspense, lazy, useMemo, type ReactNode } from 'react';
import { useInView } from '../utils/useInView';
import { usePrefersReducedMotion } from '../utils/usePrefersReducedMotion';
import type { GlobeCanvasProps } from './globeTypes';

const GlobeCanvas = lazy(() => import('./GlobeCanvas'));

function supportsWebGL(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'));
  } catch {
    return false;
  }
}

class GlobeErrorBoundary extends Component<{ children: ReactNode; fallback: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

function GlobeFallback({ label }: { label: string }) {
  return (
    <div className="globe-fallback" role="img" aria-label={label}>
      <svg viewBox="0 0 220 220" className="h-[74%] w-auto" aria-hidden="true">
        <circle cx="110" cy="110" r="78" fill="#162721" stroke="#e8dac4" strokeOpacity="0.55" strokeWidth="1" />
        <ellipse cx="110" cy="110" rx="78" ry="28" fill="none" stroke="#e8dac4" strokeOpacity="0.26" />
        <ellipse cx="110" cy="110" rx="32" ry="78" fill="none" stroke="#e8dac4" strokeOpacity="0.26" />
        <path d="M32 110h156M110 32v156" stroke="#e8dac4" strokeOpacity="0.2" />
        <path d="M52 151c28-38 76-47 116-26" fill="none" stroke="#e58a55" strokeWidth="2.5" strokeLinecap="round" />
        <circle cx="52" cy="151" r="4.5" fill="#f4ebdc" />
        <circle cx="168" cy="125" r="4.5" fill="#ffd0a4" />
      </svg>
      <span className="globe-fallback-note">Static atlas view</span>
    </div>
  );
}

/**
 * Lazily loads the WebGL globe only when it scrolls near the viewport, so the
 * Three.js bundle never blocks the first paint of a page.
 */
export default function AtlasGlobe(props: GlobeCanvasProps) {
  const { className = '', ariaLabel = 'Interactive 3D globe', reduceMotion: reduceMotionProp, ...canvasProps } = props;
  const prefersReduced = usePrefersReducedMotion();
  const reduceMotion = reduceMotionProp ?? prefersReduced;
  const [ref, inView] = useInView<HTMLDivElement>('260px');
  const webgl = useMemo(() => supportsWebGL(), []);

  const label = ariaLabel;

  return (
    <div ref={ref} className={`atlas-globe relative h-full w-full ${className}`}>
      {!webgl ? (
        <GlobeFallback label={label} />
      ) : inView ? (
        <GlobeErrorBoundary fallback={<GlobeFallback label={label} />}>
          <Suspense fallback={<div className="globe-skeleton" aria-hidden="true" />}>
            <GlobeCanvas {...canvasProps} reduceMotion={reduceMotion} ariaLabel={label} />
          </Suspense>
        </GlobeErrorBoundary>
      ) : (
        <div className="globe-skeleton" aria-hidden="true" />
      )}
    </div>
  );
}
