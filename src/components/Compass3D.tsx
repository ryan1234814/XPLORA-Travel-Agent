import { Component, Suspense, lazy, type ReactNode } from 'react';
import { useInView } from '../utils/useInView';
import { usePrefersReducedMotion } from '../utils/usePrefersReducedMotion';

const CompassCanvas = lazy(() => import('./CompassCanvas'));

function supportsWebGL(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'));
  } catch {
    return false;
  }
}

class CompassBoundary extends Component<{ children: ReactNode; fallback: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

function CompassFallback() {
  return (
    <div className="compass-fallback" aria-hidden="true">
      <span className="compass-fallback-ring" />
      <span className="compass-fallback-needle" />
    </div>
  );
}

/**
 * A small rendered brass-and-paper compass. Loads the Three.js chunk only when
 * it approaches the viewport and degrades to a flat dial without WebGL.
 */
export default function Compass3D({
  heading,
  className = '',
}: {
  heading: number;
  className?: string;
}) {
  const reduced = usePrefersReducedMotion();
  const [ref, inView] = useInView<HTMLDivElement>('120px');
  const webgl = supportsWebGL();

  let content: ReactNode = <CompassFallback />;
  if (webgl && inView) {
    content = (
      <CompassBoundary fallback={<CompassFallback />}>
        <Suspense fallback={<CompassFallback />}>
          <CompassCanvas heading={heading} reduceMotion={reduced} />
        </Suspense>
      </CompassBoundary>
    );
  }

  return (
    <div ref={ref} className={`compass-3d relative h-full w-full ${className}`} aria-hidden="true">
      {content}
    </div>
  );
}
