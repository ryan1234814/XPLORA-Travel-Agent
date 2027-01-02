import { useId } from 'react';

interface StampSealProps {
  className?: string;
  label?: string;
}

/** Circular passage stamp — an atlas flourish used sparingly on dark panels. */
export default function StampSeal({ className = '', label = 'XPLORA · SLOW TRAVEL · DAY BY DAY ·' }: StampSealProps) {
  const pathId = useId().replace(/:/g, '');
  return (
    <svg viewBox="0 0 120 120" className={className} fill="none" aria-hidden="true">
      <circle cx="60" cy="60" r="57" stroke="currentColor" strokeWidth="1.2" />
      <circle cx="60" cy="60" r="49" stroke="currentColor" strokeWidth="0.9" strokeDasharray="2 4" />
      <circle cx="60" cy="60" r="34" stroke="currentColor" strokeWidth="1" />
      <defs>
        <path id={pathId} d="M60 60m-43 0a43 43 0 1 1 86 0a43 43 0 1 1-86 0" />
      </defs>
      <text fill="currentColor" fontSize="7.2" fontFamily="'IBM Plex Mono', monospace" letterSpacing="1.5">
        <textPath href={`#${pathId}`} startOffset="2%">
          {label}
        </textPath>
      </text>
      <g stroke="currentColor" strokeWidth="1.1" strokeLinecap="round">
        <path d="M60 43v34M43 60h34" />
        <path d="M48 48l24 24M72 48L48 72" opacity="0.55" />
      </g>
      <circle cx="60" cy="60" r="6.5" fill="currentColor" />
    </svg>
  );
}
