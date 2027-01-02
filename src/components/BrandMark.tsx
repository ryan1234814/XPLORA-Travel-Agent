import type { SVGProps } from 'react';

/**
 * XPLORA brand mark — a folded paper airplane in one flat colour.
 * Sized via className and inherits currentColor.
 */
export default function BrandMark({ className, ...props }: SVGProps<SVGSVGElement>) {
  return (
    <svg
      viewBox="0 0 24 24"
      width="24"
      height="24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
      focusable="false"
      {...props}
    >
      <path d="M21 3 3 11l8 1.5L21 3Z" fill="currentColor" />
      <path d="M21 3l-10 9.5L13.5 21 21 3Z" fill="currentColor" />
    </svg>
  );
}
