interface ContourFieldProps {
  className?: string;
  opacity?: number;
}

/**
 * A quiet topographic contour drawing used behind dark panels and empty
 * states. Hand-drawn paths in one currentColor stroke — no generated noise.
 */
export default function ContourField({ className = '', opacity = 0.14 }: ContourFieldProps) {
  return (
    <svg
      className={`pointer-events-none absolute inset-0 h-full w-full ${className}`}
      viewBox="0 0 1200 620"
      preserveAspectRatio="xMidYMid slice"
      fill="none"
      aria-hidden="true"
      style={{ opacity }}
    >
      <g stroke="currentColor" strokeWidth="1.1" strokeLinecap="round">
        <path d="M-40 520C80 455 118 338 238 306c102-27 175 44 272 18 93-25 140-124 250-145 134-26 218 54 334 22 84-23 128-93 176-133" />
        <path d="M-30 560C104 486 145 370 262 341c104-26 172 46 264 23 99-25 148-118 254-138 128-25 211 52 322 24 88-22 139-92 192-133" />
        <path d="M-20 604C122 520 174 404 288 378c100-24 163 48 251 28 106-23 158-110 260-128 122-22 201 48 308 25 92-19 148-86 205-131" />
        <path d="M-30 655C134 560 208 446 320 422c96-21 153 52 238 35 110-21 168-101 265-118 117-20 190 44 293 25 97-18 157-80 218-126" />
        <path d="M14 706c166-90 244-202 355-227 94-21 150 52 232 39 110-17 170-90 267-104 110-16 183 38 280 25 99-13 161-72 221-116" />
        <path d="M335 160c42-56 96-86 164-88 78-2 150 34 224 22 72-12 130-62 205-65 68-3 114 34 168 41 48 6 78-16 112-38" />
        <path d="M302 112c48-60 108-94 184-96 84-2 158 34 232 21 72-13 128-62 200-65 66-3 113 33 165 40 46 6 78-16 112-38" />
        <path d="M270 68C326 12 390-20 468-22c90-2 168 36 242 22 68-13 122-62 194-65 63-3 108 31 160 38 44 6 76-14 110-36" />
      </g>
    </svg>
  );
}
