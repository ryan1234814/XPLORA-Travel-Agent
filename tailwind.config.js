/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    // ===== Design system =====
    // A deliberate blend of two references:
    //  • Apple  — near-black cinematic surfaces, hairline borders, tight display
    //             tracking, generous whitespace, a single translucent nav.
    //  • Google Developers — one confident blue accent, crisp rounded cards,
    //             numbered steps and compact utility labels.
    //
    // The class names stay `sky` / `slate` / `red` so every existing screen
    // inherits the new palette without touching logic. Values are what change.
    colors: {
      transparent: "transparent",
      current: "currentColor",
      white: "#f5f1e8",
      black: "#10211e",

      // Accent — Google blue family. 300 is the dark-surface text accent
      // (high contrast on black), 400/500 are solid fills for CTAs.
      sky: {
        50: "#e5f2ed", 100: "#cce4dc", 200: "#9ccfc0", 300: "#75b8a5",
        400: "#4d9c87", 500: "#247866", 600: "#1d6456", 700: "#185044",
        800: "#143f36", 900: "#102f29", 950: "#0b221e",
      },

      // Neutrals — Apple's neutral grey ramp (warm-neutral, not blue-grey).
      slate: {
        50: "#f5f1e8", 100: "#e8e2d6", 200: "#d9d0c2", 300: "#b8b0a5",
        400: "#969188", 500: "#77766f", 600: "#5a5c56", 700: "#414842",
        800: "#2a342f", 900: "#1c2824", 950: "#14211e",
      },

      // Semantic only — kept narrow on purpose.
      red: {
        300: "#f28b82",
        400: "#ea4335",
        500: "#d93025",
        600: "#b3261e",
      },
      green: {
        300: "#81c995",
        400: "#34a853",
        500: "#1e8e3e",
      },
      orange: {
        300: "#fdd663",
        400: "#f9ab00",
        500: "#e37400",
      },
      // A cool semantic tone for weather/thermometer glyphs.
      blue: {
        300: "#aecbfa",
        400: "#669df6",
        500: "#1a73e8",
      },
    },
    extend: {
      colors: {
        accent: {
        DEFAULT: "#247866",
        light: "#75b8a5",
        dark: "#185044",
        },
        surface: {
        deep: "#10211e",
        base: "#14211e",
        card: "#1c2b27",
        raised: "#263630",
        },
        hairline: "rgba(255,255,255,0.10)",
      },
      fontFamily: {
        sans: [
          "DM Sans", "Inter", "Segoe UI", "Helvetica Neue", "sans-serif",
        ],
        display: [
          "Instrument Serif", "Iowan Old Style", "Baskerville", "Georgia", "serif",
        ],
        mono: ["SF Mono", "ui-monospace", "Menlo", "Consolas", "monospace"],
      },
      fontSize: {
        // Apple-style display steps with matching tight leading.
        "display-xl": ["clamp(3rem, 8vw, 6.5rem)", { lineHeight: "1.02", letterSpacing: "-0.035em" }],
        "display-lg": ["clamp(2.5rem, 5.5vw, 4.25rem)", { lineHeight: "1.05", letterSpacing: "-0.03em" }],
        "display-md": ["clamp(2rem, 3.6vw, 2.75rem)", { lineHeight: "1.1", letterSpacing: "-0.025em" }],
      },
      borderRadius: {
        "4xl": "2rem",
      },
      maxWidth: {
        content: "1100px",
        wide: "1280px",
      },
      boxShadow: {
        // Apple product-card elevation: soft, low, never glowy.
        product: "0 2px 12px rgba(0,0,0,0.35), 0 18px 48px -12px rgba(0,0,0,0.55)",
        hairline: "inset 0 0 0 1px rgba(255,255,255,0.08)",
        cta: "0 1px 2px rgba(0,0,0,0.4), 0 8px 24px -8px rgba(26,115,232,0.55)",
      },
      transitionTimingFunction: {
        // Apple's restrained easing for large surface transitions.
        apple: "cubic-bezier(0.28, 0.11, 0.32, 1)",
      },
    },
  },
  plugins: [],
}
