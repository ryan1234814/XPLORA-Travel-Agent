/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    // ===== Design system =====
    // World: an atlas on a desk in window light — warm paper, ink, sienna.
    // Colours resolve through CSS variables so light/dark share one token set.
    colors: {
      transparent: "transparent",
      current: "currentColor",
      white: "#ffffff",
      black: "#000000",

      // Warm neutral ramp
      paper: "rgb(var(--paper-rgb) / <alpha-value>)",
      surface: {
        DEFAULT: "rgb(var(--surface-rgb) / <alpha-value>)",
        card: "rgb(var(--surface-rgb) / <alpha-value>)",
        raised: "rgb(var(--raised-rgb) / <alpha-value>)",
      },
      ink: {
        DEFAULT: "rgb(var(--ink-rgb) / <alpha-value>)",
        soft: "rgb(var(--ink-soft-rgb) / <alpha-value>)",
        muted: "rgb(var(--ink-muted-rgb) / <alpha-value>)",
      },
      line: {
        DEFAULT: "rgb(var(--line-rgb) / 0.10)",
        soft: "rgb(var(--line-rgb) / 0.06)",
        strong: "rgb(var(--line-rgb) / 0.18)",
      },

      // Accent — deep sienna, used for the primary action and key marks
      accent: {
        DEFAULT: "rgb(var(--accent-rgb) / <alpha-value>)",
        hover: "rgb(var(--accent-hover-rgb) / <alpha-value>)",
        soft: "rgb(var(--accent-soft-rgb) / <alpha-value>)",
        ink: "rgb(var(--accent-hover-rgb) / <alpha-value>)",
      },

      // Semantic only
      positive: "rgb(var(--positive-rgb) / <alpha-value>)",
      negative: "rgb(var(--negative-rgb) / <alpha-value>)",
      warning: "rgb(var(--warning-rgb) / <alpha-value>)",
    },
    extend: {
      fontFamily: {
        sans: [
          "Instrument Sans", "-apple-system", "BlinkMacSystemFont", "Segoe UI",
          "Helvetica Neue", "sans-serif",
        ],
        display: [
          "Instrument Serif", "Georgia", "Times New Roman", "serif",
        ],
        mono: ["IBM Plex Mono", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      fontSize: {
        "display-xl": ["clamp(2.75rem, 6vw, 4.5rem)", { lineHeight: "1.04", letterSpacing: "-0.01em" }],
        "display-lg": ["clamp(2.25rem, 4.4vw, 3.25rem)", { lineHeight: "1.08", letterSpacing: "-0.01em" }],
        "display-md": ["clamp(1.75rem, 3.2vw, 2.25rem)", { lineHeight: "1.15", letterSpacing: "-0.005em" }],
      },
      maxWidth: {
        content: "1100px",
        wide: "1280px",
      },
      boxShadow: {
        hairline: "inset 0 0 0 1px rgb(var(--line-rgb) / 0.08)",
        soft: "0 1px 2px rgb(0 0 0 / 0.05)",
        float: "0 8px 24px rgb(0 0 0 / 0.06)",
      },
      transitionTimingFunction: {
        nice: "cubic-bezier(0.22, 1, 0.36, 1)",
      },
    },
  },
  plugins: [],
};
