import { useSyncExternalStore } from 'react';

export type Theme = 'light' | 'dark' | 'ocean' | 'forest';

export interface ThemeMeta {
  id: Theme;
  label: string;
  description: string;
  isDark: boolean;
  metaColor: string;
  swatchBg: string;
  swatchAccent: string;
  swatchInk: string;
}

export interface Scene3DPalette {
  stageBg: string;
  fog: string;
  water: string;
  waterOpacity: number;
  base: string;
  trim: string;
  wire: string;
  sand: string;
  meadow: string;
  forest: string;
  peak: string;
  snow: string;
  pine: string;
  mountain: string;
  route: string;
  routeGlow: string;
  pinActive: string;
  pinIdle: string;
  pinEmissive: string;
  keyLight: string;
  rimLight: string;
  atmosphere: string;
  orbitRing: string;
  starDust: string;
  cloud: string;
  compassBezel: string;
  compassBase: string;
  compassDial: string;
  compassNeedle: string;
  compassTail: string;
}

export const THEMES: ThemeMeta[] = [
  {
    id: 'light',
    label: 'Atlas Paper',
    description: 'Warm parchment & sienna',
    isDark: false,
    metaColor: '#f7f4ee',
    swatchBg: '#f7f4ee',
    swatchAccent: '#a8461f',
    swatchInk: '#1f1b16',
  },
  {
    id: 'dark',
    label: 'Dusk Ink',
    description: 'Warm ink & lamplight',
    isDark: true,
    metaColor: '#15120e',
    swatchBg: '#15120e',
    swatchAccent: '#d9774a',
    swatchInk: '#f4eee4',
  },
  {
    id: 'ocean',
    label: 'Deep Fjord',
    description: 'Midnight sea & seafoam',
    isDark: true,
    metaColor: '#0d1820',
    swatchBg: '#0d1820',
    swatchAccent: '#3dbdb6',
    swatchInk: '#ebf3f7',
  },
  {
    id: 'forest',
    label: 'Sage Atlas',
    description: 'Botanical linen & pine',
    isDark: false,
    metaColor: '#f1f4ef',
    swatchBg: '#f1f4ef',
    swatchAccent: '#1e6b52',
    swatchInk: '#17221d',
  },
];

const THEME_SET = new Set<string>(THEMES.map((t) => t.id));
const DARK_THEMES = new Set<Theme>(THEMES.filter((t) => t.isDark).map((t) => t.id));

const STORAGE_KEY = 'xplora-theme';
const listeners = new Set<() => void>();

export function isTheme(value: string | null | undefined): value is Theme {
  return Boolean(value && THEME_SET.has(value));
}

export function isDarkTheme(theme: Theme): boolean {
  return DARK_THEMES.has(theme);
}

export function getThemeMeta(theme: Theme): ThemeMeta {
  return THEMES.find((t) => t.id === theme) ?? THEMES[0];
}

export function get3DPalette(theme: Theme): Scene3DPalette {
  switch (theme) {
    case 'ocean':
      return {
        stageBg: '#08131a',
        fog: '#08131a',
        water: '#227c8f',
        waterOpacity: 0.68,
        base: '#10242e',
        trim: '#4fa9b5',
        wire: '#d4f1f4',
        sand: '#99b0b5',
        meadow: '#42707a',
        forest: '#2b5561',
        peak: '#7896a0',
        snow: '#d7ecf0',
        pine: '#23595e',
        mountain: '#5e7a84',
        route: '#5eead4',
        routeGlow: '#2dd4bf',
        pinActive: '#99f6e4',
        pinIdle: '#e6f6f7',
        pinEmissive: '#0d9488',
        keyLight: '#e6f7ff',
        rimLight: '#3dbdb6',
        atmosphere: '#3dbdb6',
        orbitRing: '#b8e8ec',
        starDust: '#d8f3f7',
        cloud: '#d5eef2',
        compassBezel: '#78aeb5',
        compassBase: '#12222c',
        compassDial: '#e4f0f2',
        compassNeedle: '#2aa8a1',
        compassTail: '#142b36',
      };
    case 'forest':
      return {
        stageBg: '#0e1d17',
        fog: '#0e1d17',
        water: '#3d827c',
        waterOpacity: 0.6,
        base: '#152b22',
        trim: '#87b59a',
        wire: '#e4f2e7',
        sand: '#b2ad86',
        meadow: '#5f8564',
        forest: '#3d634a',
        peak: '#7e8f7f',
        snow: '#e7efe6',
        pine: '#254a36',
        mountain: '#6a7a6c',
        route: '#6ee7b7',
        routeGlow: '#10b981',
        pinActive: '#a7f3d0',
        pinIdle: '#edf7f1',
        pinEmissive: '#1e6b52',
        keyLight: '#f2fced',
        rimLight: '#6ee7b7',
        atmosphere: '#4ca17b',
        orbitRing: '#cfe6d6',
        starDust: '#e2f2e7',
        cloud: '#e3eee5',
        compassBezel: '#8fb398',
        compassBase: '#162920',
        compassDial: '#eaf2ec',
        compassNeedle: '#1e6b52',
        compassTail: '#1b2b22',
      };
    case 'dark':
      return {
        stageBg: '#0f1815',
        fog: '#0f1815',
        water: '#3f7679',
        waterOpacity: 0.62,
        base: '#1a2521',
        trim: '#c28b59',
        wire: '#f3e5cf',
        sand: '#b39a6f',
        meadow: '#627358',
        forest: '#455947',
        peak: '#8b8170',
        snow: '#efe6d8',
        pine: '#2c473b',
        mountain: '#747061',
        route: '#f4a261',
        routeGlow: '#e76f51',
        pinActive: '#ffd1a9',
        pinIdle: '#f4ebdc',
        pinEmissive: '#c85b2c',
        keyLight: '#ffe9c9',
        rimLight: '#e08a58',
        atmosphere: '#e08a58',
        orbitRing: '#e8dac4',
        starDust: '#efe3cf',
        cloud: '#e9dfd1',
        compassBezel: '#c99357',
        compassBase: '#241c15',
        compassDial: '#eadbc4',
        compassNeedle: '#d9774a',
        compassTail: '#211b15',
      };
    case 'light':
    default:
      return {
        stageBg: '#0f1b17',
        fog: '#10201d',
        water: '#4f8f91',
        waterOpacity: 0.58,
        base: '#182b28',
        trim: '#b58b5c',
        wire: '#f3e8d2',
        sand: '#b8a77d',
        meadow: '#71846a',
        forest: '#586c59',
        peak: '#8d8877',
        snow: '#f2ece1',
        pine: '#355548',
        mountain: '#777b6c',
        route: '#f2b28a',
        routeGlow: '#e58a55',
        pinActive: '#f4b184',
        pinIdle: '#f4ebdc',
        pinEmissive: '#a8461f',
        keyLight: '#fff1d9',
        rimLight: '#d79572',
        atmosphere: '#d98a5a',
        orbitRing: '#e8dac4',
        starDust: '#efe3cf',
        cloud: '#efe8db',
        compassBezel: '#bd8a54',
        compassBase: '#2a2119',
        compassDial: '#f1e5d1',
        compassNeedle: '#b54c26',
        compassTail: '#241e18',
      };
  }
}

function currentTheme(): Theme {
  if (typeof document === 'undefined') return 'light';
  const attr = document.documentElement.dataset.theme;
  if (isTheme(attr)) return attr;
  return document.documentElement.classList.contains('dark') ? 'dark' : 'light';
}

export function applyTheme(theme: Theme): void {
  const meta = getThemeMeta(theme);
  const root = document.documentElement;
  root.dataset.theme = theme;
  root.classList.toggle('dark', meta.isDark);
  root.style.colorScheme = meta.isDark ? 'dark' : 'light';
  const metaTag = document.querySelector('meta[name="theme-color"]');
  if (metaTag) metaTag.setAttribute('content', meta.metaColor);
  listeners.forEach((listener) => listener());
}

export function setTheme(theme: Theme): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, theme);
  } catch {
    /* storage unavailable — theme still applies for this visit */
  }
  applyTheme(theme);
}

export function toggleTheme(): void {
  const current = currentTheme();
  const idx = THEMES.findIndex((t) => t.id === current);
  setTheme(THEMES[(idx + 1) % THEMES.length].id);
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, currentTheme, () => 'light');
}
