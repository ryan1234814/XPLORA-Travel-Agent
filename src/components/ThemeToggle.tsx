import { useEffect, useRef, useState } from 'react';
import { Check, Palette } from 'lucide-react';
import { THEMES, setTheme, useTheme, getThemeMeta } from '../utils/theme';

interface Props {
  className?: string;
}

/** Accessible 4-theme palette picker (Atlas Paper, Dusk Ink, Deep Fjord, Sage Atlas). */
export default function ThemeToggle({ className = '' }: Props) {
  const theme = useTheme();
  const active = getThemeMeta(theme);
  const [open, setOpen] = useState(false);
  const wrapperRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (event: MouseEvent) => {
      if (wrapperRef.current && !wrapperRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('mousedown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [open]);

  return (
    <div ref={wrapperRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-label={`Change design theme (current: ${active.label})`}
        aria-expanded={open}
        aria-haspopup="menu"
        title={`Theme: ${active.label}`}
        className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-line bg-surface text-ink-soft transition-all duration-150 hover:border-line-strong hover:bg-raised hover:text-ink ${className}`}
      >
        <span className="relative flex items-center justify-center">
          <Palette className="h-4 w-4" />
          <span
            className="absolute -bottom-0.5 -right-0.5 h-2 w-2 rounded-full border border-surface"
            style={{ backgroundColor: active.swatchAccent }}
            aria-hidden="true"
          />
        </span>
      </button>

      {open && (
        <div
          role="menu"
          aria-label="Design themes"
          className="theme-menu-pop absolute right-0 top-[calc(100%+8px)] z-50 w-56 origin-top-right overflow-hidden rounded-xl border border-line bg-surface p-1.5 shadow-float"
        >
          <p className="px-2.5 pb-1.5 pt-1 font-mono text-[10px] uppercase tracking-[0.06em] text-ink-muted">
            Design theme
          </p>
          {THEMES.map((item) => {
            const selected = item.id === theme;
            return (
              <button
                key={item.id}
                type="button"
                role="menuitemradio"
                aria-checked={selected}
                onClick={() => {
                  setTheme(item.id);
                  setOpen(false);
                }}
                className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left transition-colors duration-150 ${
                  selected ? 'bg-accent-soft text-ink' : 'text-ink-soft hover:bg-raised hover:text-ink'
                }`}
              >
                <span
                  className="relative flex h-6 w-6 shrink-0 items-center justify-center overflow-hidden rounded-full border border-line-strong"
                  style={{ backgroundColor: item.swatchBg }}
                  aria-hidden="true"
                >
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: item.swatchAccent }}
                  />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block text-[13px] font-medium leading-tight text-ink">
                    {item.label}
                  </span>
                  <span className="block truncate text-[11px] leading-tight text-ink-muted">
                    {item.description}
                  </span>
                </span>
                {selected && <Check className="h-3.5 w-3.5 shrink-0 text-accent" />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
