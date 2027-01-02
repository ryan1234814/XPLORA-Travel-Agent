import { Moon, Sun } from 'lucide-react';
import { toggleTheme, useTheme } from '../utils/theme';

interface Props {
  className?: string;
}

/** Switches between the paper (light) and ink (dark) palettes. */
export default function ThemeToggle({ className = '' }: Props) {
  const theme = useTheme();
  const dark = theme === 'dark';
  const label = dark ? 'Switch to light theme' : 'Switch to dark theme';

  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={label}
      title={label}
      className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-line bg-surface text-ink-soft transition-colors duration-150 hover:bg-raised hover:text-ink ${className}`}
    >
      {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
    </button>
  );
}
