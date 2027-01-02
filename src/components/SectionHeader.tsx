import { Link } from 'react-router-dom';
import { BookOpen, CalendarRange, Compass, Languages, Map, type LucideIcon } from 'lucide-react';
import BrandMark from './BrandMark';
import ThemeToggle from './ThemeToggle';

type SectionKey = 'phrases' | 'radar' | 'compare' | 'journal';

const LINKS: Array<{ key: string; to: string; label: string; icon: LucideIcon }> = [
  { key: 'plan', to: '/app', label: 'Plan a trip', icon: Map },
  { key: 'compare', to: '/compare', label: 'Compare', icon: Compass },
  { key: 'radar', to: '/radar', label: 'Radar', icon: CalendarRange },
  { key: 'phrases', to: '/phrases', label: 'Phrasebook', icon: Languages },
  { key: 'journal', to: '/journal', label: 'Journal', icon: BookOpen },
];

/** Sticky header shared by the standalone discovery sections. */
export default function SectionHeader({ current }: { current: SectionKey }) {
  return (
    <header className="no-print sticky top-0 z-40 border-b border-line bg-paper/90 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-wide items-center justify-between gap-4 px-4 sm:px-6">
        <Link to="/" className="flex items-center gap-2.5 text-ink" aria-label="XPLORA home">
          <BrandMark className="h-4 w-4 text-accent" />
          <span className="text-[17px] font-semibold tracking-[-0.01em]">XPLORA</span>
        </Link>

        <nav aria-label="Sections" className="flex items-center gap-1 sm:gap-2">
          {LINKS.map(({ key, to, label, icon: Icon }) => {
            const active = key === current;
            return (
              <Link
                key={key}
                to={to}
                aria-current={active ? 'page' : undefined}
                title={label}
                className={`flex h-9 items-center gap-1.5 rounded-lg px-2.5 text-[13px] font-medium transition-colors duration-150 ${
                  active
                    ? 'bg-raised text-ink'
                    : 'text-ink-soft hover:bg-raised hover:text-ink'
                }`}
              >
                <Icon className="h-4 w-4" />
                <span className={key === 'plan' || key === 'journal' ? 'hidden lg:inline' : 'hidden sm:inline'}>
                  {label}
                </span>
              </Link>
            );
          })}
          <ThemeToggle className="ml-1 h-9 w-9" />
        </nav>
      </div>
    </header>
  );
}
