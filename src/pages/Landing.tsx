import { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Compass,
  Search,
  Brain,
  Globe,
  Wallet,
  Navigation,
  ArrowRight,
  Menu,
  X,
} from 'lucide-react';
import BrandMark from '../components/BrandMark';
import ThemeToggle from '../components/ThemeToggle';
import Compass3D from '../components/Compass3D';
import LandingAtlas from '../components/LandingAtlas';
import Reveal from '../components/Reveal';
import ContourField from '../components/ContourField';
import StampSeal from '../components/StampSeal';
import { DESTINATIONS, HERO_PLACES } from '../data/destinations';
import { bearingDegrees } from '../utils/geo';
import { useAuth } from '../utils/auth';

/* ------------------------------------------------------------------ *
 * Content
 * ------------------------------------------------------------------ */

const HERO_INTERVAL_MS = 5500;
const COMPASS_ORIGIN = { lat: 51.5072, lng: -0.1276 };

const AGENTS = [
  {
    id: 'architect',
    name: 'Itinerary Architect',
    role: 'Sequences your days',
    blurb: 'Balances pace, distance and opening hours into a day-by-day plan that flows on the ground.',
    Icon: Compass,
  },
  {
    id: 'local',
    name: 'Local Expert',
    role: 'Cultural detail',
    blurb: 'Unwritten customs, sensory profiles and folklore — the texture of a place that guidebooks miss.',
    Icon: Brain,
  },
  {
    id: 'weather',
    name: 'Weather Analyst',
    role: 'Plans around the sky',
    blurb: 'Reads live forecasts and seasons so beaches land on sunny days and museums on the rainy ones.',
    Icon: Globe,
  },
  {
    id: 'budget',
    name: 'Budget Optimizer',
    role: 'Real numbers',
    blurb: 'Costs in local currency — meals, transit, entries — mapped to the tier you choose.',
    Icon: Wallet,
  },
  {
    id: 'transport',
    name: 'Transport Planner',
    role: 'Moves you smartly',
    blurb: 'Live transit, walking times and route planning between every stop on your map.',
    Icon: Navigation,
  },
  {
    id: 'research',
    name: 'Ask XPLORA',
    role: 'Answers anything',
    blurb: 'Researches the live web, geocodes the location and returns a cited answer about any place on Earth.',
    Icon: Search,
  },
];

const STEPS = [
  {
    title: 'Tell us where',
    body: 'Destination, dates, pace, interests and budget — a short guided flow, not a form to fear.',
  },
  {
    title: 'The agents research',
    body: 'Six specialists work in parallel, cross-checking weather, transit, cost and culture against each other.',
  },
  {
    title: 'Follow your days',
    body: 'A day-by-day plan with costs, local insight, transport routing and weather — ready for PDF and calendar.',
  },
];

/* ------------------------------------------------------------------ *
 * Page
 * ------------------------------------------------------------------ */

export default function Landing() {
  const navigate = useNavigate();
  const { user } = useAuth();
  const [menuOpen, setMenuOpen] = useState(false);
  const [heroIndex, setHeroIndex] = useState(0);
  const [reduceMotion, setReduceMotion] = useState(false);
  const [scrollProgress, setScrollProgress] = useState(0);

  // Subtle reading-progress hairline along the top edge.
  useEffect(() => {
    const onScroll = () => {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      setScrollProgress(max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0);
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  // Respect the OS reduced-motion setting for the place reel.
  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    const sync = () => setReduceMotion(query.matches);
    sync();
    query.addEventListener('change', sync);
    return () => query.removeEventListener('change', sync);
  }, []);

  // Advance through the featured places; pauses when the tab is hidden.
  useEffect(() => {
    if (reduceMotion) return;
    let timer = window.setInterval(() => {
      if (!document.hidden) setHeroIndex((i) => (i + 1) % HERO_PLACES.length);
    }, HERO_INTERVAL_MS);
    const onVisibility = () => {
      if (document.hidden) {
        window.clearInterval(timer);
      } else {
        window.clearInterval(timer);
        timer = window.setInterval(() => setHeroIndex((i) => (i + 1) % HERO_PLACES.length), HERO_INTERVAL_MS);
      }
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [reduceMotion]);

  // Warm the remaining hero images once the first slide has painted.
  useEffect(() => {
    HERO_PLACES.slice(1).forEach((place) => {
      const img = new Image();
      img.src = `/images/hero/${place.slug}.webp`;
    });
  }, []);

  const authPath = (mode: 'login' | 'signup', next = '/app') =>
    `/${mode}?next=${encodeURIComponent(next)}`;

  const openDestination = (name: string) => {
    const target = `/app?dest=${encodeURIComponent(name)}`;
    navigate(user ? target : authPath('signup', target));
  };

  const navLinks: Array<{ href?: string; to?: string; label: string }> = [
    { href: '#atlas', label: '3D atlas' },
    { href: '#destinations', label: 'Destinations' },
    { href: '#agents', label: 'Agents' },
    { href: '#how', label: 'How it works' },
    { to: '/compare', label: 'Compare' },
    { to: '/radar', label: 'Radar' },
    { to: '/phrases', label: 'Phrasebook' },
    { to: '/journal', label: 'Journal' },
  ];

  const activePlace = HERO_PLACES[heroIndex];
  const compassHeading = useMemo(
    () => (activePlace ? bearingDegrees(COMPASS_ORIGIN, { lat: activePlace.lat, lng: activePlace.lng }) : 0),
    [activePlace],
  );
  const nextPlace = HERO_PLACES[(heroIndex + 1) % HERO_PLACES.length];
  const pad = (n: number) => String(n).padStart(2, '0');

  return (
    <div className="min-h-screen bg-paper text-ink">
      <div
        className="scroll-progress-bar w-full"
        style={{ transform: `scaleX(${scrollProgress})` }}
        aria-hidden="true"
      />
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-ink focus:px-4 focus:py-2 focus:text-[13px] focus:font-medium focus:text-paper"
      >
        Skip to content
      </a>

      {/* ===== Nav ===== */}
      <header className="sticky top-0 z-40 border-b border-line bg-paper/90 backdrop-blur-md">
        <nav aria-label="Main" className="relative mx-auto flex h-16 max-w-wide items-center justify-between gap-4 px-6">
          <a href="#main" className="flex items-center gap-2.5 text-ink" aria-label="XPLORA home">
            <BrandMark className="h-4 w-4 text-accent" />
            <span className="text-[17px] font-semibold tracking-[-0.01em]">XPLORA</span>
          </a>

          <div className="hidden items-center gap-7 md:flex">
            {navLinks.map((l) =>
              l.to ? (
                <Link
                  key={l.to}
                  to={l.to}
                  className="text-[14px] text-ink-soft transition-colors duration-150 hover:text-ink"
                >
                  {l.label}
                </Link>
              ) : (
                <a
                  key={l.href}
                  href={l.href}
                  className="text-[14px] text-ink-soft transition-colors duration-150 hover:text-ink"
                >
                  {l.label}
                </a>
              ),
            )}
          </div>

          <div className="hidden items-center gap-2 md:flex">
            <ThemeToggle className="h-9 w-9" />
            <button
              type="button"
              onClick={() => navigate(authPath('login'))}
              className="btn-secondary inline-flex h-9 items-center rounded-lg px-4 text-[14px] font-medium"
            >
              Sign in
            </button>
            <button
              type="button"
              onClick={() => navigate(authPath('signup'))}
              className="btn-accent inline-flex h-9 items-center rounded-lg px-4 text-[14px] font-medium"
            >
              Create account
            </button>
          </div>

          <div className="flex items-center gap-2 md:hidden">
            <ThemeToggle />
            <button
              type="button"
              onClick={() => setMenuOpen((v) => !v)}
              aria-label={menuOpen ? 'Close menu' : 'Open menu'}
              aria-expanded={menuOpen}
              className="flex h-9 w-9 items-center justify-center rounded-lg border border-line text-ink"
            >
              {menuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
          </div>

          {menuOpen && (
            <div className="absolute inset-x-0 top-full border-b border-line bg-paper px-6 py-4 shadow-soft md:hidden">
              <div className="flex flex-col gap-1">
                {navLinks.map((l) =>
                  l.to ? (
                    <Link
                      key={l.to}
                      to={l.to}
                      onClick={() => setMenuOpen(false)}
                      className="py-2 text-[15px] text-ink-soft transition-colors hover:text-ink"
                    >
                      {l.label}
                    </Link>
                  ) : (
                    <a
                      key={l.href}
                      href={l.href}
                      onClick={() => setMenuOpen(false)}
                      className="py-2 text-[15px] text-ink-soft transition-colors hover:text-ink"
                    >
                      {l.label}
                    </a>
                  ),
                )}
              </div>
              <div className="mt-3 flex items-center justify-between gap-3 border-t border-line pt-4">
                <button
                  type="button"
                  onClick={() => { setMenuOpen(false); navigate(authPath('login')); }}
                  className="btn-secondary inline-flex h-10 items-center rounded-lg px-4 text-[14px] font-medium"
                >
                  Sign in
                </button>
                <button
                  type="button"
                  onClick={() => { setMenuOpen(false); navigate(authPath('signup')); }}
                  className="btn-accent inline-flex h-10 items-center rounded-lg px-4 text-[14px] font-medium"
                >
                  Create account
                </button>
              </div>
            </div>
          )}
        </nav>
      </header>

      <main id="main">
        {/* ===== Hero: rotating places ===== */}
        <section className="relative isolate overflow-hidden bg-[#14100c]" aria-label="Featured destinations">
          <div className="absolute inset-0">
            {HERO_PLACES.map((place, i) => (
              <img
                key={place.slug}
                src={`/images/hero/${place.slug}.webp`}
                alt={i === heroIndex ? `${place.name}, ${place.country}` : ''}
                aria-hidden={i !== heroIndex}
                loading={i === 0 ? 'eager' : 'lazy'}
                decoding="async"
                className={`hero-slide absolute inset-0 h-full w-full object-cover ${i === heroIndex ? 'hero-slide-active' : ''}`}
              />
            ))}
          </div>
          <div
            aria-hidden="true"
            className="absolute inset-0 bg-[linear-gradient(90deg,rgba(20,16,12,0.88)_0%,rgba(20,16,12,0.64)_44%,rgba(20,16,12,0.16)_100%)]"
          />
          <div
            aria-hidden="true"
            className="absolute inset-x-0 bottom-0 h-40 bg-gradient-to-t from-[#14100c]/75 to-transparent"
          />

          <div className="relative mx-auto flex min-h-[84svh] w-full max-w-wide flex-col justify-center px-6 pb-16 pt-20">
            <div className="max-w-2xl">
              <h1 className="font-display text-display-xl text-white">
                Six specialists plan your next trip, day by day
              </h1>
              <p className="mt-6 max-w-xl text-[17px] leading-relaxed text-white/85 sm:text-[18px]">
                Six AI agents research, design and cost your trip in real time — then hand you a
                day-by-day plan you can actually follow.
              </p>

              <div className="mt-8 flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => navigate(authPath('signup'))}
                  className="btn-accent group inline-flex h-12 items-center gap-2 rounded-lg px-6 text-[14px] font-medium"
                >
                  Create an account
                  <ArrowRight className="h-4 w-4 transition-transform duration-150 group-hover:translate-x-0.5" />
                </button>
                <button
                  type="button"
                  onClick={() => navigate(authPath('login'))}
                  className="inline-flex h-12 items-center rounded-lg border border-white/35 px-5 text-[14px] font-medium text-white transition-colors duration-150 hover:border-white/60 hover:bg-white/10"
                >
                  Sign in
                </button>
              </div>

              {/* Place caption + reel controls */}
              <div className="mt-10 flex flex-wrap items-center gap-x-4 gap-y-3">
                <span
                  key={activePlace?.slug}
                  className="place-caption font-mono text-[12px] text-white/85"
                >
                  {pad(heroIndex + 1)} / {pad(HERO_PLACES.length)} · {activePlace?.name}, {activePlace?.country}
                </span>
                <div className="flex items-center gap-1" role="group" aria-label="Choose featured place">
                  {HERO_PLACES.map((place, i) => (
                    <button
                      key={place.slug}
                      type="button"
                      onClick={() => setHeroIndex(i)}
                      aria-label={`Show ${place.name}, ${place.country}`}
                      aria-pressed={i === heroIndex}
                      className="px-1 py-2"
                    >
                      <span
                        className={`block h-0.5 rounded-full transition-colors duration-300 ${
                          i === heroIndex ? 'w-7 bg-white' : 'w-4 bg-white/35 hover:bg-white/60'
                        }`}
                      />
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {activePlace && (
              <button
                type="button"
                onClick={() => setHeroIndex((index) => (index + 1) % HERO_PLACES.length)}
                className="hero-compass float-slow group absolute bottom-10 right-3 hidden w-[200px] flex-col items-center rounded-2xl border border-white/15 bg-[#14100c]/60 p-3 text-left backdrop-blur-sm transition-colors duration-200 hover:border-white/35 lg:flex xl:right-0"
                aria-label={`3D compass pointing from London to ${activePlace.name}. Show next featured place: ${nextPlace.name}`}
                title={`Pointing from London to ${activePlace.name} — click for ${nextPlace.name}`}
              >
                <div className="h-[158px] w-full transition-transform duration-500 ease-nice group-hover:-translate-y-0.5">
                  <Compass3D heading={compassHeading} />
                </div>
                <div className="mt-1 w-full border-t border-white/15 pt-2.5">
                  <p className="font-mono text-[10px] text-white/60">London → {activePlace.name}</p>
                  <p className="mt-1 flex items-baseline justify-between gap-2 text-[12px] text-white/90">
                    <span>Bearing {String(Math.round(compassHeading) % 360).padStart(3, '0')}°</span>
                    <span className="text-white/55 transition-colors duration-150 group-hover:text-white/85">Next place</span>
                  </p>
                </div>
              </button>
            )}
          </div>
        </section>

        <LandingAtlas
          onPlanDestination={openDestination}
          onStartPlanning={() => navigate(authPath('signup'))}
        />

        {/* ===== Destinations ===== */}
        <section id="destinations" aria-labelledby="destinations-title" className="scroll-mt-16 border-t border-line px-6 py-20 sm:py-28">
          <div className="mx-auto max-w-wide">
            <Reveal className="mb-12 flex flex-wrap items-end justify-between gap-6">
              <div>
                <p className="mb-3 font-mono text-[12px] text-accent">Field notes · twelve places</p>
                <h2 id="destinations-title" className="font-display text-display-lg text-ink">
                  Twelve places to start
                </h2>
              </div>
              <p className="max-w-sm text-[14px] leading-relaxed text-ink-soft">
                Sign in to open the planner with one of these pre-filled. Or type anywhere on earth.
              </p>
            </Reveal>

            <ul className="grid grid-cols-2 gap-x-5 gap-y-8 sm:grid-cols-3 lg:grid-cols-4">
              {DESTINATIONS.map((d, i) => (
                <li key={d.slug}>
                  <Reveal delay={(i % 4) * 70}>
                    <button
                      type="button"
                      onClick={() => openDestination(d.name)}
                      aria-label={`Plan a trip to ${d.name}, ${d.country}`}
                      className="group block w-full text-left focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent"
                    >
                      <div className="card-3d relative aspect-[4/5] w-full overflow-hidden rounded-xl border border-line bg-raised group-hover:border-line-strong">
                        <img
                          src={`/images/card/${d.slug}.webp`}
                          alt={`${d.name}, ${d.country}`}
                          width={720}
                          height={900}
                          loading={i < 4 ? 'eager' : 'lazy'}
                          decoding="async"
                          className="h-full w-full object-cover transition-transform duration-700 ease-nice group-hover:scale-[1.045]"
                        />
                        <span className="pointer-events-none absolute left-2.5 top-2.5 inline-flex items-center gap-1 rounded-full border border-white/20 bg-[#14100c]/65 px-2 py-1 font-mono text-[10px] text-white/85 backdrop-blur-[2px]">
                          <Navigation className="h-2.5 w-2.5" aria-hidden="true" />
                          {String(i + 1).padStart(2, '0')}
                        </span>
                      </div>
                      <div className="mt-3 flex items-baseline justify-between gap-3">
                        <span className="text-[16px] font-medium text-ink transition-colors duration-150 group-hover:text-accent">
                          {d.name}
                        </span>
                        <span className="text-[13px] text-ink-muted">{d.country}</span>
                      </div>
                      <p className="mt-1 text-[13px] leading-snug text-ink-soft">{d.blurb}</p>
                    </button>
                  </Reveal>
                </li>
              ))}
            </ul>
          </div>
        </section>

        {/* ===== Agents ===== */}
        <section id="agents" aria-labelledby="agents-title" className="scroll-mt-16 border-t border-line px-6 py-20 sm:py-28">
          <div className="mx-auto max-w-wide">
            <div className="grid gap-12 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)] lg:gap-16">
              <Reveal className="lg:sticky lg:top-24 lg:self-start">
                <p className="mb-3 font-mono text-[12px] text-accent">Six disciplines</p>
                <h2 id="agents-title" className="font-display text-display-lg text-ink">
                  Six agents, one journey
                </h2>
                <p className="mt-5 max-w-md text-[15px] leading-relaxed text-ink-soft">
                  Each agent owns one discipline and passes its findings to the next, so nothing about
                  your trip is guessed in isolation.
                </p>
                <button
                  type="button"
                  onClick={() => navigate(authPath('signup'))}
                  className="group mt-6 inline-flex items-center gap-1.5 text-[14px] font-medium text-accent transition-colors duration-150 hover:text-accent-hover"
                >
                  Create an account
                  <ArrowRight className="h-4 w-4 transition-transform duration-150 group-hover:translate-x-0.5" />
                </button>
              </Reveal>

              <Reveal delay={90}>
                <ul className="divide-y divide-line border-y border-line">
                  {AGENTS.map((a) => (
                    <li key={a.id} className="flex gap-4 py-5">
                      <a.Icon className="mt-0.5 h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5">
                          <h3 className="text-[15px] font-medium text-ink">{a.name}</h3>
                          <p className="text-[13px] text-ink-muted">{a.role}</p>
                        </div>
                        <p className="mt-1 text-[14px] leading-relaxed text-ink-soft">{a.blurb}</p>
                      </div>
                    </li>
                  ))}
                </ul>
              </Reveal>
            </div>
          </div>
        </section>

        {/* ===== How it works ===== */}
        <section id="how" aria-labelledby="how-title" className="scroll-mt-16 border-t border-line px-6 py-20 sm:py-28">
          <div className="mx-auto max-w-wide">
            <Reveal className="mb-14 max-w-2xl">
              <p className="mb-3 font-mono text-[12px] text-accent">Field guide</p>
              <h2 id="how-title" className="font-display text-display-lg text-ink">
                Three steps to somewhere new
              </h2>
            </Reveal>

            <Reveal delay={90}>
            <ol className="grid gap-10 md:grid-cols-3 md:gap-8">
              {STEPS.map((s, i) => (
                <li key={s.title}>
                  <div className="mb-5 flex items-center gap-3">
                    <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-accent/50">
                      <span className="h-1.5 w-1.5 rounded-full bg-accent" />
                    </span>
                    <span className="font-mono text-[12px] text-ink-muted">{pad(i + 1)}</span>
                    {i < STEPS.length - 1 && (
                      <span className="ml-1 hidden h-px flex-1 border-t border-dashed border-line-strong md:block" aria-hidden="true" />
                    )}
                  </div>
                  <h3 className="text-[18px] font-medium text-ink">{s.title}</h3>
                  <p className="mt-2 text-[14px] leading-relaxed text-ink-soft">{s.body}</p>
                </li>
              ))}
            </ol>
            </Reveal>
          </div>
        </section>

        {/* ===== Closing CTA ===== */}
        <section aria-labelledby="cta-title" className="relative isolate overflow-hidden border-t border-line bg-[#14100c]">
          <img
            src="/images/hero/patagonia.webp"
            alt=""
            aria-hidden="true"
            loading="lazy"
            decoding="async"
            className="absolute inset-0 h-full w-full object-cover"
          />
          <div aria-hidden="true" className="absolute inset-0 bg-[#14100c]/80" />
          <ContourField className="text-white" opacity={0.16} />
          <StampSeal className="pointer-events-none absolute right-10 top-1/2 hidden h-44 w-44 -translate-y-1/2 text-white/55 xl:block" />
          <div className="relative mx-auto max-w-wide px-6 py-24 sm:py-32">
            <Reveal className="max-w-2xl">
              <p className="mb-3 font-mono text-[12px] text-white/60">Your next journey</p>
              <h2 id="cta-title" className="font-display text-display-md text-white">
                Tell us where you&apos;re going
              </h2>
              <p className="mt-4 max-w-md text-[15px] leading-relaxed text-white/80">
                Describe the place and your dates. The agents handle the research, pricing and routing.
              </p>
              <div className="mt-8 flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => navigate(authPath('signup'))}
                  className="btn-accent inline-flex h-12 items-center gap-2 rounded-lg px-6 text-[14px] font-medium"
                >
                  Create an account
                  <ArrowRight className="h-4 w-4" />
                </button>
                <button
                  type="button"
                  onClick={() => navigate(authPath('login'))}
                  className="inline-flex h-12 items-center rounded-lg border border-white/35 px-5 text-[14px] font-medium text-white transition-colors duration-150 hover:border-white/60 hover:bg-white/10"
                >
                  Sign in
                </button>
              </div>
            </Reveal>
          </div>
        </section>
      </main>

      {/* ===== Footer ===== */}
      <footer className="border-t border-line px-6 py-10">
        <div className="mx-auto max-w-wide">
          <div className="flex flex-col items-start justify-between gap-6 sm:flex-row sm:items-center">
            <div className="flex items-center gap-2.5">
              <BrandMark className="h-4 w-4 text-accent" />
              <span className="text-[15px] font-semibold text-ink">XPLORA</span>
              <span className="text-[13px] text-ink-muted">Day-by-day trip planner</span>
            </div>
            <nav aria-label="Footer" className="flex flex-wrap items-center gap-6 text-[13px] text-ink-soft">
              <a href="#atlas" className="transition-colors duration-150 hover:text-ink">3D atlas</a>
              <a href="#destinations" className="transition-colors duration-150 hover:text-ink">Destinations</a>
              <a href="#agents" className="transition-colors duration-150 hover:text-ink">Agents</a>
              <a href="#how" className="transition-colors duration-150 hover:text-ink">How it works</a>
              <Link to="/compare" className="transition-colors duration-150 hover:text-ink">Compare</Link>
              <Link to="/radar" className="transition-colors duration-150 hover:text-ink">Radar</Link>
              <Link to="/phrases" className="transition-colors duration-150 hover:text-ink">Phrasebook</Link>
              <Link to="/journal" className="transition-colors duration-150 hover:text-ink">Journal</Link>
              <button type="button" onClick={() => navigate(authPath('login'))} className="transition-colors duration-150 hover:text-ink">
                Sign in
              </button>
            </nav>
          </div>

          <details className="group mt-8 border-t border-line pt-5">
            <summary className="cursor-pointer list-none text-[12px] text-ink-muted transition-colors hover:text-ink-soft">
              Photography credits
              <span className="ml-1 inline-block transition-transform group-open:rotate-90">›</span>
            </summary>
            <ul className="mt-3 grid gap-x-6 gap-y-1.5 text-[12px] text-ink-muted sm:grid-cols-2 lg:grid-cols-3">
              {DESTINATIONS.map((d) => (
                <li key={d.slug}>
                  <a
                    href={d.credit.href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="transition-colors hover:text-ink"
                  >
                    {d.name} — {d.credit.author} ({d.credit.license})
                  </a>
                </li>
              ))}
            </ul>
          </details>
        </div>
      </footer>
    </div>
  );
}
