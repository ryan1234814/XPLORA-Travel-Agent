import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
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
import { useAuth } from '../utils/auth';

/* ------------------------------------------------------------------ *
 * Content
 * ------------------------------------------------------------------ */

type Destination = {
  name: string;
  country: string;
  slug: string;
  blurb: string;
  credit: { author: string; license: string; href: string };
};

/** Real, openly-licensed photography (Wikimedia Commons). */
const DESTINATIONS: Destination[] = [
  {
    name: 'Kyoto',
    country: 'Japan',
    slug: 'kyoto',
    blurb: 'Lantern-lit lanes, temple mornings',
    credit: { author: '663highland', license: 'CC BY 2.5', href: 'https://commons.wikimedia.org/wiki/File:150124_At_Yasakakamimachi_Kyoto_Japan01n.jpg' },
  },
  {
    name: 'Santorini',
    country: 'Greece',
    slug: 'santorini',
    blurb: 'Caldera sunsets and whitewashed cliffs',
    credit: { author: 'Giles Laurent', license: 'CC BY-SA 4.0', href: 'https://commons.wikimedia.org/wiki/File:1000_Three_domes_of_Oia_in_Santorini_Photo_by_Giles_Laurent.jpg' },
  },
  {
    name: 'Patagonia',
    country: 'Chile',
    slug: 'patagonia',
    blurb: 'Granite towers over glacial water',
    credit: { author: 'Winky', license: 'CC BY 2.0', href: 'https://commons.wikimedia.org/wiki/File:A_view_towards_Torres_Del_Paine.jpg' },
  },
  {
    name: 'Tokyo',
    country: 'Japan',
    slug: 'tokyo',
    blurb: 'Neon crossings, quiet shrines',
    credit: { author: 'David Kernan', license: 'CC BY 4.0', href: 'https://commons.wikimedia.org/wiki/File:Shibuya_Crossing,_Aerial.jpg' },
  },
  {
    name: 'Petra',
    country: 'Jordan',
    slug: 'petra',
    blurb: 'A rose-red city carved into rock',
    credit: { author: 'Vyacheslav Argenberg', license: 'CC BY 4.0', href: 'https://commons.wikimedia.org/wiki/File:Al-Khazneh,_Petra,_Jordan.jpg' },
  },
  {
    name: 'Amalfi',
    country: 'Italy',
    slug: 'amalfi',
    blurb: 'Lemon groves above a cobalt sea',
    credit: { author: 'Wiki.Bianco', license: 'CC BY-SA 4.0', href: 'https://commons.wikimedia.org/wiki/File:Amalfi_Coast_(Positano).jpg' },
  },
  {
    name: 'Marrakech',
    country: 'Morocco',
    slug: 'marrakech',
    blurb: 'Spice markets and courtyard riads',
    credit: { author: 'David Broad', license: 'CC BY 3.0', href: 'https://commons.wikimedia.org/wiki/File:Medina_souk,_Marrakech,_Morocco_-_panoramio.jpg' },
  },
  {
    name: 'Lisbon',
    country: 'Portugal',
    slug: 'lisbon',
    blurb: 'Tiled facades and tram-lined hills',
    credit: { author: 'Sharon Hahn Darlin', license: 'CC BY 2.0', href: 'https://commons.wikimedia.org/wiki/File:Alfama,_Lisbon,_Portugal_July_2021_-_Tram.jpg' },
  },
  {
    name: 'Banff',
    country: 'Canada',
    slug: 'banff',
    blurb: 'Turquoise lakes under the Rockies',
    credit: { author: 'Chensiyuan', license: 'CC BY-SA 4.0', href: 'https://commons.wikimedia.org/wiki/File:1_moraine_lake_pano_2019.jpg' },
  },
  {
    name: 'Hanoi',
    country: 'Vietnam',
    slug: 'hanoi',
    blurb: 'Old-quarter bustle, lakeside calm',
    credit: { author: 'Mig Gilbert', license: 'CC BY-SA 2.0', href: 'https://commons.wikimedia.org/wiki/File:Hanoi_Old_Quarter_(40267872341).jpg' },
  },
  {
    name: 'Queenstown',
    country: 'New Zealand',
    slug: 'queenstown',
    blurb: 'Alpine lakes and adventure trails',
    credit: { author: 'Bernard Spragg', license: 'CC0', href: 'https://commons.wikimedia.org/wiki/File:Lake_front_Queenstown_NZ_FZ200_(14554684996).jpg' },
  },
  {
    name: 'Reykjavík',
    country: 'Iceland',
    slug: 'reykjavik',
    blurb: 'Waterfalls, lava fields, northern light',
    credit: { author: 'Diego Delso', license: 'CC BY-SA 4.0', href: 'https://commons.wikimedia.org/wiki/File:Cascada_Dynjandi,_Vestfir%C3%B0ir,_Islandia,_2014-08-14,_DD_136-138_HDR.JPG' },
  },
];

/** Hero reel: five contrasting landscapes from the destinations above. */
const HERO_SLUGS = ['kyoto', 'santorini', 'patagonia', 'tokyo', 'reykjavik'];
const HERO_PLACES = HERO_SLUGS
  .map((slug) => DESTINATIONS.find((d) => d.slug === slug))
  .filter((d): d is Destination => Boolean(d));

const HERO_INTERVAL_MS = 5500;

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

  const navLinks = [
    { href: '#destinations', label: 'Destinations' },
    { href: '#agents', label: 'Agents' },
    { href: '#how', label: 'How it works' },
  ];

  const activePlace = HERO_PLACES[heroIndex];
  const pad = (n: number) => String(n).padStart(2, '0');

  return (
    <div className="min-h-screen bg-paper text-ink">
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

          <div className="hidden items-center gap-8 md:flex">
            {navLinks.map((l) => (
              <a
                key={l.href}
                href={l.href}
                className="text-[14px] text-ink-soft transition-colors duration-150 hover:text-ink"
              >
                {l.label}
              </a>
            ))}
          </div>

          <div className="hidden items-center gap-3 md:flex">
            <ThemeToggle className="h-9 w-9" />
            {user ? (
              <button
                type="button"
                onClick={() => navigate('/app')}
                className="btn-accent inline-flex h-9 items-center rounded-lg px-4 text-[14px] font-medium"
              >
                Open app
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() => navigate(authPath('login'))}
                  className="text-[14px] text-ink-soft transition-colors duration-150 hover:text-ink"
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
              </>
            )}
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
                {navLinks.map((l) => (
                  <a
                    key={l.href}
                    href={l.href}
                    onClick={() => setMenuOpen(false)}
                    className="py-2 text-[15px] text-ink-soft transition-colors hover:text-ink"
                  >
                    {l.label}
                  </a>
                ))}
              </div>
              <div className="mt-3 flex items-center gap-4 border-t border-line pt-4">
                {user ? (
                  <button
                    type="button"
                    onClick={() => navigate('/app')}
                    className="btn-accent ml-auto inline-flex h-10 items-center rounded-lg px-4 text-[14px] font-medium"
                  >
                    Open app
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      onClick={() => { setMenuOpen(false); navigate(authPath('login')); }}
                      className="text-[14px] text-ink-soft hover:text-ink"
                    >
                      Sign in
                    </button>
                    <button
                      type="button"
                      onClick={() => { setMenuOpen(false); navigate(authPath('signup')); }}
                      className="btn-accent ml-auto inline-flex h-10 items-center rounded-lg px-4 text-[14px] font-medium"
                    >
                      Create account
                    </button>
                  </>
                )}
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
                {user ? (
                  <button
                    type="button"
                    onClick={() => navigate('/app')}
                    className="btn-accent group inline-flex h-12 items-center gap-2 rounded-lg px-6 text-[14px] font-medium"
                  >
                    Open app
                    <ArrowRight className="h-4 w-4 transition-transform duration-150 group-hover:translate-x-0.5" />
                  </button>
                ) : (
                  <>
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
                  </>
                )}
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
          </div>
        </section>

        {/* ===== Route preview ===== */}
        <section className="border-t border-white/[0.07] px-5 py-16 sm:py-20" aria-labelledby="journey-map-title">
          <div className="mx-auto grid max-w-wide items-center gap-9 lg:grid-cols-[0.75fr_1.25fr] lg:gap-14">
            <Reveal>
              <p className="eyebrow mb-4">See the shape of the trip</p>
              <h2 id="journey-map-title" className="text-display-md font-semibold text-white">
                Your itinerary,<br />
                <span className="text-slate-500">in motion.</span>
              </h2>
              <p className="mt-5 max-w-md text-[15px] leading-relaxed text-slate-400">
                Follow every stop, see how the journey connects, and zoom in when a route catches your eye.
              </p>
              <button
                type="button"
                onClick={() => navigate('/app')}
                className="group mt-7 inline-flex items-center gap-1.5 text-[13.5px] font-medium text-sky-300 transition-colors hover:text-sky-200"
              >
                Map my own journey
                <ArrowRight className="h-4 w-4 transition-transform duration-300 group-hover:translate-x-0.5" />
              </button>
            </Reveal>
            <Reveal delay={0.08}>
              <div className="landing-journey-card">
                <div className="landing-journey-map-head">
                  <div>
                    <p className="text-[10px] font-medium uppercase tracking-[0.15em] text-slate-500">Sample route</p>
                    <p className="mt-1 text-[14px] font-medium text-white">London <span className="px-1 text-slate-600">→</span> Barcelona</p>
                  </div>
                  <span className="landing-journey-status"><i /> Route preview</span>
                </div>
                <LandingJourneyMap />
                <p className="landing-journey-caption">Drag to explore. Use the controls to zoom. Your plan gets the same connected view.</p>
              </div>
            </Reveal>
          </div>
        </section>

        {/* ===== Destinations ===== */}
        <section id="destinations" aria-labelledby="destinations-title" className="scroll-mt-16 border-t border-line px-6 py-20 sm:py-28">
          <div className="mx-auto max-w-wide">
            <div className="mb-12 flex flex-wrap items-end justify-between gap-6">
              <h2 id="destinations-title" className="font-display text-display-lg text-ink">
                Twelve places to start
              </h2>
              <p className="max-w-sm text-[14px] leading-relaxed text-ink-soft">
                Sign in to open the planner with one of these pre-filled. Or type anywhere on earth.
              </p>
            </div>

            <ul className="grid grid-cols-2 gap-x-5 gap-y-8 sm:grid-cols-3 lg:grid-cols-4">
              {DESTINATIONS.map((d, i) => (
                <li key={d.slug}>
                  <button
                    type="button"
                    onClick={() => openDestination(d.name)}
                    aria-label={`Plan a trip to ${d.name}, ${d.country}`}
                    className="group block w-full text-left focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-accent"
                  >
                    <div className="aspect-[4/5] w-full overflow-hidden rounded-xl border border-line bg-raised">
                      <img
                        src={`/images/card/${d.slug}.webp`}
                        alt={`${d.name}, ${d.country}`}
                        width={720}
                        height={900}
                        loading={i < 4 ? 'eager' : 'lazy'}
                        decoding="async"
                        className="h-full w-full object-cover"
                      />
                    </div>
                    <div className="mt-3 flex items-baseline justify-between gap-3">
                      <span className="text-[16px] font-medium text-ink transition-colors duration-150 group-hover:text-accent">
                        {d.name}
                      </span>
                      <span className="text-[13px] text-ink-muted">{d.country}</span>
                    </div>
                    <p className="mt-1 text-[13px] leading-snug text-ink-soft">{d.blurb}</p>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </section>

        {/* ===== Agents ===== */}
        <section id="agents" aria-labelledby="agents-title" className="scroll-mt-16 border-t border-line px-6 py-20 sm:py-28">
          <div className="mx-auto max-w-wide">
            <div className="grid gap-12 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)] lg:gap-16">
              <div className="lg:sticky lg:top-24 lg:self-start">
                <h2 id="agents-title" className="font-display text-display-lg text-ink">
                  Six agents, one journey
                </h2>
                <p className="mt-5 max-w-md text-[15px] leading-relaxed text-ink-soft">
                  Each agent owns one discipline and passes its findings to the next, so nothing about
                  your trip is guessed in isolation.
                </p>
                <button
                  type="button"
                  onClick={() => navigate(user ? '/app' : authPath('signup'))}
                  className="group mt-6 inline-flex items-center gap-1.5 text-[14px] font-medium text-accent transition-colors duration-150 hover:text-accent-hover"
                >
                  {user ? 'Open the app' : 'Create an account'}
                  <ArrowRight className="h-4 w-4 transition-transform duration-150 group-hover:translate-x-0.5" />
                </button>
              </div>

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
            </div>
          </div>
        </section>

        {/* ===== How it works ===== */}
        <section id="how" aria-labelledby="how-title" className="scroll-mt-16 border-t border-line px-6 py-20 sm:py-28">
          <div className="mx-auto max-w-wide">
            <div className="mb-14 max-w-2xl">
              <h2 id="how-title" className="font-display text-display-lg text-ink">
                Three steps to somewhere new
              </h2>
            </div>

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
          <div className="relative mx-auto max-w-wide px-6 py-24 sm:py-32">
            <div className="max-w-2xl">
              <h2 id="cta-title" className="font-display text-display-md text-white">
                Tell us where you&apos;re going
              </h2>
              <p className="mt-4 max-w-md text-[15px] leading-relaxed text-white/80">
                Describe the place and your dates. The agents handle the research, pricing and routing.
              </p>
              <div className="mt-8 flex flex-wrap items-center gap-3">
                {user ? (
                  <button
                    type="button"
                    onClick={() => navigate('/app')}
                    className="btn-accent inline-flex h-12 items-center gap-2 rounded-lg px-6 text-[14px] font-medium"
                  >
                    Open app
                    <ArrowRight className="h-4 w-4" />
                  </button>
                ) : (
                  <>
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
                  </>
                )}
              </div>
            </div>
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
            <nav aria-label="Footer" className="flex items-center gap-6 text-[13px] text-ink-soft">
              <a href="#destinations" className="transition-colors duration-150 hover:text-ink">Destinations</a>
              <a href="#agents" className="transition-colors duration-150 hover:text-ink">Agents</a>
              <a href="#how" className="transition-colors duration-150 hover:text-ink">How it works</a>
              {user ? (
                <button type="button" onClick={() => navigate('/app')} className="transition-colors duration-150 hover:text-ink">
                  Open app
                </button>
              ) : (
                <button type="button" onClick={() => navigate(authPath('login'))} className="transition-colors duration-150 hover:text-ink">
                  Sign in
                </button>
              )}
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
