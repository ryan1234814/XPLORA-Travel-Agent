import { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import {
  Download,
  MapPin,
  Calendar,
  Wallet,
  Heart,
  ChevronRight,
  Search,
  RefreshCcw,
  ArrowRight,
  Sun,
  Camera,
  Utensils,
  History,
  Activity,
  Trees as Tree,
  Plane,
  Train,
  Car,
  Bus,
  Clock,
  Navigation,
  ShieldCheck,
  Info,
  X,
  Moon,
  ShoppingBag,
  Dumbbell,
  Music,
  Landmark,
  Globe,
  Shield,
  Compass,
  BookOpen,
  Flower2,
  Bird,
  Thermometer,
  Footprints,
  Flame,
  AlertCircle,
  LayoutDashboard,
  LogIn,
  Loader2,
  Plus,
  CalendarRange,
  Languages,
} from 'lucide-react';
import axios from 'axios';
import BrandMark from './components/BrandMark';
import ThemeToggle from './components/ThemeToggle';

// Lightweight web-research fallback used when the backend is unreachable or returns no LLM data.
// It uses DuckDuckGo HTML search to build a usable itinerary/weather so the app still works.
async function webSearchFallback(destination: string, duration: number, interests: string[], budget: string, travelDates: string, pace: string, groupSize: number, groupType: string) {
  void budget;
  void travelDates;
  const search = async (query: string) => {
    try {
      const res = await axios.get('https://html.duckduckgo.com/html/', {
        params: { q: query },
        headers: { 'User-Agent': 'XploraTravel/1.0' },
        timeout: 10000,
      });
      const html = res.data as string;
      const links: { title: string; snippet: string; href: string }[] = [];
      if (typeof DOMParser === 'undefined') return [];
      const doc = new DOMParser().parseFromString(html, 'text/html');
      doc.querySelectorAll('.result__a, .result__snippet').forEach((el) => {
        const text = (el.textContent || '').trim();
        if (!text) return;
        if (el.classList.contains('result__a')) {
          const rawHref = (el.getAttribute('href') || '').replace(/\/uddg=/, '');
          const safeHref = /^https?:\/\//i.test(rawHref) ? rawHref : '';
          const existing = links[links.length - 1];
          if (existing) existing.title = text;
          else links.push({ title: text, snippet: '', href: safeHref });
        } else if (el.classList.contains('result__snippet') && links.length) {
          links[links.length - 1].snippet = text;
        }
      });
      return links.slice(0, 6);
    } catch {
      return [];
    }
  };

  const symbol = destination.toLowerCase().includes('japan') || destination.toLowerCase().includes('tokyo') || destination.toLowerCase().includes('kyoto') || destination.toLowerCase().includes('osaka') ? '¥' : '$';

  const attractions = await search(`${destination} best attractions things to do must see`);
  const food = await search(`${destination} best restaurants local food ${interests.join(' ')}`);
  const tips = await search(`${destination} travel tips local customs etiquette`);

  const activitiesPerDay = { Relaxed: 2, Moderate: 3, Active: 4, Intense: 5 }[pace] || 3;
  const dayThemes = ['Arrival & Discovery', 'Cultural Immersion', 'Local Exploration', 'Hidden Gems', 'Signature Experiences', 'Adventure Day', 'Relaxation & Reflection', 'Farewell & Memories'];

  const days: DayData[] = [];
  for (let d = 1; d <= duration; d++) {
    const activities: ActivityData[] = [];
    activities.push({
      time: '09:00 AM',
      title: `Day ${d} Morning - Discover ${destination}`,
      description: `Start your day exploring the top-rated highlights of ${destination}. ${attractions[0] ? attractions[0].title + ': ' + attractions[0].snippet.slice(0, 120) : 'Immerse yourself in the local culture and scenery.'}`,
      location: destination,
      tag: 'Culture',
      map_query: destination,
      transport_to_next: { mode: 'Walking', duration: '15 min', cost: 'Free', instructions: `Walk to your next stop in ${destination}` }
    });
    const limitCheck = activitiesPerDay;
    if (limitCheck >= 2) {
      activities.push({
        time: '12:30 PM',
        title: `Day ${d} Lunch - Local Flavors`,
        description: `Enjoy authentic local cuisine. ${food[0] ? food[0].title + ': ' + food[0].snippet.slice(0, 120) : 'Try the region\'s most recommended local dishes.'}`,
        location: `${destination} dining area`,
        tag: 'Gastronomy',
        map_query: `restaurants in ${destination}`,
        transport_to_next: { mode: 'Walking', duration: '10 min', cost: 'Free', instructions: `Walk to your afternoon destination` }
      });
    }
    if (limitCheck >= 3) {
      activities.push({
        time: '03:00 PM',
        title: `Day ${d} Afternoon - ${interests[0] || 'Exploration'}`,
        description: `Continue your journey with activities aligned to your interests: ${interests.join(', ')}. ${tips[0] ? 'Local tip: ' + tips[0].snippet.slice(0, 120) : 'Discover hidden gems and local favorites.'}`,
        location: `${destination} attractions`,
        tag: interests[0] || 'Adventure',
        map_query: `things to do in ${destination}`,
      });
    }
    days.push({
      day_number: d,
      day_name: `Day ${d}`,
      theme: dayThemes[(d - 1) % dayThemes.length],
      activities
    });
  }

  return {
    trip_title: `Discover ${destination} - Your ${duration}-Day Journey`,
    overview: `A curated ${duration}-day experience in ${destination} for ${groupSize} ${groupType.toLowerCase()} traveler(s), shaped by your interests in ${interests.join(', ')}.`,
    sustainability_score: 70,
    price_range: `${symbol}0 - ${symbol}9999 (estimate)`,
    concierge_note: `This plan was assembled from live web research on ${new Date().toISOString().slice(0, 10)} when the primary planning service was unavailable. Always confirm opening hours and reservations locally.`,
    days,
    _source: 'web_search_fallback',
    _research: { attractions, food, tips },
  };
}

import AskPlace from './pages/AskPlace';
import SmartPackTracker from './components/SmartPackTracker';
import { PlaceEnrichment } from './components/PlaceEnrichment';
import TripRating from './components/TripRating';
import ItineraryRouteMap from './components/ItineraryRouteMap';
import TripLegsGlobe from './components/TripLegsGlobe';
import AtlasGlobe from './components/AtlasGlobe';
import ContourField from './components/ContourField';
import { getCurrencyForDestination } from './utils/currency';
import { get3DPalette, useTheme } from './utils/theme';
import { lookupCoordinate } from './data/destinations';
import { formatCoordinate } from './utils/geo';
import { generateItineraryICS, generateItineraryPDF } from './utils/export';

// API Configuration
import { API_BASE_URL } from './utils/apiBase';
import { fetchSavedItinerary, refreshAuth, signOut, useAuth, apiError } from './utils/auth';
import { parseAgentField, parseStoredPlan } from './utils/savedTrips';

// Types
export interface ActivityData {
  time: string;
  title: string;
  place_name?: string;
  description: string;
  location: string;
  tag: string;
  map_query?: string;
  transport_to_next?: {
    mode: string;
    duration: string;
    cost: string;
    instructions: string;
  };
}

export interface DayData {
  day_number: number;
  day_name: string;
  theme: string;
  city?: string;
  activities: ActivityData[];
}

export interface TripStop {
  city: string;
  days: number;
}

export interface TransitLeg {
  from_city: string;
  to_city: string;
  mode: string;
  duration: string;
  cost: string;
  distance_km?: number;
  currency?: string;
  currency_symbol?: string;
  booking_tip?: string;
}

export interface ItineraryData {
  trip_title: string;
  overview: string;
  sustainability_score: number;
  price_range: string;
  concierge_note: string;
  days: DayData[];
  stops?: TripStop[];
  legs?: TransitLeg[];
}

export interface MobilityOption {
  company?: string;
  mode?: string;
  pros_cons?: string;
  why?: string;
}

export interface MobilitySection {
  comparison_tips?: string[];
  options?: MobilityOption[];
}

export interface MobilityData {
  flights?: MobilitySection | string;
  regional_trains_buses?: MobilitySection | string;
  car_rentals?: MobilitySection | string;
  airport_transfers?: MobilitySection | string;
  local_transport?: MobilitySection | string;
  route_optimization?: {
    strategy?: string;
    suggested_area_groupings?: string[];
    sample_day_route_stops?: string[];
    google_maps_directions_url?: string;
  };
}

export interface WeatherData {
  destination?: string;
  temperature_c?: {
    expected_low?: number;
    expected_high?: number;
    typical_range?: string;
    notes?: string;
  };
  conditions_summary?: string;
  best_times?: string[];
  activity_suggestions?: string[];
  packing?: string[];
}

export interface LocalExpertSection {
  title?: string;
  insights?: string[];
}

export interface LocalExpertData {
  summary?: string;
  contemporary_behaviors?: LocalExpertSection;
  unwritten_customs?: LocalExpertSection;
  folklore_heritage?: LocalExpertSection;
  guidebook_vs_reality?: LocalExpertSection;
  authenticity_signals?: LocalExpertSection;
  sensory_profile?: {
    title?: string;
    sounds?: string[];
    scents?: string[];
    colors?: string[];
  };
}

const interestsOptions = [
  { id: 'Wellness', icon: <Heart className="w-4 h-4" /> },
  { id: 'Gastronomy', icon: <Utensils className="w-4 h-4" /> },
  { id: 'Photography', icon: <Camera className="w-4 h-4" /> },
  { id: 'History', icon: <History className="w-4 h-4" /> },
  { id: 'Adventure', icon: <Activity className="w-4 h-4" /> },
  { id: 'Art', icon: <Sun className="w-4 h-4" /> },
  { id: 'Nature & Outdoors', icon: <Tree className="w-4 h-4" /> },
  { id: 'Nightlife', icon: <Moon className="w-4 h-4" /> },
  { id: 'Shopping', icon: <ShoppingBag className="w-4 h-4" /> },
  { id: 'Sports', icon: <Dumbbell className="w-4 h-4" /> },
  { id: 'Architecture', icon: <Landmark className="w-4 h-4" /> },
  { id: 'Music & Festivals', icon: <Music className="w-4 h-4" /> },
  { id: 'Wildlife', icon: <Bird className="h-4 w-4" /> },
  { id: 'Spirituality', icon: <Flower2 className="h-4 w-4" /> }
];

const budgetTiers = ["Essential", "Premier", "Elite", "Legendary"];

/** Quiet section card used inside the local guide modal. */
function BriefCard({ title, items, wide }: { title: string; items: string[]; wide?: boolean }) {
  return (
    <section className={`rounded-xl border border-line bg-paper p-5 ${wide ? 'md:col-span-2' : ''}`}>
      <h3 className="text-[14px] font-medium text-ink">{title}</h3>
      {items.length > 0 ? (
        <ul className="mt-3 space-y-2.5">
          {items.map((ins, idx) => (
            <li key={idx} className="flex items-start gap-2.5 text-[13px] leading-relaxed text-ink-soft">
              <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-ink-muted" />
              <span>{ins}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-3 text-[13px] text-ink-muted">No details available.</p>
      )}
    </section>
  );
}

/**
 * The quiet state under the planner: a live 3D globe that pins the destination
 * as soon as the typed place is in the local gazetteer.
 */
function PlannerEmptyState({ destination }: { destination: string }) {
  const theme = useTheme();
  const palette = useMemo(() => get3DPalette(theme), [theme]);
  const place = useMemo(() => lookupCoordinate(destination), [destination]);
  const points = useMemo(
    () => (place ? [{ id: 'destination', name: place.name, lat: place.lat, lng: place.lng }] : []),
    [place],
  );
  const focus = useMemo(
    () => (place ? { lat: place.lat, lng: place.lng, key: `${place.name}:${place.lat}:${place.lng}` } : null),
    [place],
  );

  return (
    <div className="mx-auto grid min-h-[46vh] max-w-wide items-center gap-8 px-4 py-10 sm:px-6 lg:grid-cols-[0.88fr_1.12fr] lg:gap-14">
      <div className="max-w-lg">
        <BrandMark className="mb-5 h-6 w-6 text-accent" />
        <p className="font-mono text-[12px] text-accent">3D world preview</p>
        <h2 className="mt-2 font-display text-[32px] leading-tight text-ink">
          Start with a destination
        </h2>
        <p className="mt-2 max-w-md text-[14px] leading-relaxed text-ink-soft">
          Fill in the trip form above and choose <span className="font-medium text-ink">Design itinerary</span>,
          or switch to <span className="font-medium text-ink">Ask</span> to research any place on earth.
        </p>
        <p className="mt-4 flex items-center gap-2 text-[13px] leading-relaxed text-ink-muted">
          <Globe className="h-4 w-4 shrink-0" />
          Type a place above and its pin appears on the globe.
        </p>
      </div>

      <div className="overflow-hidden rounded-2xl border border-line shadow-soft" style={{ backgroundColor: palette.stageBg }}>
        <div className="atlas-stage relative h-[290px] sm:h-[340px]">
          <ContourField className="text-[#f2e4cd]" opacity={0.09} />
          <div className="absolute inset-0">
            <AtlasGlobe
              points={points}
              selectedPointId={place ? 'destination' : null}
              focus={focus}
              autoRotate={!place}
              interactive
              compact
              ariaLabel={
                place
                  ? `3D globe with ${place.name} pinned`
                  : '3D globe preview. Type a destination to pin it.'
              }
            />
          </div>
        </div>
        <div
          className="relative flex items-center justify-between gap-3 border-t border-white/10 px-4 py-3 font-mono text-[10px] text-white/65"
          style={{ backgroundColor: palette.stageBg }}
        >
          <span>{place ? formatCoordinate(place.lat, place.lng) : 'Type a destination above to pin it'}</span>
          <span className="text-white/45">{place ? place.name : 'World view'}</span>
        </div>
      </div>
    </div>
  );
}

function App() {
  const [destination, setDestination] = useState('');
  const [origin, setOrigin] = useState('');
  const [duration, setDuration] = useState(3);
  const [budget, setBudget] = useState('Premier');
  const [selectedInterests, setSelectedInterests] = useState(['Wellness', 'Gastronomy']);
  const [travelDates, setTravelDates] = useState('');
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');
  const [groupSize, setGroupSize] = useState(2);
  const [groupType, setGroupType] = useState('Couple');
  const [dietaryRequirements, setDietaryRequirements] = useState<string[]>([]);
  const [accessibility, setAccessibility] = useState<string[]>([]);
  const [pace, setPace] = useState('Moderate');
  const [accommodationPreference, setAccommodationPreference] = useState('No preference');
  const [occasion, setOccasion] = useState('');
  const [languagePreference, setLanguagePreference] = useState('English only');
  const [riskTolerance, setRiskTolerance] = useState('Balanced');
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [isLoading, setIsLoading] = useState(false);
  const [itinerary, setItinerary] = useState<ItineraryData | null>(null);
  const [mobility, setMobility] = useState<MobilityData | null>(null);
  const [weather, setWeather] = useState<WeatherData | null>(null);
  const [localExpert, setLocalExpert] = useState<LocalExpertData | null>(null);
  const [isIntelligenceOpen, setIsIntelligenceOpen] = useState(false);
  const [activeTab, setActiveTab] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [expandedMobility, setExpandedMobility] = useState<string | null>(null);
  const navigate = useNavigate();
  const [viewMode, setViewMode] = useState<'itinerary' | 'ask'>('itinerary');

  // Multi-city planner: the primary destination uses `duration`; extra stops
  // carry their own day allocation. The backend adds inter-city transit legs.
  const [extraStops, setExtraStops] = useState<TripStop[]>([]);
  const tripStops = useMemo<TripStop[]>(() => {
    const stops: TripStop[] = [];
    if (destination.trim()) stops.push({ city: destination.trim(), days: duration });
    for (const stop of extraStops) {
      if (stop.city.trim()) stops.push({ city: stop.city.trim(), days: stop.days });
    }
    return stops;
  }, [destination, duration, extraStops]);
  const totalTripDays = useMemo(() => tripStops.reduce((sum, stop) => sum + stop.days, 0), [tripStops]);

  const addExtraStop = () => {
    setExtraStops((prev) => (prev.length >= 4 ? prev : [...prev, { city: '', days: 2 }]));
    if (fieldErrors.stops) setFieldErrors(prev => { const n = {...prev}; delete n.stops; return n; });
  };
  const updateExtraStop = (index: number, patch: Partial<TripStop>) => {
    setExtraStops((prev) => prev.map((stop, i) => (i === index ? { ...stop, ...patch } : stop)));
    if (fieldErrors.stops) setFieldErrors(prev => { const n = {...prev}; delete n.stops; return n; });
  };
  const removeExtraStop = (index: number) => {
    setExtraStops((prev) => prev.filter((_, i) => i !== index));
  };

  // Guided planner: three short steps instead of one dense wall of inputs.
  const [step, setStep] = useState(0);
  const [stepError, setStepError] = useState<string | null>(null);
  const [plannerOpen, setPlannerOpen] = useState(true);
  const STEP_COUNT = 3;
  const STEP_FIELDS: string[][] = [
    ['destination', 'stops', 'groupType', 'groupSize', 'duration'],
    ['interests', 'pace', 'budget', 'dietaryRequirements'],
    ['riskTolerance', 'accommodationPreference', 'languagePreference', 'occasion', 'accessibility'],
  ];
  const STEP_LABELS = ['The journey', 'Your style', 'Finishing touches'];

  /** Go to a step only if every earlier step is already valid. */
  const goToStep = (target: number) => {
    const clamped = Math.max(0, Math.min(STEP_COUNT - 1, target));
    if (clamped <= step) {
      setStep(clamped);
      setStepError(null);
      return;
    }
    const errors = validateFields();
    for (let i = step; i < clamped; i++) {
      const blocking = STEP_FIELDS[i].filter((f) => errors[f]);
      if (blocking.length) {
        setStep(i);
        setStepError(errors[blocking[0]]);
        return;
      }
    }
    setStep(clamped);
    setStepError(null);
  };

  const nextStep = () => {
    const errors = validateFields();
    const blocking = STEP_FIELDS[step].filter((f) => errors[f]);
    if (blocking.length) {
      setStepError(errors[blocking[0]]);
      return;
    }
    setStepError(null);
    setStep((s) => Math.min(STEP_COUNT - 1, s + 1));
  };

  // Account state (shared store backed by the HTTP-only session cookie)
  const { user } = useAuth();
  const [searchParams] = useSearchParams();
  const savedTripIdParam = searchParams.get('trip');
  const destParam = searchParams.get('dest');
  const viewParam = searchParams.get('view');
  const [savedTripId, setSavedTripId] = useState<number | null>(null);
  const [savedTripTitle, setSavedTripTitle] = useState('');
  const [savedTripBusy, setSavedTripBusy] = useState(false);

  // Keep the planner/results view in sync with browser Back/Forward navigation
  // when moving from the planner page to the generated itinerary page.
  useEffect(() => {
    if (viewParam === 'itinerary') {
      if (itinerary || isLoading) setPlannerOpen(false);
    } else if (!savedTripIdParam && !isLoading && !itinerary) {
      setPlannerOpen(true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [viewParam, savedTripIdParam]);

  // Landing-page destination cards deep-link here with ?dest=Kyoto — pre-fill the
  // planner so the visitor lands mid-brief instead of on an empty form.
  useEffect(() => {
    if (!destParam) return;
    setDestination(destParam);
    setViewMode('itinerary');
  }, [destParam]);

  // Restore the session on mount. Never blocks the page: /app stays usable
  // signed out, the cookie just decides whether trips get archived.
  useEffect(() => {
    refreshAuth();
  }, []);

  // Reopen a trip chosen on the dashboard: the stored agent_outputs map is fed
  // through the same parsers as a live generation.
  useEffect(() => {
    if (!savedTripIdParam) return;
    const id = Number(savedTripIdParam);
    if (!Number.isInteger(id) || id <= 0 || id === savedTripId) return;
    let cancelled = false;
    (async () => {
      setSavedTripBusy(true);
      setError(null);
      try {
        const stored = await fetchSavedItinerary(id);
        if (cancelled) return;
        const parsed = parseStoredPlan(stored.itinerary_data);
        if (!parsed.itinerary) {
          setError('This saved trip has no itinerary data to display.');
        } else {
          setItinerary(parsed.itinerary);
          setMobility(parsed.mobility);
          setWeather(parsed.weather);
          setLocalExpert(parsed.localExpert as LocalExpertData | null);
        }
        setDestination(stored.destination || '');
        setExtraStops([]);
        setOrigin(stored.origin || '');
        if (stored.duration) setDuration(stored.duration);
        if (stored.budget) setBudget(stored.budget);
        if (Array.isArray(stored.interests) && stored.interests.length) setSelectedInterests(stored.interests);
        if (stored.travel_dates) setTravelDates(stored.travel_dates);
        if (stored.group_size) setGroupSize(stored.group_size);
        if (stored.group_type) setGroupType(stored.group_type);
        if (stored.pace) setPace(stored.pace);
        if (stored.accommodation_preference) setAccommodationPreference(stored.accommodation_preference);
        if (stored.occasion) setOccasion(stored.occasion);
        if (Array.isArray(stored.dietary_requirements)) setDietaryRequirements(stored.dietary_requirements);
        if (Array.isArray(stored.accessibility)) setAccessibility(stored.accessibility);
        setSavedTripTitle(stored.title || stored.destination || 'Saved trip');
        setSavedTripId(id);
        setActiveTab(0);
        setViewMode('itinerary');
        setPlannerOpen(false);
      } catch (err) {
        if (!cancelled) setError(apiError(err));
      } finally {
        if (!cancelled) setSavedTripBusy(false);
      }
    })();
    return () => { cancelled = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [savedTripIdParam]);

  const toggleInterest = (id: string) => {
    setSelectedInterests(prev =>
      prev.includes(id) ? prev.filter(i => i !== id) : [...prev, id]
    );
    if (fieldErrors.interests) setFieldErrors(prev => { const n = {...prev}; delete n.interests; return n; });
  };

  const toggleDietary = (id: string) => {
    setDietaryRequirements(prev =>
      prev.includes(id) ? prev.filter(i => i !== id) : [...prev, id]
    );
    if (fieldErrors.dietaryRequirements) setFieldErrors(prev => { const n = {...prev}; delete n.dietaryRequirements; return n; });
  };

  const toggleAccessibility = (id: string) => {
    setAccessibility(prev =>
      prev.includes(id) ? prev.filter(i => i !== id) : [...prev, id]
    );
    if (fieldErrors.accessibility) setFieldErrors(prev => { const n = {...prev}; delete n.accessibility; return n; });
  };

  const VALID_INTERESTS = [
    'Wellness', 'Gastronomy', 'Photography', 'History', 'Adventure', 'Art',
    'Nature & Outdoors', 'Nightlife', 'Shopping', 'Sports', 'Architecture',
    'Music & Festivals', 'Wildlife', 'Spirituality'
  ];
  const VALID_PACES = ['Relaxed', 'Moderate', 'Active', 'Intense'];
  const VALID_GROUP_TYPES = ['Solo', 'Couple', 'Family', 'Friends', 'Business'];
  const VALID_BUDGETS = ['Essential', 'Premier', 'Elite', 'Legendary'];
  const VALID_RISK_TOLERANCES = ['Conservative', 'Balanced', 'Adventurous'];
  const VALID_OCCASIONS = ['', 'Honeymoon', 'Birthday', 'Anniversary', 'Graduation', 'Proposal', 'Retirement', 'Festival/Celebration'];
  const VALID_ACCOMMODATION = ['No preference', 'Hotel', 'Hostel', 'Airbnb/Vacation Rental', 'Boutique/Heritage Stay', 'Camping/Glamping', 'Luxury Resort'];
  const VALID_LANGUAGE = ['English only', 'Basic local phrases', 'Conversational local', 'Fluent local'];
  const VALID_DIETARY = ['Vegetarian', 'Vegan', 'Halal', 'Kosher', 'Gluten-free', 'Nut allergy', 'Lactose intolerant', 'No restrictions'];
  const VALID_ACCESSIBILITY = ['Wheelchair', 'Limited mobility', 'Stroller-friendly', 'Visual support', 'Hearing support', 'None'];

  // Returns the collected errors (empty object when the form is valid) so the
  // wizard can jump back to the step that needs attention.
  const validateFields = (): Record<string, string> => {
    const errors: Record<string, string> = {};

    if (!destination || !destination.trim()) {
      errors.destination = 'Destination is required.';
    }
    if (!VALID_PACES.includes(pace)) {
      errors.pace = 'Please select a valid pace.';
    }
    if (!VALID_GROUP_TYPES.includes(groupType)) {
      errors.groupType = 'Please select a valid group type.';
    }
    if (duration < 1 || duration > 14) {
      errors.duration = 'Duration must be between 1 and 14 days.';
    }
    if (extraStops.some((stop) => !stop.city.trim() || stop.days < 1 || stop.days > 14)) {
      errors.stops = 'Each added city needs a name and between 1 and 14 days.';
    }
    if (extraStops.filter((stop) => stop.city.trim()).length > 4) {
      errors.stops = 'A trip can have up to 5 city stops.';
    }
    if (tripStops.length > 1 && totalTripDays > 21) {
      errors.duration = 'A multi-city trip can be up to 21 days in total.';
    }
    if (groupSize < 1 || groupSize > 12) {
      errors.groupSize = 'Group size must be between 1 and 12.';
    }
    if (selectedInterests.length === 0) {
      errors.interests = 'Select at least one interest.';
    }
    const invalidInterests = selectedInterests.filter(i => !VALID_INTERESTS.includes(i));
    if (invalidInterests.length > 0) {
      errors.interests = `Invalid interests: ${invalidInterests.join(', ')}`;
    }
    if (!VALID_BUDGETS.includes(budget)) {
      errors.budget = 'Please select a valid budget tier.';
    }
    if (!VALID_RISK_TOLERANCES.includes(riskTolerance)) {
      errors.riskTolerance = 'Please select a valid exploration style.';
    }
    if (occasion && !VALID_OCCASIONS.includes(occasion)) {
      errors.occasion = 'Please select a valid occasion.';
    }
    if (!VALID_ACCOMMODATION.includes(accommodationPreference)) {
      errors.accommodationPreference = 'Please select a valid accommodation option.';
    }
    if (!VALID_LANGUAGE.includes(languagePreference)) {
      errors.languagePreference = 'Please select a valid language preference.';
    }
    const invalidDietary = dietaryRequirements.filter(d => !VALID_DIETARY.includes(d));
    if (invalidDietary.length > 0) {
      errors.dietaryRequirements = `Invalid dietary options: ${invalidDietary.join(', ')}`;
    }
    const invalidAccessibility = accessibility.filter(a => !VALID_ACCESSIBILITY.includes(a));
    if (invalidAccessibility.length > 0) {
      errors.accessibility = `Invalid accessibility options: ${invalidAccessibility.join(', ')}`;
    }

    setFieldErrors(errors);
    return errors;
  };

  const fieldErrorClass = (field: string) => fieldErrors[field]
    ? 'border-negative focus:border-negative'
    : '';

  const handleGenerate = async () => {
    const errors = validateFields();
    if (Object.keys(errors).length > 0) {
      // Send the user to the first step that still has a problem.
      const firstBad = STEP_FIELDS.findIndex((fields) => fields.some((f) => errors[f]));
      if (firstBad >= 0) {
        setStep(firstBad);
        const field = STEP_FIELDS[firstBad].find((f) => errors[f]);
        setStepError(field ? errors[field] : null);
      }
      return;
    }
    setStepError(null);

    setIsLoading(true);
    setError(null);
    setFieldErrors({});
    setItinerary(null);
    setPlannerOpen(false);
    if (!savedTripIdParam) {
      navigate('/app?view=itinerary');
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });

    const effectiveDuration = tripStops.length > 1 ? totalTripDays : duration;
    const effectiveTitle = tripStops.length > 1
      ? tripStops.map((stop) => stop.city).join(' → ')
      : destination ? `Trip to ${destination}` : '';

    try {
      let data: Record<string, unknown> | null = null;

      try {
        const response = await axios.post(`${API_BASE_URL}/api/generate-itinerary`, {
          origin,
          destination,
          duration: effectiveDuration,
          stops: tripStops,
          budget,
          interests: selectedInterests,
          travel_dates: travelDates,
          group_size: groupSize,
          group_type: groupType,
          dietary_requirements: dietaryRequirements,
          accessibility: accessibility,
          pace: pace,
          accommodation_preference: accommodationPreference,
          occasion: occasion,
          language_preference: languagePreference,
          risk_tolerance: riskTolerance,
          title: effectiveTitle
        }, { timeout: 180000, withCredentials: true });

        data = response.data;
        console.log('[DEBUG] Full API response keys:', Object.keys(data ?? {}));
      } catch (networkErr) {
        console.warn('[WARN] Backend itinerary call failed, falling back to web research:', (networkErr as { message?: string })?.message ?? networkErr);
        data = {
          itinerary_planner: await webSearchFallback(destination, duration, selectedInterests, budget, travelDates, pace, groupSize, groupType),
          weather_analyst: null,
          transport_mobility: null,
          local_expert: null,
        };
      }

      const parsedItinerary = parseAgentField<ItineraryData>(data?.itinerary_planner);
      const hasValidDays = Boolean(
        parsedItinerary &&
        typeof parsedItinerary === 'object' &&
        Array.isArray(parsedItinerary.days) &&
        parsedItinerary.days.length > 0
      );

      // The backend can return partial agent_outputs (weather/transport/local)
      // without `itinerary_planner` when the planner agent times out or errors.
      // Preserve any real specialist outputs we got and assemble the day plan
      // via the fallback instead of silently bouncing back to the input form.
      const finalItinerary = hasValidDays
        ? parsedItinerary
        : await webSearchFallback(
            destination,
            effectiveDuration,
            selectedInterests,
            budget,
            travelDates,
            pace,
            groupSize,
            groupType,
          );

      setItinerary(finalItinerary);
      setMobility(parseAgentField<MobilityData>(data?.transport_mobility));
      setWeather(parseAgentField<WeatherData>(data?.weather_analyst));
      setLocalExpert(parseAgentField<LocalExpertData>(data?.local_expert));

      setActiveTab(0);
      setPlannerOpen(false); // results take the stage; brief stays one click away
      window.scrollTo({ top: 0, behavior: 'smooth' });
    } catch (err) {
      console.error(err);
      setPlannerOpen(true);
      const apiErr = err as { response?: { data?: { detail?: string } }; code?: string };
      const detail = apiErr.response?.data?.detail || '';
      if (detail.includes('capacity') || detail.includes('rate limit') || detail.includes('overloaded')) {
        setError("Travel planning is temporarily busy. Please try again in a moment.");
      } else if (detail) {
        setError(detail);
      } else if (apiErr.code === 'ECONNREFUSED' || apiErr.code === 'ERR_NETWORK') {
        setError("Cannot reach the server. Please check your connection and try again.");
      } else {
        setError("Something went wrong while planning your trip. Please try again.");
      }
      return;
    } finally {
      setIsLoading(false);
    }
  };

  // Format an ISO yyyy-mm-dd pick into a readable, timezone-safe string
  const fmtTravelDate = (v: string) => {
    const [y, m, d] = v.split('-').map(Number);
    if (!y || !m || !d) return v;
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    return `${months[m - 1]} ${d}, ${y}`;
  };

  // Calendar picks compose the travelDates string the backend already expects
  const handleDatePick = (which: 'start' | 'end', value: string) => {
    const s = which === 'start' ? value : startDate;
    const e = which === 'end' ? value : endDate;
    if (which === 'start') setStartDate(value);
    else setEndDate(value);
    if (!s && !e) setTravelDates('');
    else if (s && e) setTravelDates(`${fmtTravelDate(s)} → ${fmtTravelDate(e)}`);
    else setTravelDates(fmtTravelDate(s || e));
  };

  // Live route plot for the Mobility Strategy panel: prefer the backend's
  // route_optimization output; otherwise build directions from the visible day's
  // activity places. Needs >= 2 distinct stops to form a routable path.
  const livePlot = useMemo(() => {
    const route = mobility?.route_optimization;
    let stops = (route?.sample_day_route_stops || []).filter((s): s is string => typeof s === 'string' && s.trim().length > 0);
    let url = (route?.google_maps_directions_url || '').trim();
    let source: 'backend' | 'itinerary' = 'backend';

    if (stops.length === 0 && itinerary?.days?.[activeTab]?.activities?.length) {
      stops = itinerary.days[activeTab].activities
        .map(a => {
          const place = a.place_name || (a.map_query && !/\b(in|at)\b/i.test(a.map_query) ? a.map_query : '') || a.location;
          if (!place) return '';
          return place.includes(',') ? place : `${place}, ${destination}`;
        })
        .filter(Boolean);
      stops = Array.from(new Set(stops.map(s => s.toLowerCase()))).map(l => stops[stops.findIndex(s => s.toLowerCase() === l)]);
      url = '';
      source = 'itinerary';
    }

    if (stops.length < 2) return null;
    if (!url) {
      const [originStop, destStop, ...midStops] = stops;
      url = `https://www.google.com/maps/dir/?api=1&origin=${encodeURIComponent(originStop)}&destination=${encodeURIComponent(destStop)}` +
        (midStops.length ? `&waypoints=${encodeURIComponent(midStops.join('|'))}` : '');
    }
    return { stops, url, source };
  }, [mobility, itinerary, activeTab, destination]);

  const activeDay = itinerary?.days?.[activeTab];
  const activeDayCity = activeDay?.city?.trim() || destination;

  const handleReset = () => {
    setItinerary(null);
    setSavedTripTitle('');
    setSavedTripId(null);
    setMobility(null);
    setWeather(null);
    setLocalExpert(null);
    setDestination('');
    setExtraStops([]);
    setOrigin('');
    setDuration(3);
    setBudget('Premier');
    setSelectedInterests(['Wellness', 'Gastronomy']);
    setTravelDates('');
    setStartDate('');
    setEndDate('');
    setGroupSize(2);
    setGroupType('Couple');
    setDietaryRequirements([]);
    setAccessibility([]);
    setPace('Moderate');
    setAccommodationPreference('No preference');
    setOccasion('');
    setLanguagePreference('English only');
    setRiskTolerance('Balanced');
    setError(null);
    setFieldErrors({});
    setExpandedMobility(null);
    setStep(0);
    setStepError(null);
    setPlannerOpen(true);
  };

  const handleResetAndSwitch = (mode: 'itinerary' | 'ask') => {
    if (mode === 'itinerary') {
      handleReset();
    }
    setViewMode(mode);
  };

  const handleExportPDF = () => {
    if (!itinerary) return;
    generateItineraryPDF(itinerary, weather, mobility, destination);
  };

  const handleExportICS = () => {
    if (!itinerary) return;
    generateItineraryICS(itinerary, destination, travelDates);
  };

  return (
    <div className="main-gradient min-h-screen text-ink">
      {/* ===== Header ===== */}
      <header className="sticky top-0 z-30 border-b border-line bg-paper/95 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-wide items-center justify-between gap-4 px-4 sm:px-6">
          <button
            type="button"
            onClick={() => navigate('/')}
            title="Back to home"
            className="flex items-center gap-2 text-left"
          >
            <BrandMark className="h-4 w-4 text-accent" />
            <span className="text-[15px] font-semibold tracking-[-0.01em] text-ink">XPLORA</span>
          </button>

          <div className="flex shrink-0 items-center gap-1.5 sm:gap-2">
            <Link
              to="/radar"
              className="hidden h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-raised hover:text-ink lg:flex"
            >
              <CalendarRange className="h-4 w-4" />
              Radar
            </Link>
            <Link
              to="/phrases"
              className="hidden h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-raised hover:text-ink lg:flex"
            >
              <Languages className="h-4 w-4" />
              Phrasebook
            </Link>
            <ThemeToggle className="h-8 w-8" />
            {user ? (
              <>
                <Link
                  to="/dashboard"
                  className="hidden h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-raised hover:text-ink md:flex"
                >
                  <LayoutDashboard className="h-4 w-4" />
                  My trips
                </Link>
                <button
                  onClick={() => navigate('/dashboard')}
                  title={user.email}
                  className="hidden max-w-[120px] truncate text-[13px] text-ink-muted transition-colors hover:text-ink sm:block"
                >
                  {(user.display_name || user.email).split(' ')[0]}
                </button>
                <button
                  onClick={async () => { await signOut(); handleReset(); }}
                  className="hidden h-8 items-center rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-raised hover:text-ink sm:flex"
                >
                  Sign out
                </button>
              </>
            ) : (
              <button
                onClick={() => navigate('/login')}
                className="flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-[13px] text-ink-soft transition-colors duration-150 hover:bg-raised hover:text-ink"
              >
                <LogIn className="h-4 w-4" />
                Sign in
              </button>
            )}

            <div className="flex items-center gap-0.5 rounded-lg border border-line bg-surface p-0.5">
              <button
                onClick={() => handleResetAndSwitch('itinerary')}
                className={`flex h-7 items-center gap-1.5 rounded-md px-2.5 text-[13px] font-medium transition-colors duration-150 ${
                  viewMode === 'itinerary' ? 'bg-raised text-ink' : 'text-ink-muted hover:text-ink'
                }`}
              >
                <BrandMark className="h-3 w-3" />
                Itinerary
              </button>
              <button
                onClick={() => handleResetAndSwitch('ask')}
                className={`flex h-7 items-center gap-1.5 rounded-md px-2.5 text-[13px] font-medium transition-colors duration-150 ${
                  viewMode === 'ask' ? 'bg-raised text-ink' : 'text-ink-muted hover:text-ink'
                }`}
              >
                <Search className="h-3 w-3" />
                Ask
              </button>
            </div>
          </div>
        </div>
      </header>

      {/* Saved-trip / unsaved-session context */}
      {viewMode === 'itinerary' && (savedTripBusy || savedTripTitle || (!user && !!itinerary)) && (
        <div className="mx-auto max-w-wide px-4 pt-4 sm:px-6">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-line bg-surface px-4 py-2.5 text-[13px]">
            {savedTripBusy ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin text-ink-muted" />
                <span className="text-ink-soft">Loading your saved trip</span>
              </>
            ) : savedTripTitle ? (
              <>
                <LayoutDashboard className="h-4 w-4 shrink-0 text-ink-muted" />
                <span className="truncate text-ink-soft">
                  Saved trip · <span className="font-medium text-ink">{savedTripTitle}</span>
                </span>
                <button
                  onClick={() => { handleReset(); navigate('/app'); }}
                  className="ml-auto text-[13px] font-medium text-accent transition-colors hover:text-accent-hover"
                >
                  Plan a new trip
                </button>
              </>
            ) : (
              <>
                <Info className="h-4 w-4 shrink-0 text-ink-muted" />
                <span className="text-ink-soft">This trip is not saved to an account yet.</span>
                <Link
                  to="/signup"
                  className="font-medium text-accent transition-colors hover:text-accent-hover"
                >
                  Sign up to keep it
                </Link>
                <Link
                  to="/login"
                  className="text-ink-soft transition-colors hover:text-ink"
                >
                  Sign in
                </Link>
              </>
            )}
          </div>
        </div>
      )}

      {/* ===== Collapsed trip brief ===== */}
      {viewMode === 'itinerary' && (itinerary || isLoading) && !plannerOpen && (
        <section className="mx-auto max-w-wide px-4 pt-5 sm:px-6" aria-label="Trip brief">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-xl border border-line bg-surface px-4 py-3 sm:px-5">
            <span className="flex min-w-0 items-center gap-2">
              <MapPin className="h-4 w-4 shrink-0 text-accent" aria-hidden="true" />
              <span className="truncate text-[14px] font-medium text-ink">{destination.trim() || 'Trip brief'}</span>
            </span>
            <span className="hidden text-[13px] text-ink-muted sm:block">
              {tripStops.length > 1 ? totalTripDays : duration} {(tripStops.length > 1 ? totalTripDays : duration) === 1 ? 'day' : 'days'} · {groupSize} {groupSize === 1 ? 'traveller' : 'travellers'} · {pace} · {budget}
            </span>
            <div className="ml-auto flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setPlannerOpen(true);
                  setStep(0);
                  setStepError(null);
                  navigate('/app');
                  window.scrollTo({ top: 0, behavior: 'smooth' });
                }}
                className="btn-secondary h-8 px-3 text-[13px] font-medium"
              >
                Edit brief
              </button>
              <button
                type="button"
                onClick={handleGenerate}
                disabled={isLoading}
                className="btn-secondary flex h-8 items-center gap-1.5 px-3 text-[13px] font-medium disabled:opacity-50"
              >
                {isLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCcw className="h-4 w-4" />}
                Regenerate
              </button>
            </div>
          </div>
        </section>
      )}

      {/* ===== Trip planner ===== */}
      {viewMode === 'itinerary' && !isLoading && (!itinerary || plannerOpen) && (
        <section className="mx-auto max-w-wide px-4 pt-5 sm:px-6" aria-label="Trip planner">
          <div className="flat-card overflow-hidden">
            <div className="border-b border-line px-5 pt-5 sm:px-7">
              <div className="mb-4 flex items-baseline justify-between gap-4">
                <p className="text-[13px] text-ink-muted">
                  Step {step + 1} of {STEP_COUNT}
                </p>
                <button
                  type="button"
                  onClick={handleReset}
                  className="text-[13px] text-ink-muted transition-colors hover:text-ink"
                >
                  Reset
                </button>
              </div>

              <ol className="flex gap-2.5" aria-label="Planner progress">
                {STEP_LABELS.map((label, i) => {
                  const state = i === step ? 'current' : i < step ? 'done' : 'todo';
                  return (
                    <li key={label} className="min-w-0 flex-1">
                      <button
                        type="button"
                        onClick={() => goToStep(i)}
                        aria-current={state === 'current' ? 'step' : undefined}
                        aria-label={`Step ${i + 1}: ${label}`}
                        className="group w-full pb-3 text-left"
                      >
                        <span
                          className={`block h-0.5 w-full rounded-full transition-colors duration-150 ${
                            state === 'current'
                              ? 'bg-accent'
                              : state === 'done'
                                ? 'bg-accent/45'
                                : 'bg-line group-hover:bg-line-strong'
                          }`}
                        />
                        <span
                          className={`mt-2 hidden truncate text-[13px] transition-colors duration-150 sm:block ${
                            state === 'current'
                              ? 'font-medium text-ink'
                              : state === 'done'
                                ? 'text-ink-soft group-hover:text-ink'
                                : 'text-ink-muted group-hover:text-ink-soft'
                          }`}
                        >
                          {label}
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ol>
            </div>

            <div className="px-5 py-6 sm:px-7 sm:py-7">
              {stepError && (
                <div
                  role="alert"
                  className="mb-6 flex items-start gap-2.5 rounded-lg border border-negative/25 bg-negative/[0.05] px-4 py-3 text-[13px] text-negative"
                >
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{stepError}</span>
                </div>
              )}

              {/* ---------- Step 1 · The journey ---------- */}
              {step === 0 && (
                <div className="space-y-6">
                  <div>
                    <h2 className="font-display text-[28px] leading-tight text-ink">
                      Where are you headed?
                    </h2>
                    <p className="mt-1.5 text-[14px] text-ink-soft">
                      A city, a region or a whole country — the agents fill in the details.
                    </p>
                  </div>

                  <div className="grid gap-4 sm:grid-cols-2">
                    <div>
                      <label htmlFor="planner-destination" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                        Destination
                      </label>
                      <div className="relative">
                        <Search aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
                        <input
                          id="planner-destination"
                          type="text"
                          value={destination}
                          onChange={(e) => {
                            setDestination(e.target.value);
                            if (fieldErrors.destination) setFieldErrors(prev => { const n = {...prev}; delete n.destination; return n; });
                          }}
                          placeholder="e.g. Kyoto, Japan"
                          aria-invalid={!!fieldErrors.destination}
                          aria-describedby={fieldErrors.destination ? 'err-destination' : undefined}
                          className={`field h-11 w-full pl-9 pr-3 text-[14px] font-medium outline-none ${fieldErrorClass('destination')}`}
                        />
                      </div>
                      {fieldErrors.destination && (
                        <p id="err-destination" className="mt-1.5 flex items-center gap-1.5 text-[12px] text-negative">
                          <AlertCircle className="h-3.5 w-3.5 shrink-0" /> {fieldErrors.destination}
                        </p>
                      )}
                    </div>

                    <div>
                      <label htmlFor="planner-origin" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                        Leaving from <span className="font-normal text-ink-muted">(optional)</span>
                      </label>
                      <div className="relative">
                        <MapPin aria-hidden="true" className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-ink-muted" />
                        <input
                          id="planner-origin"
                          type="text"
                          value={origin}
                          onChange={(e) => setOrigin(e.target.value)}
                          placeholder="e.g. New Delhi (DEL)"
                          className="field h-11 w-full pl-9 pr-3 text-[14px] outline-none"
                        />
                      </div>
                    </div>
                  </div>

                  <div className="rounded-xl border border-line bg-paper p-4">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div>
                        <p className="text-[13px] font-medium text-ink-soft">Multi-city route</p>
                        <p className="mt-0.5 text-[12px] text-ink-muted">
                          Add more cities and days for each. Inter-city transit legs and local currencies are added for you.
                        </p>
                      </div>
                      <button
                        type="button"
                        onClick={addExtraStop}
                        disabled={extraStops.length >= 4}
                        className="btn-secondary inline-flex h-8 shrink-0 items-center gap-1.5 px-3 text-[12px] font-medium disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        <Plus className="h-3.5 w-3.5" /> Add city
                      </button>
                    </div>
                    {extraStops.length > 0 && (
                      <div className="mt-3 space-y-2">
                        {extraStops.map((stop, index) => (
                          <div key={index} className="flex items-center gap-2">
                            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-line-strong font-mono text-[11px] text-ink-muted">
                              {index + 2}
                            </span>
                            <input
                              type="text"
                              value={stop.city}
                              onChange={(e) => updateExtraStop(index, { city: e.target.value })}
                              placeholder="e.g. Porto"
                              aria-label={`Stop ${index + 2} city`}
                              className="field h-10 min-w-0 flex-1 px-3 text-[14px] outline-none"
                            />
                            <label className="flex items-center gap-1.5 text-[12px] text-ink-muted">
                              <input
                                type="number"
                                min={1}
                                max={14}
                                value={stop.days}
                                onChange={(e) => updateExtraStop(index, { days: Math.max(1, Math.min(14, parseInt(e.target.value) || 1)) })}
                                aria-label={`Days in stop ${index + 2}`}
                                className="field h-10 w-16 px-2 text-center text-[14px] outline-none"
                              />
                              <span>days</span>
                            </label>
                            <button
                              type="button"
                              onClick={() => removeExtraStop(index)}
                              aria-label={`Remove stop ${index + 2}`}
                              className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center"
                            >
                              <X className="h-4 w-4" />
                            </button>
                          </div>
                        ))}
                        <p className="text-[12px] text-ink-muted">
                          {tripStops.map((stop) => `${stop.city} (${stop.days}d)`).join(' → ')}
                          {tripStops.length > 1 ? ` · ${totalTripDays} days in total` : ''}
                        </p>
                      </div>
                    )}
                    {fieldErrors.stops && (
                      <p className="mt-2 flex items-center gap-1.5 text-[12px] text-negative">
                        <AlertCircle className="h-3.5 w-3.5 shrink-0" /> {fieldErrors.stops}
                      </p>
                    )}
                  </div>

                  <div className="grid gap-6 sm:grid-cols-2">
                    <div>
                      <div className="mb-2 flex items-baseline justify-between">
                        <label htmlFor="planner-duration" className="text-[13px] font-medium text-ink-soft">
                          How many days?
                        </label>
                        <span className="tnum text-[13px] font-medium text-ink">
                          {duration} {duration === 1 ? 'day' : 'days'}
                        </span>
                      </div>
                      <input
                        id="planner-duration"
                        type="range"
                        min="1"
                        max="14"
                        value={duration}
                        onChange={(e) => {
                          setDuration(parseInt(e.target.value));
                          if (fieldErrors.duration) setFieldErrors(prev => { const n = {...prev}; delete n.duration; return n; });
                        }}
                        aria-valuetext={`${duration} days`}
                        className="w-full cursor-pointer"
                      />
                      <div className="mt-1.5 flex justify-between text-[12px] text-ink-muted">
                        <span>1 day</span>
                        <span>2 weeks</span>
                      </div>
                    </div>

                    <div>
                      <div className="mb-2 flex items-baseline justify-between">
                        <label htmlFor="planner-group-size" className="text-[13px] font-medium text-ink-soft">
                          Travellers
                        </label>
                        <span className="tnum text-[13px] font-medium text-ink">{groupSize}</span>
                      </div>
                      <input
                        id="planner-group-size"
                        type="range"
                        min="1"
                        max="12"
                        value={groupSize}
                        onChange={(e) => {
                          setGroupSize(parseInt(e.target.value));
                          if (fieldErrors.groupSize) setFieldErrors(prev => { const n = {...prev}; delete n.groupSize; return n; });
                        }}
                        aria-valuetext={`${groupSize} travellers`}
                        className="w-full cursor-pointer"
                      />
                      <div className="mt-1.5 flex justify-between text-[12px] text-ink-muted">
                        <span>Just me</span>
                        <span>12 people</span>
                      </div>
                    </div>
                  </div>

                  <fieldset>
                    <legend className="mb-2 block text-[13px] font-medium text-ink-soft">Travelling as</legend>
                    <div className="flex flex-wrap gap-2">
                      {VALID_GROUP_TYPES.map((type) => (
                        <button
                          key={type}
                          type="button"
                          aria-pressed={groupType === type}
                          onClick={() => {
                            setGroupType(type);
                            if (fieldErrors.groupType) setFieldErrors(prev => { const n = {...prev}; delete n.groupType; return n; });
                          }}
                          className={`choice rounded-lg px-3.5 py-2 text-[13px] font-medium ${groupType === type ? 'choice-on' : ''}`}
                        >
                          {type}
                        </button>
                      ))}
                    </div>
                  </fieldset>

                  <div>
                    <label htmlFor="planner-dates" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                      When? <span className="font-normal text-ink-muted">(optional)</span>
                    </label>
                    <input
                      id="planner-dates"
                      type="text"
                      value={travelDates}
                      onChange={(e) => setTravelDates(e.target.value)}
                      placeholder="e.g. Spring 2026, or pick exact dates"
                      className="field h-11 w-full px-3.5 text-[14px] outline-none"
                    />
                    <div className="mt-2 grid grid-cols-2 gap-2">
                      <label className="block">
                        <span className="mb-1 block text-[12px] text-ink-muted">From</span>
                        <input
                          type="date"
                          value={startDate}
                          max={endDate || undefined}
                          onChange={(e) => handleDatePick('start', e.target.value)}
                          aria-label="Start date of travel"
                          className="field w-full px-3 py-2 text-[13px] text-ink outline-none"
                        />
                      </label>
                      <label className="block">
                        <span className="mb-1 block text-[12px] text-ink-muted">To</span>
                        <input
                          type="date"
                          value={endDate}
                          min={startDate || undefined}
                          onChange={(e) => handleDatePick('end', e.target.value)}
                          aria-label="End date of travel"
                          className="field w-full px-3 py-2 text-[13px] text-ink outline-none"
                        />
                      </label>
                    </div>
                  </div>
                </div>
              )}

              {/* ---------- Step 2 · Your style ---------- */}
              {step === 1 && (
                <div className="space-y-7">
                  <div>
                    <h2 className="font-display text-[28px] leading-tight text-ink">
                      What should the trip feel like?
                    </h2>
                    <p className="mt-1.5 text-[14px] text-ink-soft">
                      Pick what matters. These choices shape the places, the pacing and the price.
                    </p>
                  </div>

                  <fieldset>
                    <legend className="mb-2 text-[13px] font-medium text-ink-soft">
                      Interests <span className="font-normal text-ink-muted">— choose at least one</span>
                    </legend>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
                      {interestsOptions.map((item) => {
                        const on = selectedInterests.includes(item.id);
                        return (
                          <button
                            key={item.id}
                            type="button"
                            aria-pressed={on}
                            onClick={() => toggleInterest(item.id)}
                            className={`choice flex items-center gap-2 rounded-lg px-3 py-2.5 text-left text-[13px] font-medium ${on ? 'choice-on' : ''}`}
                          >
                            <span className={on ? 'text-accent' : 'text-ink-muted'}>{item.icon}</span>
                            <span className="truncate">{item.id}</span>
                          </button>
                        );
                      })}
                    </div>
                  </fieldset>

                  <fieldset>
                    <legend className="mb-2 text-[13px] font-medium text-ink-soft">Pace</legend>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {[
                        { id: 'Relaxed', Icon: Moon, hint: 'Slow mornings' },
                        { id: 'Moderate', Icon: Footprints, hint: 'A steady rhythm' },
                        { id: 'Active', Icon: Compass, hint: 'Full days out' },
                        { id: 'Intense', Icon: Flame, hint: 'Every hour counts' },
                      ].map((p) => {
                        const on = pace === p.id;
                        return (
                          <button
                            key={p.id}
                            type="button"
                            aria-pressed={on}
                            onClick={() => {
                              setPace(p.id);
                              if (fieldErrors.pace) setFieldErrors(prev => { const n = {...prev}; delete n.pace; return n; });
                            }}
                            className={`choice flex flex-col items-start gap-1 rounded-lg px-3 py-2.5 text-left ${on ? 'choice-on' : ''}`}
                          >
                            <span className="flex items-center gap-1.5">
                              <p.Icon className={`h-4 w-4 ${on ? 'text-accent' : 'text-ink-muted'}`} />
                              <span className={`text-[13px] font-medium ${on ? 'text-ink' : 'text-ink-soft'}`}>{p.id}</span>
                            </span>
                            <span className="text-[12px] text-ink-muted">{p.hint}</span>
                          </button>
                        );
                      })}
                    </div>
                  </fieldset>

                  <fieldset>
                    <legend className="mb-2 text-[13px] font-medium text-ink-soft">Budget tier</legend>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      {budgetTiers.map((tier) => {
                        const on = budget === tier;
                        return (
                          <button
                            key={tier}
                            type="button"
                            aria-pressed={on}
                            onClick={() => {
                              setBudget(tier);
                              if (fieldErrors.budget) setFieldErrors(prev => { const n = {...prev}; delete n.budget; return n; });
                            }}
                            className={`choice rounded-lg px-3 py-2.5 text-[13px] font-medium ${on ? 'choice-on' : ''}`}
                          >
                            {tier}
                          </button>
                        );
                      })}
                    </div>
                  </fieldset>

                  <fieldset>
                    <legend className="mb-2 text-[13px] font-medium text-ink-soft">
                      Food needs <span className="font-normal text-ink-muted">(optional)</span>
                    </legend>
                    <div className="flex flex-wrap gap-2">
                      {VALID_DIETARY.map((item) => {
                        const on = dietaryRequirements.includes(item);
                        return (
                          <button
                            key={item}
                            type="button"
                            aria-pressed={on}
                            onClick={() => toggleDietary(item)}
                            className={`choice rounded-lg px-3 py-1.5 text-[13px] font-medium ${on ? 'choice-on' : ''}`}
                          >
                            {item}
                          </button>
                        );
                      })}
                    </div>
                  </fieldset>
                </div>
              )}

              {/* ---------- Step 3 · Finishing touches ---------- */}
              {step === 2 && (
                <div className="space-y-7">
                  <div>
                    <h2 className="font-display text-[28px] leading-tight text-ink">
                      Anything else we should know?
                    </h2>
                    <p className="mt-1.5 text-[14px] text-ink-soft">
                      All optional — skip ahead if you are happy with the defaults.
                    </p>
                  </div>

                  <fieldset>
                    <legend className="mb-2 text-[13px] font-medium text-ink-soft">Exploration style</legend>
                    <div className="grid gap-2 sm:grid-cols-3">
                      {[
                        { id: 'Conservative', icon: <Shield aria-hidden="true" className="h-4 w-4" />, label: 'Familiar', desc: 'Well-trodden, safe zones' },
                        { id: 'Balanced', icon: <Globe aria-hidden="true" className="h-4 w-4" />, label: 'Balanced', desc: 'A mix of both' },
                        { id: 'Adventurous', icon: <Compass aria-hidden="true" className="h-4 w-4" />, label: 'Off-path', desc: 'The roads less taken' },
                      ].map((r) => {
                        const on = riskTolerance === r.id;
                        return (
                          <button
                            key={r.id}
                            type="button"
                            aria-pressed={on}
                            onClick={() => setRiskTolerance(r.id)}
                            className={`choice flex items-start gap-2.5 rounded-lg px-3.5 py-3 text-left ${on ? 'choice-on' : ''}`}
                          >
                            <span className={`mt-0.5 ${on ? 'text-accent' : 'text-ink-muted'}`}>{r.icon}</span>
                            <span className="min-w-0">
                              <span className={`block text-[13px] font-medium ${on ? 'text-ink' : 'text-ink-soft'}`}>{r.label}</span>
                              <span className="block text-[12px] text-ink-muted">{r.desc}</span>
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </fieldset>

                  <div className="grid gap-4 sm:grid-cols-3">
                    <div>
                      <label htmlFor="planner-accommodation" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                        Stay preference
                      </label>
                      <select
                        id="planner-accommodation"
                        value={accommodationPreference}
                        onChange={(e) => setAccommodationPreference(e.target.value)}
                        className="field h-11 w-full cursor-pointer pl-3 text-[13px] outline-none"
                      >
                        {VALID_ACCOMMODATION.map((opt) => (
                          <option key={opt} value={opt}>{opt}</option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label htmlFor="planner-occasion" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                        Occasion
                      </label>
                      <select
                        id="planner-occasion"
                        value={occasion}
                        onChange={(e) => setOccasion(e.target.value)}
                        className="field h-11 w-full cursor-pointer pl-3 text-[13px] outline-none"
                      >
                        {VALID_OCCASIONS.map((opt) => (
                          <option key={opt} value={opt}>{opt || 'None'}</option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label htmlFor="planner-language" className="mb-1.5 block text-[13px] font-medium text-ink-soft">
                        Language
                      </label>
                      <select
                        id="planner-language"
                        value={languagePreference}
                        onChange={(e) => setLanguagePreference(e.target.value)}
                        className="field h-11 w-full cursor-pointer pl-3 text-[13px] outline-none"
                      >
                        {VALID_LANGUAGE.map((opt) => (
                          <option key={opt} value={opt}>{opt}</option>
                        ))}
                      </select>
                    </div>
                  </div>

                  <fieldset>
                    <legend className="mb-2 text-[13px] font-medium text-ink-soft">
                      Accessibility <span className="font-normal text-ink-muted">(optional)</span>
                    </legend>
                    <div className="flex flex-wrap gap-2">
                      {VALID_ACCESSIBILITY.map((item) => {
                        const on = accessibility.includes(item);
                        return (
                          <button
                            key={item}
                            type="button"
                            aria-pressed={on}
                            onClick={() => toggleAccessibility(item)}
                            className={`choice rounded-lg px-3 py-1.5 text-[13px] font-medium ${on ? 'choice-on' : ''}`}
                          >
                            {item}
                          </button>
                        );
                      })}
                    </div>
                  </fieldset>

                  <div className="panel p-4">
                    <p className="mb-3 text-[13px] font-medium text-ink">Your brief</p>
                    <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-[13px] sm:grid-cols-4">
                      {[
                        ['Destination', destination.trim() || '—'],
                        ['Length', `${duration} ${duration === 1 ? 'day' : 'days'}`],
                        ['Travellers', `${groupSize} · ${groupType}`],
                        ['Pace', pace],
                        ['Budget', budget],
                        ['Dates', travelDates.trim() || 'Flexible'],
                        ['Stay', accommodationPreference],
                        ['Interests', selectedInterests.length ? `${selectedInterests.length} selected` : '—'],
                      ].map(([k, v]) => (
                        <div key={k} className="min-w-0">
                          <dt className="text-[12px] text-ink-muted">{k}</dt>
                          <dd className="mt-0.5 truncate font-medium text-ink" title={String(v)}>{v}</dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                </div>
              )}
            </div>

            <div className="flex flex-col-reverse gap-3 border-t border-line px-5 py-4 sm:flex-row sm:items-center sm:px-7">
              <button
                type="button"
                onClick={() => goToStep(step - 1)}
                disabled={step === 0}
                className="btn-secondary flex h-10 items-center justify-center gap-1.5 px-4 text-[13px] font-medium disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ArrowRight className="h-4 w-4 rotate-180" />
                Back
              </button>

              <div className="ml-auto flex w-full gap-2 sm:w-auto">
                {step < STEP_COUNT - 1 ? (
                  <button
                    type="button"
                    onClick={nextStep}
                    className="btn-accent flex h-10 flex-1 items-center justify-center gap-2 px-5 text-[13px] font-medium sm:flex-none"
                  >
                    Continue
                    <ArrowRight className="h-4 w-4" />
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={handleGenerate}
                    disabled={isLoading}
                    className="btn-accent flex h-10 flex-1 items-center justify-center gap-2 px-5 text-[13px] font-medium disabled:cursor-not-allowed disabled:opacity-50 sm:flex-none"
                  >
                    {isLoading ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" />
                        Designing your trip
                      </>
                    ) : (
                      <>
                        <Compass className="h-4 w-4" />
                        Design itinerary
                      </>
                    )}
                  </button>
                )}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* ===== Main content ===== */}
      <main className="relative mx-auto w-full max-w-wide scroll-smooth px-4 pb-20 sm:px-6">
        {viewMode === 'ask' ? (
          <AskPlace />
        ) : !itinerary && !isLoading ? (
          <PlannerEmptyState destination={destination} />
        ) : isLoading ? (
          <div className="content-enter flex min-h-[68vh] flex-col items-center justify-center gap-5 py-20">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-line bg-surface shadow-soft">
              <Loader2 className="h-6 w-6 animate-spin text-accent" />
            </div>
            <div className="space-y-1.5 text-center">
              <p className="font-mono text-[11px] uppercase tracking-[0.06em] text-accent">
                Generating your itinerary
              </p>
              <h2 className="font-display text-[32px] leading-tight text-ink">
                Building your trip to {destination || 'your destination'}
              </h2>
              <p className="mx-auto max-w-md text-[14px] text-ink-muted">
                Six specialist agents are researching routes, weather, budget and local insight.
              </p>
            </div>
          </div>
        ) : itinerary ? (
          <div className="content-enter py-7">
            <div className="mx-auto grid grid-cols-1 gap-10 xl:grid-cols-4 xl:gap-12">
              {/* Main column */}
              <div className="space-y-10 xl:col-span-3">
                {/* Itinerary header */}
                <div className="border-b border-line pb-9">
                  <h2 className="font-display text-[clamp(2.1rem,4.6vw,3.25rem)] leading-[1.06] text-ink">
                    {itinerary.trip_title}
                  </h2>
                  <p className="mt-4 max-w-3xl text-[16px] leading-relaxed text-ink-soft">
                    {itinerary.overview}
                  </p>

                  <dl className="mt-6 flex flex-wrap gap-x-8 gap-y-4">
                    <div>
                      <dt className="text-[12px] text-ink-muted">Sustainability</dt>
                      <dd className="mt-0.5 flex items-center gap-1.5 text-[14px] font-medium text-ink">
                        <Tree className="h-4 w-4 text-ink-muted" />
                        <span className="tnum">{itinerary.sustainability_score}%</span>
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[12px] text-ink-muted">Budget class</dt>
                      <dd className="mt-0.5 flex items-center gap-1.5 text-[14px] font-medium text-ink">
                        <Wallet className="h-4 w-4 text-ink-muted" />
                        {itinerary.price_range}
                      </dd>
                    </div>
                    <div>
                      <dt className="text-[12px] text-ink-muted">Duration</dt>
                      <dd className="mt-0.5 flex items-center gap-1.5 text-[14px] font-medium text-ink">
                        <Calendar className="h-4 w-4 text-ink-muted" />
                        {itinerary.days?.length} days
                      </dd>
                    </div>
                  </dl>

                  <div className="mt-6 flex flex-wrap gap-2.5">
                    <button onClick={handleExportPDF} className="btn-secondary flex h-9 items-center gap-2 px-3.5 text-[13px] font-medium">
                      <Download className="h-4 w-4" /> Export PDF
                    </button>
                    <button onClick={handleExportICS} className="btn-secondary flex h-9 items-center gap-2 px-3.5 text-[13px] font-medium">
                      <Calendar className="h-4 w-4" /> Add to calendar
                    </button>
                  </div>
                </div>

                <SmartPackTracker
                  key={destination || 'destination'}
                  weather={weather}
                  destination={destination}
                  budget={budget}
                  duration={duration}
                  groupSize={groupSize}
                  pace={pace}
                  interests={selectedInterests}
                />

                {itinerary.legs && itinerary.legs.length > 0 && (
                  <TripLegsGlobe
                    stops={
                      itinerary.stops && itinerary.stops.length > 0
                        ? itinerary.stops
                        : [{ city: destination, days: itinerary.days?.length ?? duration }]
                    }
                    legs={itinerary.legs}
                  />
                )}

                <ItineraryRouteMap
                  activities={itinerary.days?.[activeTab]?.activities || []}
                  destination={activeDayCity}
                  dayLabel={`Day ${itinerary.days?.[activeTab]?.day_number ?? activeTab + 1}`}
                />

                <TripRating destination={destination} origin={origin} tripTitle={itinerary.trip_title} />

                {/* Concierge note */}
                <section className="flat-card p-6 sm:p-8" aria-label="Concierge note">
                  <h3 className="text-[13px] font-medium text-ink-muted">Concierge note</h3>
                  <blockquote className="mt-3 font-display text-[21px] leading-[1.45] text-ink sm:text-[24px]">
                    “{itinerary.concierge_note}”
                  </blockquote>
                </section>

                {/* Day selection & flow */}
                <div className="space-y-8">
                  <div className="no-scrollbar sticky top-14 z-10 -mx-4 flex gap-2 overflow-x-auto border-b border-line bg-paper px-4 py-3">
                    {itinerary.days?.map((day, idx) => (
                      <button
                        key={idx}
                        onClick={() => setActiveTab(idx)}
                        aria-pressed={activeTab === idx}
                        className={`min-w-[80px] flex-1 rounded-lg border px-3 py-2 text-[13px] font-medium ${
                          activeTab === idx
                            ? 'choice-on choice'
                            : 'choice'
                        }`}
                      >
                        Day {day.day_number}
                      </button>
                    ))}
                  </div>

                  <div className="space-y-8">
                    <div className="border-b border-line pb-6">
                      <h3 className="font-display text-[clamp(1.7rem,3.4vw,2.35rem)] leading-tight text-ink">
                        {itinerary.days[activeTab]?.theme}
                      </h3>
                      <p className="mt-1.5 text-[14px] text-ink-muted">{itinerary.days[activeTab]?.day_name}</p>
                      {itinerary.days[activeTab]?.city && (
                        <p className="mt-2 inline-flex items-center gap-1.5 rounded-full border border-line bg-paper px-2.5 py-1 text-[12px] text-ink-soft">
                          <MapPin className="h-3 w-3 text-accent" />
                          {itinerary.days[activeTab]?.city}
                          <span className="font-mono text-[10px] text-ink-muted">
                            {getCurrencyForDestination(itinerary.days[activeTab]?.city || '')[1]}
                          </span>
                        </p>
                      )}
                    </div>

                    <div className="relative space-y-9">
                      <div className="absolute bottom-4 left-[13px] top-4 w-px bg-line-strong" aria-hidden="true" />

                      {itinerary.days[activeTab]?.activities.map((act, idx) => (
                        <div key={idx} className="relative flex gap-5 sm:gap-7">
                          <div className="flex shrink-0 flex-col items-center">
                            <div className="relative z-10 flex h-7 w-7 items-center justify-center rounded-full border border-line-strong bg-surface">
                              <span className="h-1.5 w-1.5 rounded-full bg-accent" />
                            </div>
                            <div className="mt-2 whitespace-nowrap font-mono text-[12px] text-ink-muted">{act.time}</div>
                          </div>

                          <div className="min-w-0 flex-1 space-y-3.5">
                            <div className="space-y-2">
                              <div className="flex flex-wrap items-start gap-2.5">
                                <h4 className="text-[20px] font-medium leading-snug text-ink sm:text-[22px]">
                                  {act.title}
                                </h4>
                                <span className="mt-0.5 whitespace-nowrap rounded-md border border-line bg-raised px-2 py-0.5 text-[12px] text-ink-soft">
                                  {act.tag}
                                </span>
                              </div>
                              {(act.place_name || act.location) && (
                                <div className="inline-flex items-center gap-1.5 text-[14px] font-medium text-ink-soft">
                                  <MapPin className="h-3.5 w-3.5 shrink-0 text-accent" />
                                  {act.place_name || act.location}
                                </div>
                              )}
                              {act.location && act.location !== act.place_name && (
                                <div className="text-[12px] text-ink-muted">{act.location}</div>
                              )}
                            </div>

                            <p className="max-w-2xl text-[15px] leading-relaxed text-ink-soft">
                              {act.description}
                            </p>

                            <div className="flex flex-wrap gap-2">
                              <a
                                href={`https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(act.place_name ? `${act.place_name}, ${activeDayCity}` : (act.map_query || act.location))}`}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="btn-secondary flex h-8 items-center gap-1.5 px-3 text-[13px] font-medium"
                              >
                                <Navigation className="h-3.5 w-3.5 text-ink-muted" />
                                Navigate
                              </a>
                            </div>

                            <PlaceEnrichment
                              query={act.place_name ? `${act.place_name}, ${activeDayCity}` : (act.map_query || act.title || act.location)}
                              offset={activeTab * 3 + idx}
                            />

                            {act.transport_to_next && (
                              <div className="panel p-4">
                                <div className="flex flex-col justify-between gap-4 md:flex-row md:items-center">
                                  <div className="flex items-center gap-3">
                                    <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line text-ink-muted">
                                      {act.transport_to_next.mode.toLowerCase().includes('walk')
                                        ? <Navigation className="h-4 w-4" />
                                        : act.transport_to_next.mode.toLowerCase().includes('train')
                                          ? <Train className="h-4 w-4" />
                                          : <Bus className="h-4 w-4" />}
                                    </span>
                                    <div>
                                      <div className="text-[12px] text-ink-muted">Transfer</div>
                                      <div className="flex items-center gap-1.5 text-[14px] font-medium text-ink">
                                        {act.transport_to_next.mode}
                                        <ArrowRight className="h-3.5 w-3.5 text-ink-muted" />
                                      </div>
                                    </div>
                                  </div>
                                  <div className="flex gap-8 md:gap-10">
                                    <div>
                                      <div className="text-[12px] text-ink-muted">Duration</div>
                                      <div className="mt-0.5 flex items-center gap-1.5 text-[13px] font-medium text-ink">
                                        <Clock className="h-3.5 w-3.5 text-ink-muted" />
                                        {act.transport_to_next.duration}
                                      </div>
                                    </div>
                                    <div>
                                      <div className="text-[12px] text-ink-muted">Cost</div>
                                      <div className="mt-0.5 flex items-center gap-1.5 text-[13px] font-medium text-ink">
                                        <Wallet className="h-3.5 w-3.5 text-ink-muted" />
                                        {act.transport_to_next.cost}
                                      </div>
                                    </div>
                                  </div>
                                </div>
                                <p className="mt-3 border-t border-line-soft pt-3 text-[13px] leading-relaxed text-ink-soft">
                                  {act.transport_to_next.instructions}
                                </p>
                              </div>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              {/* Sidebar */}
              <aside className="space-y-5 xl:col-span-1">
                {/* Climate */}
                <section className="flat-card p-5" aria-labelledby="climate-title">
                  <h3 id="climate-title" className="flex items-center gap-2 text-[14px] font-medium text-ink">
                    <Sun className="h-4 w-4 text-ink-muted" />
                    Climate outlook
                  </h3>
                  {weather ? (
                    <div className="mt-4 space-y-4">
                      <div className="flex items-end gap-3">
                        <div className="font-display text-[42px] leading-none text-ink">
                          {weather.temperature_c?.expected_high != null
                            ? `${Math.round(weather.temperature_c.expected_high)}°`
                            : '—'}
                        </div>
                        <div className="pb-1 text-[12px] leading-snug text-ink-muted">
                          Peak temp<br />expected
                        </div>
                      </div>

                      {weather.temperature_c?.expected_low != null && weather.temperature_c?.expected_high != null && (
                        <div className="flex items-center gap-2 rounded-lg border border-line bg-paper px-3 py-2">
                          <Thermometer className="h-3.5 w-3.5 text-ink-muted" />
                          <span className="tnum text-[12px] text-ink-soft">
                            {Math.round(weather.temperature_c.expected_low)}° – {Math.round(weather.temperature_c.expected_high)}°
                          </span>
                          {weather.temperature_c.typical_range && (
                            <span className="ml-auto text-[12px] text-ink-muted">{weather.temperature_c.typical_range}</span>
                          )}
                        </div>
                      )}

                      {(weather.conditions_summary || weather.temperature_c?.notes) && (
                        <p className="text-[13px] leading-relaxed text-ink-soft">
                          {weather.conditions_summary}
                          {weather.conditions_summary && weather.temperature_c?.notes ? ' ' : ''}
                          {weather.temperature_c?.notes}
                        </p>
                      )}

                      {weather.best_times && weather.best_times.length > 0 && (
                        <div>
                          <p className="mb-1.5 text-[12px] text-ink-muted">Best times</p>
                          <div className="flex flex-wrap gap-1.5">
                            {weather.best_times.map((t: string, i: number) => (
                              <span key={i} className="rounded-md border border-line bg-raised px-2 py-0.5 text-[12px] text-ink-soft">{t}</span>
                            ))}
                          </div>
                        </div>
                      )}

                      {weather.activity_suggestions && weather.activity_suggestions.length > 0 && (
                        <div>
                          <p className="mb-1.5 text-[12px] text-ink-muted">Activities</p>
                          <div className="flex flex-wrap gap-1.5">
                            {weather.activity_suggestions.map((a: string, i: number) => (
                              <span key={i} className="rounded-md border border-line bg-raised px-2 py-0.5 text-[12px] text-ink-soft">{a}</span>
                            ))}
                          </div>
                        </div>
                      )}

                      {weather.packing && weather.packing.length > 0 && (
                        <div>
                          <p className="mb-1.5 text-[12px] text-ink-muted">Packing tips</p>
                          <ul className="space-y-1.5">
                            {weather.packing.map((p: string, i: number) => (
                              <li key={i} className="flex items-start gap-2 text-[13px] leading-relaxed text-ink-soft">
                                <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-ink-muted" />
                                <span>{p}</span>
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  ) : (
                    <p className="mt-3 text-[13px] leading-relaxed text-ink-muted">
                      Weather insight is not available for this trip.
                    </p>
                  )}
                </section>

                {/* Local guide */}
                <section className="flat-card p-5" aria-labelledby="local-title">
                  <h3 id="local-title" className="flex items-center gap-2 text-[14px] font-medium text-ink">
                    <BookOpen className="h-4 w-4 text-ink-muted" />
                    Local guide
                  </h3>
                  <p className="mt-3 text-[13px] leading-relaxed text-ink-soft">
                    {localExpert ? (
                      typeof localExpert === 'string'
                        ? (String(localExpert).length > 300 ? String(localExpert).substring(0, 300) + '…' : localExpert)
                        : (localExpert.summary ? (localExpert.summary.length > 300 ? localExpert.summary.substring(0, 300) + '…' : localExpert.summary) : 'Open the full guide for customs, heritage and local rhythm.')
                    ) : (
                      'Customs, heritage and everyday rhythm for this destination are not available for this trip.'
                    )}
                  </p>
                  <button
                    onClick={() => setIsIntelligenceOpen(true)}
                    className="btn-secondary mt-4 flex h-9 w-full items-center justify-center gap-1.5 text-[13px] font-medium"
                  >
                    Read the full guide
                    <ChevronRight className="h-4 w-4 text-ink-muted" />
                  </button>
                </section>

                {/* Mobility */}
                <section className="flat-card overflow-hidden" aria-labelledby="mobility-title">
                  <div className="p-5 pb-3">
                    <h3 id="mobility-title" className="flex items-center gap-2 text-[14px] font-medium text-ink">
                      <Navigation className="h-4 w-4 text-ink-muted" />
                      Getting around
                    </h3>
                  </div>

                  <div>
                    {[
                      { id: 'flights', label: 'Flights', icon: <Plane className="h-4 w-4" />, data: mobility?.flights },
                      { id: 'trains', label: 'Trains & buses', icon: <Train className="h-4 w-4" />, data: mobility?.regional_trains_buses },
                      { id: 'cars', label: 'Car hire', icon: <Car className="h-4 w-4" />, data: mobility?.car_rentals },
                      { id: 'airport', label: 'Airport transfers', icon: <ShieldCheck className="h-4 w-4" />, data: mobility?.airport_transfers },
                      { id: 'local', label: 'Local transport', icon: <Bus className="h-4 w-4" />, data: mobility?.local_transport },
                    ].map((item) => (
                      <div key={item.id} className="border-t border-line-soft">
                        <button
                          onClick={() => setExpandedMobility(expandedMobility === item.id ? null : item.id)}
                          aria-expanded={expandedMobility === item.id}
                          className="flex w-full items-center justify-between px-5 py-3 text-left transition-colors duration-150 hover:bg-raised/60"
                        >
                          <span className="flex items-center gap-3">
                            <span className={expandedMobility === item.id ? 'text-accent' : 'text-ink-muted'}>{item.icon}</span>
                            <span className={`text-[13px] ${expandedMobility === item.id ? 'font-medium text-ink' : 'text-ink-soft'}`}>
                              {item.label}
                            </span>
                          </span>
                          <ChevronRight className={`h-4 w-4 text-ink-muted transition-transform duration-150 ${expandedMobility === item.id ? 'rotate-90' : ''}`} />
                        </button>
                        {expandedMobility === item.id && (
                          <div className="space-y-3 px-5 pb-4 text-[13px] leading-relaxed text-ink-soft">
                            {item.data ? (
                              typeof item.data === 'string' ? (
                                <p>{item.data}</p>
                              ) : (
                                <div className="space-y-3">
                                  {item.data.comparison_tips && (
                                    <div>
                                      <p className="mb-1.5 text-[12px] text-ink-muted">Comparison tips</p>
                                      <ul className="space-y-1.5">
                                        {item.data.comparison_tips.map((t: string, i: number) => (
                                          <li key={i} className="flex items-start gap-2">
                                            <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-ink-muted" />
                                            <span>{t}</span>
                                          </li>
                                        ))}
                                      </ul>
                                    </div>
                                  )}
                                  {item.data.options && (
                                    <div>
                                      <p className="mb-1.5 text-[12px] text-ink-muted">Options</p>
                                      <div className="space-y-2">
                                        {item.data.options.slice(0, 3).map((o: MobilityOption, i: number) => (
                                          <div key={i} className="rounded-lg border border-line bg-paper p-3">
                                            <div className="text-[13px] font-medium text-ink">{o.company || o.mode}</div>
                                            <div className="mt-0.5 text-[12px] leading-relaxed text-ink-soft">{o.pros_cons || o.why || 'No additional details'}</div>
                                          </div>
                                        ))}
                                      </div>
                                    </div>
                                  )}
                                  {!item.data.comparison_tips && !item.data.options && (
                                    <p className="text-ink-muted">No details available.</p>
                                  )}
                                </div>
                              )
                            ) : (
                              <div className="flex items-center gap-2 text-ink-muted">
                                <Info className="h-3.5 w-3.5" />
                                <span>Not available for this trip</span>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>

                  <div className="space-y-3 border-t border-line p-5">
                    <div className="rounded-lg border border-line bg-paper p-3.5">
                      <p className="mb-1.5 text-[12px] text-ink-muted">Route strategy</p>
                      <p className="text-[13px] leading-relaxed text-ink-soft">
                        {mobility?.route_optimization?.strategy || 'Groupings are calculated to keep transit between stops short.'}
                      </p>
                    </div>

                    {livePlot && (
                      <div className="rounded-lg border border-line bg-paper p-3.5">
                        <p className="mb-2 text-[12px] text-ink-muted">
                          Route stops{livePlot.source === 'itinerary' ? ` · Day ${itinerary?.days[activeTab]?.day_number ?? activeTab + 1}` : ''}
                        </p>
                        <ol className="space-y-1.5">
                          {livePlot.stops.map((stop, i) => (
                            <li key={i} className="flex items-start gap-2 text-[13px] text-ink-soft">
                              <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-line-strong font-mono text-[11px] text-ink-muted">
                                {i + 1}
                              </span>
                              <span className="leading-relaxed">{stop}</span>
                            </li>
                          ))}
                        </ol>
                      </div>
                    )}

                    <button
                      onClick={() => {
                        if (livePlot && /^https?:\/\//i.test(livePlot.url)) {
                          window.open(livePlot.url, '_blank', 'noopener,noreferrer');
                        }
                      }}
                      disabled={!livePlot}
                      title={livePlot ? 'Open the route in Google Maps' : 'No route data available yet'}
                      className="btn-secondary flex h-9 w-full items-center justify-center gap-2 text-[13px] font-medium disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      <Navigation className="h-3.5 w-3.5 text-ink-muted" />
                      Open route in Maps
                    </button>
                  </div>
                </section>
              </aside>
            </div>
          </div>
        ) : null}

        {/* Local guide modal */}
        {isIntelligenceOpen && (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-ink/45 p-4 backdrop-blur-sm"
            onClick={() => setIsIntelligenceOpen(false)}
          >
            <div
              role="dialog"
              aria-modal="true"
              aria-labelledby="guide-title"
              onClick={(e) => e.stopPropagation()}
              className="flat-card flex max-h-[85vh] w-full max-w-3xl flex-col gap-6 overflow-y-auto p-6 text-left shadow-float sm:p-9"
            >
              <div className="flex items-start justify-between gap-4">
                <div>
                  <p className="text-[13px] text-ink-muted">Local guide</p>
                  <h2 id="guide-title" className="mt-1 font-display text-[30px] leading-tight text-ink">
                    {destination || 'Destination'}
                  </h2>
                </div>
                <button
                  onClick={() => setIsIntelligenceOpen(false)}
                  aria-label="Close local guide"
                  className="btn-secondary flex h-9 w-9 shrink-0 items-center justify-center"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              {localExpert?.summary && (
                <p className="border-l-2 border-accent/50 pl-4 text-[14px] leading-relaxed text-ink-soft">
                  {localExpert.summary}
                </p>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <BriefCard
                  title={localExpert?.contemporary_behaviors?.title || 'Contemporary behaviours'}
                  items={localExpert?.contemporary_behaviors?.insights || []}
                />
                <BriefCard
                  title={localExpert?.unwritten_customs?.title || 'Unwritten customs'}
                  items={localExpert?.unwritten_customs?.insights || []}
                />
                <BriefCard
                  title={localExpert?.folklore_heritage?.title || 'Folklore & hidden heritage'}
                  items={localExpert?.folklore_heritage?.insights || []}
                />
                <BriefCard
                  title={localExpert?.guidebook_vs_reality?.title || 'Guidebook vs. reality'}
                  items={localExpert?.guidebook_vs_reality?.insights || []}
                />
                <BriefCard
                  title={localExpert?.authenticity_signals?.title || 'Authenticity signals'}
                  items={localExpert?.authenticity_signals?.insights || []}
                  wide
                />

                <section className="rounded-xl border border-line bg-paper p-5 md:col-span-2">
                  <h3 className="text-[14px] font-medium text-ink">
                    {localExpert?.sensory_profile?.title || 'Sensory profile'}
                  </h3>
                  <div className="mt-4 grid grid-cols-1 gap-5 md:grid-cols-3">
                    <div>
                      <p className="mb-2 text-[12px] text-ink-muted">Sounds</p>
                      <ul className="space-y-1.5">
                        {(localExpert?.sensory_profile?.sounds || []).map((snd: string, idx: number) => (
                          <li key={idx} className="text-[13px] leading-relaxed text-ink-soft">{snd}</li>
                        ))}
                        {(localExpert?.sensory_profile?.sounds || []).length === 0 && (
                          <li className="text-[13px] text-ink-muted">No details available.</li>
                        )}
                      </ul>
                    </div>
                    <div>
                      <p className="mb-2 text-[12px] text-ink-muted">Scents</p>
                      <ul className="space-y-1.5">
                        {(localExpert?.sensory_profile?.scents || []).map((sct: string, idx: number) => (
                          <li key={idx} className="text-[13px] leading-relaxed text-ink-soft">{sct}</li>
                        ))}
                        {(localExpert?.sensory_profile?.scents || []).length === 0 && (
                          <li className="text-[13px] text-ink-muted">No details available.</li>
                        )}
                      </ul>
                    </div>
                    <div>
                      <p className="mb-2 text-[12px] text-ink-muted">Colours</p>
                      <div className="flex flex-wrap gap-2">
                        {(localExpert?.sensory_profile?.colors || []).map((clr: string, idx: number) => {
                          const hexMatch = clr.match(/#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})/);
                          const colorHex = hexMatch ? hexMatch[0] : undefined;
                          return (
                            <span key={idx} className="inline-flex items-center gap-2 rounded-lg border border-line bg-surface px-2.5 py-1.5 text-[12px] text-ink-soft">
                              <span
                                className="h-3 w-3 rounded-sm border border-line-strong"
                                style={{ backgroundColor: colorHex }}
                              />
                              {clr}
                            </span>
                          );
                        })}
                        {(localExpert?.sensory_profile?.colors || []).length === 0 && (
                          <span className="text-[13px] text-ink-muted">No details available.</span>
                        )}
                      </div>
                    </div>
                  </div>
                </section>
              </div>
            </div>
          </div>
        )}

        {/* Error toast */}
        {error && (
          <div
            role="alert"
            className="fixed bottom-6 left-1/2 z-50 flex w-[calc(100%-2rem)] max-w-md -translate-x-1/2 items-start gap-3 rounded-xl border border-negative/30 bg-surface p-4 shadow-float"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-negative" />
            <p className="flex-1 text-[13px] leading-relaxed text-ink">{error}</p>
            <button
              onClick={() => setError(null)}
              aria-label="Dismiss error"
              className="-m-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg text-ink-muted transition-colors hover:bg-raised hover:text-ink"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
