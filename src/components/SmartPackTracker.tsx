import { useEffect, useMemo, useState } from 'react';
import { Luggage, Receipt, Sun, Thermometer } from 'lucide-react';
import type { WeatherData } from '../App';
import {
  BUDGET_TIERS,
  COST_CATEGORY_LABELS,
  COST_TIERS,
  formatLocalNumber,
  formatPriceRange,
  getCurrencyForDestination,
  getExchangeMultiplier,
  isBudgetTier,
} from '../utils/currency';
import type { BudgetTier, CostCategory } from '../utils/currency';
import { buildPackList } from '../utils/pack';
import type { PackCategory, PackItem } from '../utils/pack';

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

interface SmartPackTrackerProps {
  weather: WeatherData | null;
  destination: string;
  budget: string;
  duration: number;
  groupSize: number;
  pace: string;
  interests: string[];
}

const PACK_CATEGORY_ORDER: PackCategory[] = ['Essentials', 'Clothing', 'Tech/Health', 'Docs'];

// ---------------------------------------------------------------------------
// localStorage helpers (all guarded so the component stays safe offline / SSR)
// ---------------------------------------------------------------------------

function safeGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeSet(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* storage unavailable — feature still works in-memory */
  }
}

function readStringArray(key: string): string[] {
  try {
    const raw = safeGet(key);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((v): v is string => typeof v === 'string') : [];
  } catch {
    return [];
  }
}

function destinationKey(destination: string, prefix: string): string {
  return `${prefix}${(destination || 'destination').trim().toLowerCase() || 'destination'}`;
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export default function SmartPackTracker({
  weather,
  destination,
  budget,
  duration,
  groupSize,
  pace,
  interests,
}: SmartPackTrackerProps) {
  // ---- FX / budget numbers ------------------------------------------------
  const [symbol, code, name] = useMemo(() => getCurrencyForDestination(destination), [destination]);
  const multiplier = useMemo(() => getExchangeMultiplier(code), [code]);
  const tier = useMemo<BudgetTier>(() => (isBudgetTier(budget) ? budget : 'Premier'), [budget]);
  const tierBounds = BUDGET_TIERS[tier];
  const costTiers = COST_TIERS[tier];

  const totalHigh = Math.round(tierBounds[1] * duration * multiplier);
  const perDayLow = Math.round(tierBounds[0] * multiplier);
  const perDayHigh = Math.round(tierBounds[1] * multiplier);

  const fmt = (n: number) => `${symbol}${formatLocalNumber(n)}`;
  const priceRange = useMemo(
    () => formatPriceRange(destination, budget, duration),
    [destination, budget, duration],
  );

  // ---- Derived pack list (LLM packing + weather/interest rules) -----------
  const typicalRange = weather?.temperature_c?.typical_range || '—';

  const packItems = useMemo<PackItem[]>(
    () => buildPackList(weather, { pace, interests }),
    [weather, pace, interests],
  );

  // ---- Pack checklist state (persisted per destination) --------------------
  // The parent renders this component with `key={destination}`, so this state is
  // re-initialized from localStorage whenever the destination changes.
  const packKey = useMemo(() => destinationKey(destination, 'xplora-pack-'), [destination]);
  const [checked, setChecked] = useState<string[]>(() => {
    const saved = readStringArray(packKey);
    return packItems.filter((item) => saved.includes(item.id)).map((item) => item.id);
  });

  useEffect(() => {
    safeSet(packKey, JSON.stringify(checked));
  }, [checked, packKey]);

  const toggleItem = (id: string) => {
    setChecked((prev) => (prev.includes(id) ? prev.filter((c) => c !== id) : [...prev, id]));
  };

  const packedCount = packItems.filter((item) => checked.includes(item.id)).length;
  const packedPct = packItems.length > 0 ? Math.round((packedCount / packItems.length) * 100) : 0;

  // ---- Spent tracker state (persisted per destination) ---------------------
  const spentKey = useMemo(() => destinationKey(destination, 'xplora-spent-'), [destination]);
  const [spentText, setSpentText] = useState<string>(() => safeGet(spentKey) ?? '');

  useEffect(() => {
    safeSet(spentKey, spentText);
  }, [spentText, spentKey]);

  const spentNum = Number(spentText);
  const spent = Number.isFinite(spentNum) && spentNum > 0 ? spentNum : 0;
  const remaining = totalHigh - spent;
  const spentPct = totalHigh > 0 ? Math.min(100, Math.round((spent / totalHigh) * 100)) : 0;
  const statusLabel = remaining >= 0 ? 'On track' : 'Over budget';

  // ---- Grouped categories for rendering ------------------------------------
  const grouped = useMemo(() => {
    const groups = new Map<PackCategory, PackItem[]>();
    for (const item of packItems) {
      const list = groups.get(item.category) ?? [];
      list.push(item);
      groups.set(item.category, list);
    }
    return groups;
  }, [packItems]);

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
      {/* ============================== SMART PACK ============================== */}
      <section className="flat-card flex flex-col p-6" aria-labelledby="pack-title">
        <div className="mb-4 flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line text-ink-muted">
              <Luggage className="h-4 w-4" />
            </span>
            <div>
              <h3 id="pack-title" className="text-[16px] font-medium leading-tight text-ink">Smart pack</h3>
              <p className="mt-0.5 text-[13px] leading-snug text-ink-soft">
                Based on {typicalRange}
                {weather?.conditions_summary ? ` · ${weather.conditions_summary}` : ''}
              </p>
            </div>
          </div>
          <div className="shrink-0 text-right">
            <p className="text-[12px] text-ink-muted">Packed</p>
            <p className="text-[14px] font-medium tabular-nums text-ink">
              {packedCount}
              <span className="text-ink-muted"> / {packItems.length}</span>
            </p>
          </div>
        </div>

        {/* Progress bar */}
        <div className="mb-5 h-1.5 overflow-hidden rounded-full bg-raised">
          <div
            className="h-full w-full origin-left rounded-full bg-accent transition-transform duration-300 ease-nice"
            style={{ transform: `scaleX(${packedPct / 100})` }}
          />
        </div>

        {/* Grouped checklist */}
        <div className="max-h-[340px] space-y-5 overflow-y-auto pr-1">
          {PACK_CATEGORY_ORDER.filter((cat) => (grouped.get(cat)?.length ?? 0) > 0).map((cat) => (
            <div key={cat}>
              <p className="mb-2 text-[12px] font-medium text-ink-soft">{cat}</p>
              <div className="space-y-1">
                {grouped.get(cat)?.map((item) => {
                  const isChecked = checked.includes(item.id);
                  return (
                    <label
                      key={item.id}
                      className="flex min-h-[36px] cursor-pointer items-center gap-3 rounded-lg px-2.5 py-1.5 transition-colors duration-150 hover:bg-raised"
                    >
                      <input
                        type="checkbox"
                        checked={isChecked}
                        onChange={() => toggleItem(item.id)}
                        className="h-4 w-4 shrink-0 cursor-pointer accent-accent"
                      />
                      <span
                        className={`text-[14px] leading-snug transition-colors duration-150 ${
                          isChecked ? 'text-ink-muted line-through' : 'text-ink-soft'
                        }`}
                      >
                        {item.label}
                      </span>
                    </label>
                  );
                })}
              </div>
            </div>
          ))}
          {packItems.length === 0 && (
            <p className="text-[13px] text-ink-muted">
              No packing list yet — weather data is not available for this trip.
            </p>
          )}
        </div>

        {/* Footer meta */}
        <div className="mt-5 flex flex-wrap gap-x-5 gap-y-2 border-t border-line pt-4 text-[12px] text-ink-muted">
          <span className="inline-flex items-center gap-1.5">
            <Sun className="h-3.5 w-3.5" />
            Best times: {(weather?.best_times && weather.best_times.length > 0 ? weather.best_times.join(' · ') : '—')}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <Thermometer className="h-3.5 w-3.5" />
            Expected: {typicalRange}
          </span>
        </div>
      </section>

      {/* ============================ FX BUDGET TRACKER ============================ */}
      <section className="flat-card flex flex-col p-6" aria-labelledby="budget-title">
        <div className="mb-5 flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-line text-ink-muted">
              <Receipt className="h-4 w-4" />
            </span>
            <div>
              <h3 id="budget-title" className="text-[16px] font-medium leading-tight text-ink">Budget tracker</h3>
              <p className="mt-0.5 text-[13px] leading-snug text-ink-soft">{name}</p>
            </div>
          </div>
          <span className="shrink-0 whitespace-nowrap text-[13px] text-ink-muted">Tier: {tier}</span>
        </div>

        {/* Trip totals */}
        <div className="grid grid-cols-3 gap-4 border-y border-line-soft py-4">
          <div className="min-w-0">
            <p className="text-[12px] text-ink-muted">Total estimate</p>
            <p className="mt-1 truncate text-[14px] font-medium leading-snug tabular-nums text-ink" title={priceRange}>
              {priceRange}
            </p>
          </div>
          <div className="min-w-0">
            <p className="text-[12px] text-ink-muted">Per day</p>
            <p className="mt-1 truncate text-[14px] font-medium leading-snug tabular-nums text-ink">
              {fmt(perDayLow)} – {fmt(perDayHigh)}
            </p>
          </div>
          <div className="min-w-0">
            <p className="text-[12px] text-ink-muted">Per person / day</p>
            <p className="mt-1 truncate text-[14px] font-medium leading-snug tabular-nums text-ink">
              {fmt(perDayLow)} – {fmt(perDayHigh)}
            </p>
          </div>
        </div>

        {/* Per-category daily ranges (in local currency) */}
        <div className="mb-5 mt-2">
          {(Object.keys(COST_CATEGORY_LABELS) as CostCategory[]).map((cat) => {
            const [catLow, catHigh] = costTiers[cat];
            return (
              <div
                key={cat}
                className="flex items-center justify-between gap-3 border-b border-line-soft py-1.5 last:border-0"
              >
                <span className="text-[13px] text-ink-soft">{COST_CATEGORY_LABELS[cat]}</span>
                <span className="shrink-0 text-[13px] font-medium tabular-nums text-ink">
                  {fmt(Math.round(catLow * multiplier))} – {fmt(Math.round(catHigh * multiplier))}
                </span>
              </div>
            );
          })}
        </div>

        {/* Spent tracker */}
        <div className="rounded-xl border border-line bg-paper p-4">
          <div className="mb-3 flex items-center justify-between gap-3">
            <label htmlFor="spent-so-far" className="text-[13px] font-medium text-ink-soft">
              Spent so far ({code})
            </label>
            <span
              className={`text-[12px] font-medium ${remaining >= 0 ? 'text-positive' : 'text-negative'}`}
            >
              {statusLabel}
            </span>
          </div>
          <div className="mb-3 flex items-center gap-2">
            <span className="text-[14px] text-ink-muted">{symbol}</span>
            <input
              id="spent-so-far"
              type="number"
              min={0}
              step={multiplier < 1 ? 0.1 : 1}
              inputMode="decimal"
              value={spentText}
              placeholder="0"
              onChange={(e) => setSpentText(e.target.value)}
              className="field h-10 w-full px-3 text-[14px] font-medium tabular-nums text-ink outline-none"
            />
          </div>
          <input
            type="range"
            min={0}
            max={Math.max(totalHigh, 1)}
            step={multiplier < 1 ? 0.1 : 1}
            value={Math.min(spent, totalHigh)}
            onChange={(e) => setSpentText(e.target.value)}
            className="w-full cursor-pointer"
            aria-label="Amount spent so far"
          />
          <div className="mt-4 flex items-end justify-between gap-3">
            <div>
              <p className="text-[12px] text-ink-muted">Remaining</p>
              <p className={`mt-0.5 text-[16px] font-medium tabular-nums ${remaining >= 0 ? 'text-ink' : 'text-negative'}`}>
                {remaining < 0 ? '−' : ''}
                {fmt(Math.abs(remaining))}
              </p>
            </div>
            {groupSize > 1 && (
              <div className="text-right">
                <p className="text-[12px] text-ink-muted">Group total ({groupSize})</p>
                <p className="mt-0.5 text-[16px] font-medium tabular-nums text-accent">
                  {fmt(Math.round(spent * groupSize))}
                </p>
              </div>
            )}
          </div>
          <div className="mt-3 h-1.5 overflow-hidden rounded-full bg-raised">
            <div
              className={`h-full w-full origin-left rounded-full transition-transform duration-300 ease-nice ${
                remaining >= 0 ? 'bg-accent' : 'bg-negative'
              }`}
              style={{ transform: `scaleX(${spentPct / 100})` }}
            />
          </div>
        </div>

        {/* Footer */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-4 text-[12px] text-ink-muted">
          <span>1 USD ≈ {multiplier} {code}</span>
          <span>Indicative rates</span>
        </div>
      </section>
    </div>
  );
}
