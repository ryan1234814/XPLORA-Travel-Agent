"""Live web research for the Destination Compare lab.

When a traveler types a place that is not in the curated atlas, this module
runs a real web search (Scrapling/Bing with DuckDuckGo fallback), geocodes the
place with OpenStreetMap Nominatim, and builds the same structured comparison
row without any LLM. Everything is deterministic parsing of search snippets.
"""

from __future__ import annotations

import copy
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from backend.compare import (
    MONTH_NAMES,
    _assemble,
    compute_highlights,
    crowd_for,
    daily_cost_for,
    distance_for,
    month_label,
    rain_label,
    temperature_label,
)
from backend.destination_data import CURRENCY_INFO, SAFETY_LABELS, find_destination

# Country (lowercase) -> ISO currency code. Used to label local cost when the
# web snippets do not name a currency themselves.
COUNTRY_CURRENCY: Dict[str, str] = {
    "japan": "JPY", "greece": "EUR", "italy": "EUR", "portugal": "EUR", "spain": "EUR",
    "france": "EUR", "germany": "EUR", "netherlands": "EUR", "belgium": "EUR", "austria": "EUR",
    "ireland": "EUR", "finland": "EUR", "slovakia": "EUR", "slovenia": "EUR", "estonia": "EUR",
    "latvia": "EUR", "lithuania": "EUR", "croatia": "EUR", "malta": "EUR", "cyprus": "EUR",
    "united kingdom": "GBP", "uk": "GBP", "england": "GBP", "scotland": "GBP", "wales": "GBP",
    "iceland": "ISK", "morocco": "MAD", "turkey": "TRY", "türkiye": "TRY",
    "united arab emirates": "AED", "uae": "AED", "jordan": "JOD",
    "india": "INR", "thailand": "THB", "indonesia": "IDR", "singapore": "SGD",
    "vietnam": "VND", "south korea": "KRW", "korea": "KRW",
    "south africa": "ZAR", "australia": "AUD", "new zealand": "NZD",
    "united states": "USD", "usa": "USD", "mexico": "MXN", "peru": "PEN", "chile": "CLP",
    "canada": "CAD", "switzerland": "CHF", "china": "CNY", "hong kong": "HKD", "taiwan": "TWD",
    "malaysia": "MYR", "philippines": "PHP", "czechia": "CZK", "czech republic": "CZK",
    "hungary": "HUF", "denmark": "DKK", "sweden": "SEK", "norway": "NOK",
    "brazil": "BRL", "argentina": "ARS", "egypt": "EGP", "kenya": "KES",
    "united mexican states": "MXN",
    # Common native-language country names returned by OpenStreetMap.
    "slovenija": "EUR", "deutschland": "EUR", "españa": "EUR", "espana": "EUR",
    "italia": "EUR", "nederland": "EUR", "belgique": "EUR", "belgië": "EUR",
    "österreich": "EUR", "osterreich": "EUR", "suisse": "CHF", "schweiz": "CHF",
    "svizzera": "CHF", "hrvatska": "EUR", "ελλάδα": "EUR", "portugalia": "EUR",
    "česko": "CZK", "magyarország": "HUF", "danmark": "DKK", "sverige": "SEK",
    "norge": "NOK", "suomi": "EUR", "polska": "PLN", "türkiye": "TRY",
    "mexico": "MXN", "perú": "PEN", "brasil": "BRL", "maroc": "MAD",
    "misr": "EGP", "中国": "CNY", "日本": "JPY", "대한민국": "KRW",
}

# Symbols that clearly identify one currency when snippets mention prices.
_SYMBOL_CURRENCY = {"€": "EUR", "£": "GBP", "₹": "INR", "฿": "THB", "₺": "TRY", "₩": "KRW", "₫": "VND", "₱": "PHP"}

SOURCE_LABELS = {"atlas": "Atlas data", "web_search": "Live web research"}

_RESEARCH_CACHE: Dict[str, tuple] = {}
_CACHE_TTL_SECONDS = 3600

_SAFE_URL_RE = re.compile(r"^https?://", re.I)
_MONEY_RE = re.compile(r"(?:\$|USD\s?)(\d[\d,]*(?:\.\d+)?)", re.I)
_RANGE_RE = re.compile(r"(?:\$|USD\s?)(\d[\d,]*)\s*(?:-|–|—|to)\s*(?:\$|USD\s?)?(\d[\d,]*)", re.I)
_DEG_RE = re.compile(r"(-?\d{1,2}(?:\.\d+)?)\s*°?\s*([CF])\b", re.I)
_HIGH_RE = re.compile(r"high(?:s)?[^0-9-]{0,24}(-?\d{1,2})\s*°?\s*([CF])?", re.I)
_LOW_RE = re.compile(r"low(?:s)?[^0-9-]{0,24}(-?\d{1,2})\s*°?\s*([CF])?", re.I)
_RANGE_TEMP_RE = re.compile(
    r"(?:between|from)\s*(-?\d{1,2})\s*°?\s*([CF])?\s*(?:to|and|-|–)\s*(-?\d{1,2})\s*°?\s*([CF])",
    re.I,
)
_CURRENCY_CODE_RE = re.compile(r"\b(USD|EUR|GBP|JPY|AUD|CAD|CHF|CNY|INR|THB|IDR|SGD|VND|KRW|ZAR|NZD|MXN|PEN|CLP|TRY|AED|JOD|MAD|ISK|MYR|PHP|TWD|HKD|CZK|HUF|DKK|SEK|NOK|BRL|ARS|EGP|KES)\b")

_VIBE_LEXICON: List[Tuple[str, Tuple[str, ...]]] = [
    ("Temples & heritage", ("temple", "shrine", "church", "mosque", "monastery", "cathedral")),
    ("Museums & art", ("museum", "gallery", "art", "exhibition")),
    ("Beaches & coast", ("beach", "coast", "island", "seaside", "ocean", "bay", "harbour", "harbor")),
    ("Mountains & hiking", ("mountain", "hike", "hiking", "trail", "trek", "alps", "peak", "volcano")),
    ("Food & markets", ("food", "cuisine", "restaurant", "street food", "market", "souk", "bazaar", "cafe", "café")),
    ("Nightlife", ("nightlife", "bar", "club", "party", "pub")),
    ("History", ("history", "historic", "ancient", "ruins", "castle", "fort", "palace", "heritage", "old town")),
    ("Nature", ("nature", "park", "garden", "waterfall", "lake", "forest", "wildlife", "safari")),
    ("Snow sports", ("ski", "skiing", "snowboard", "snow")),
    ("Desert", ("desert", "dune", "sahara", "oasis")),
    ("Shopping", ("shopping", "mall", "boutique", "design")),
    ("Architecture", ("architecture", "skyline", "bridge", "tower", "building")),
    ("Water sports", ("surf", "diving", "snorkel", "kayak", "rafting")),
]


def _to_celsius(value: float, unit: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    unit = (unit or "C").upper()
    if unit == "F":
        value = (value - 32) * 5 / 9
    if value < -40 or value > 60:
        return None
    return round(value, 1)


def _snippet_text(results: List[Dict[str, str]]) -> str:
    return " \n ".join(
        f"{r.get('title', '')} {r.get('body', '')}" for r in results if isinstance(r, dict)
    )


def _source_links(results: List[Dict[str, str]], limit: int = 3) -> List[Dict[str, str]]:
    links: List[Dict[str, str]] = []
    seen = set()
    for r in results:
        url = (r.get("href") or r.get("url") or "").strip()
        if not url or url in seen or not _SAFE_URL_RE.match(url):
            continue
        seen.add(url)
        links.append({"title": (r.get("title") or url)[:120], "url": url[:500]})
        if len(links) >= limit:
            break
    return links


def parse_temperatures(results: List[Dict[str, str]]) -> Tuple[Optional[float], Optional[float]]:
    """Extract an estimated average high/low (Celsius) from search snippets."""
    text = _snippet_text(results)
    highs: List[float] = []
    lows: List[float] = []

    for match in _HIGH_RE.finditer(text):
        value = _to_celsius(float(match.group(1)), match.group(2))
        if value is not None:
            highs.append(value)
    for match in _LOW_RE.finditer(text):
        value = _to_celsius(float(match.group(1)), match.group(2))
        if value is not None:
            lows.append(value)
    for match in _RANGE_TEMP_RE.finditer(text):
        unit_a, unit_b = match.group(2) or match.group(4), match.group(4)
        a = _to_celsius(float(match.group(1)), unit_a)
        b = _to_celsius(float(match.group(3)), unit_b)
        if a is not None and b is not None:
            lows.append(min(a, b))
            highs.append(max(a, b))

    if not highs or not lows:
        temps = []
        for match in _DEG_RE.finditer(text):
            value = _to_celsius(float(match.group(1)), match.group(2))
            if value is not None:
                temps.append(value)
        if temps and (not highs or not lows):
            mean = statistics.median(temps)
            # A single average temperature: estimate a typical daily spread.
            highs = highs or [round(mean + 5, 1)]
            lows = lows or [round(mean - 5, 1)]

    if not highs or not lows:
        return None, None
    high = round(float(statistics.median(highs)), 1)
    low = round(float(statistics.median(lows)), 1)
    if low > high:
        high, low = low, high
    if high - low > 30:
        low = round(high - 10, 1)
    return high, low


def climate_estimate(lat: float, month: int) -> Tuple[int, int]:
    """Deterministic latitude-based climate fallback when search gives no numbers."""
    import math

    abs_lat = min(70.0, abs(lat))
    mean = 27.0 - 0.30 * abs_lat
    amplitude = 1.5 + 0.22 * abs_lat
    peak_month = 7 if lat >= 0 else 1
    phase = 2 * math.pi * (month - peak_month) / 12
    high = mean + amplitude * math.cos(phase)
    diurnal = 6.0 + 0.09 * abs_lat
    low = high - diurnal
    return int(round(high)), int(round(low))


def parse_rain_index(results: List[Dict[str, str]]) -> int:
    text = _snippet_text(results).lower()
    if any(word in text for word in ("monsoon", "wet season", "heavy rain", "rainy season")):
        return 3
    rain_hits = sum(text.count(word) for word in ("rain", "shower", "drizzle", "wet", "storm"))
    dry_hits = sum(text.count(word) for word in ("dry", "sunny", "clear", "sunshine", "drought"))
    if rain_hits >= 3 or (rain_hits >= 2 and dry_hits == 0):
        return 2
    if rain_hits >= 1 and dry_hits == 0:
        return 1
    if dry_hits >= 1 and rain_hits == 0:
        return 0
    return -1  # unknown


def parse_daily_cost_usd(results: List[Dict[str, str]]) -> Optional[int]:
    """Parse a typical mid-range daily budget (USD) from snippets."""
    text = _snippet_text(results)
    amounts: List[float] = []
    for match in _RANGE_RE.finditer(text):
        low = float(match.group(1).replace(",", ""))
        high = float(match.group(2).replace(",", ""))
        mid = (low + high) / 2
        if 5 <= mid <= 5000:
            amounts.append(mid)
    for match in _MONEY_RE.finditer(text):
        value = float(match.group(1).replace(",", ""))
        if 5 <= value <= 5000:
            amounts.append(value)
    if not amounts:
        return None
    typical = statistics.median(amounts)
    # Guard against airfare or total-trip numbers leaking into a per-day estimate.
    if typical > 1200:
        typical = typical / 7
    return int(round(max(25, min(800, typical))))


def extract_months(text: str) -> List[int]:
    """Find month mentions in free text. Short forms must be capitalised so the
    common verb 'may' is not read as the month."""
    if not text:
        return []
    found = set()
    lowered = text.lower()
    for index, name in enumerate(MONTH_NAMES):
        if re.search(rf"\b{name.lower()}\b", lowered):
            found.add(index + 1)
            continue
        short = name[:3]
        cleaned = re.sub(r"\bMay be\b", "", text)
        if re.search(rf"\b{short}\b", cleaned):
            found.add(index + 1)
    return sorted(found)


def parse_best_months(results: List[Dict[str, str]]) -> List[int]:
    text = _snippet_text(results)
    lowered = text.lower()
    if "year-round" in lowered or "year round" in lowered or "all year" in lowered:
        return list(range(1, 13))
    # Prefer sentences that actually talk about the best time to visit.
    sentences = re.split(r"(?<=[.!?])\s+|\n", text)
    focused = " ".join(
        s for s in sentences
        if any(word in s.lower() for word in ("best time", "best month", "ideal", "perfect", "shoulder", "peak season", "visit"))
    )
    months = extract_months(focused)
    if months:
        return months
    months = extract_months(text)
    # A single snippet mentioning most of the year is usually a month table, not
    # a recommendation. Keep the climate picker honest by only trusting <= 8.
    return months if len(months) <= 8 else []


def parse_peak_months(results: List[Dict[str, str]]) -> List[int]:
    peaks = set()
    for r in results:
        text = f"{r.get('title', '')} {r.get('body', '')}"
        if not any(word in text.lower() for word in ("peak", "busiest", "crowded", "high season")):
            continue
        peaks.update(extract_months(text))
    return sorted(peaks)


def parse_safety_score(results: List[Dict[str, str]]) -> int:
    text = _snippet_text(results).lower()
    # Search engines often drop spaces around bold keywords ("violentcrime").
    text = re.sub(r"(violent|petty|low|high|street|organized)\s*crime", r"\1 crime", text)
    text = re.sub(r"travel\s*advis", "travel advis", text)
    text = re.sub(r"pick\s*pocket", "pickpocket", text)
    score = 3.2
    score += 1.6 * text.count("very safe")
    score += 1.6 * text.count("extremely safe")
    score += 0.8 * text.count("safest")
    score += 0.8 * text.count("low risk")
    score += 0.5 * text.count("generally safe")
    score += 0.8 * text.count("low crime")
    score += 0.4 * text.count("low violent crime")
    score += 0.8 * text.count("violent crime is uncommon")
    score += 0.8 * text.count("violent crime is rare")
    score += 0.5 * text.count("safer")
    score += 0.6 * text.count("safe for tourists")
    score += 0.3 * text.count("peaceful")
    score -= 0.35 * text.count("pickpocket")
    score -= 0.35 * text.count("petty crime")
    score -= 0.3 * text.count("petty theft")
    score -= 0.25 * text.count("purse snatching")
    score -= 0.2 * text.count("travel advis")
    score -= 0.35 * text.count("caution")
    score -= 0.25 * text.count("scam")
    score -= 0.2 * text.count("avoid")
    score -= 0.6 * text.count("dangerous")
    score -= 1.8 * text.count("high crime")
    score -= 1.8 * text.count("widespread crime")
    score -= 1.5 * text.count("crime is widespread")
    score -= 1.2 * text.count("violent crime is common")
    score -= 2.0 * text.count("do not travel")
    score -= 0.8 * text.count("unrest")
    rounded = int(round(score))
    return max(1, min(5, rounded))


def parse_vibes(results: List[Dict[str, str]]) -> List[str]:
    text = _snippet_text(results).lower()
    scored: List[Tuple[int, str]] = []
    for label, keywords in _VIBE_LEXICON:
        hits = sum(text.count(keyword) for keyword in keywords)
        if hits > 0:
            scored.append((hits, label))
    scored.sort(key=lambda item: (-item[0], item[1]))
    vibes = [label for _, label in scored[:5]]
    return vibes or ["Local culture", "Sightseeing", "Food"]


def detect_country(display_name: str) -> str:
    parts = [p.strip() for p in (display_name or "").split(",") if p.strip()]
    return parts[-1] if parts else ""


def detect_currency(country: str, snippets: List[Dict[str, str]]) -> Dict[str, Any]:
    code = COUNTRY_CURRENCY.get((country or "").strip().lower())
    if not code:
        tail = [p.strip() for p in (country or "").split(",") if p.strip()]
        if tail:
            code = COUNTRY_CURRENCY.get(tail[-1].lower())
    if not code:
        counts: Dict[str, int] = {}
        for r in snippets:
            blob = f"{r.get('title', '')} {r.get('body', '')}"
            for match in _CURRENCY_CODE_RE.finditer(blob):
                counts[match.group(1)] = counts.get(match.group(1), 0) + 1
            for symbol, sym_code in _SYMBOL_CURRENCY.items():
                hits = blob.count(symbol)
                if hits:
                    counts[sym_code] = counts.get(sym_code, 0) + hits * 2
        if counts:
            code = max(counts.items(), key=lambda item: item[1])[0]
    code = code or "USD"
    if code not in CURRENCY_INFO:
        code = "USD"
    info = CURRENCY_INFO[code]
    return {"symbol": info["symbol"], "code": code, "name": info["name"]}


def _safe_search(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Run one real web search. DuckDuckGo first (best snippets), Scrapling second. Never raises."""
    try:
        from agents.tools.travel import _ddgs_search

        results = _ddgs_search(query, max_results=max_results)
        if results:
            return [r for r in results if isinstance(r, dict)]
    except Exception as exc:
        print(f"[Compare] DDG search failed for {query[:50]!r}: {exc}")
    try:
        from agents.tools.travel import _search_one

        results = _search_one(query, max_results=max_results)
        return [r for r in (results or []) if isinstance(r, dict)]
    except Exception as exc:
        print(f"[Compare] web search failed for {query[:50]!r}: {exc}")
        return []


_GEOCODE_CACHE: Dict[str, tuple] = {}
_GEOCODE_TTL_SECONDS = 24 * 3600


def _geocode_open_meteo(place: str) -> Dict[str, Any]:
    """Fast, key-free geocoder that works well from datacenter IPs."""
    import requests

    parts = [p.strip() for p in place.split(",") if p.strip()]
    if not parts:
        return {}
    params = {"name": parts[0], "count": 5, "language": "en", "format": "json"}
    resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params=params,
        headers={"User-Agent": "XPLORA-travel-agent/1.0"},
        timeout=10,
    )
    if resp.status_code != 200:
        return {}
    results = (resp.json() or {}).get("results") or []
    if not results:
        return {}
    wanted_country = parts[1].lower() if len(parts) >= 2 else ""
    chosen = None
    if wanted_country:
        for row in results:
            country = str(row.get("country") or "").lower()
            if country == wanted_country or country.startswith(wanted_country) or wanted_country.startswith(country):
                chosen = row
                break
    if chosen is None:
        chosen = results[0]
    lat = chosen.get("latitude")
    lng = chosen.get("longitude")
    if lat is None or lng is None:
        return {}
    pieces = [str(chosen.get("name") or parts[0])]
    if chosen.get("admin1"):
        pieces.append(str(chosen["admin1"]))
    if chosen.get("country"):
        pieces.append(str(chosen["country"]))
    return {
        "display_name": ", ".join(pieces),
        "lat": float(lat),
        "lng": float(lng),
        "type": chosen.get("feature_code") or "place",
    }


def geocode(place: str) -> Dict[str, Any]:
    key = place.strip().lower()
    cached = _GEOCODE_CACHE.get(key)
    if cached and time.time() - cached[0] <= _GEOCODE_TTL_SECONDS:
        return cached[1]
    result: Dict[str, Any] = {}
    try:
        result = _geocode_open_meteo(place)
    except Exception as exc:
        print(f"[Compare] Open-Meteo geocode failed for {place!r}: {exc}")
    if not result:
        try:
            from agents.tools.travel import geocode_place

            result = geocode_place(place) or {}
        except Exception as exc:
            print(f"[Compare] geocode failed for {place!r}: {exc}")
            result = {}
    if result and len(_GEOCODE_CACHE) < 500:
        _GEOCODE_CACHE[key] = (time.time(), result)
    return result


def research_origin(name: str) -> Dict[str, Any]:
    """Resolve any home city typed by the traveler to coordinates."""
    found = find_destination(name)
    if found:
        return {
            "name": found["name"],
            "country": found["country"],
            "lat": found["lat"],
            "lng": found["lng"],
        }
    geo = geocode(name)
    if not geo or geo.get("lat") is None:
        raise ValueError(f"Could not locate '{name}'. Check the spelling or add the country name.")
    lat = float(geo.get("lat"))
    lng = float(geo.get("lng"))
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        raise ValueError(f"Could not locate '{name}'. Check the spelling or add the country name.")
    display = str(geo.get("display_name") or name)
    return {
        "name": name.strip().split(",")[0].strip() or name.strip(),
        "country": detect_country(display),
        "lat": lat,
        "lng": lng,
    }


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    entry = _RESEARCH_CACHE.get(key)
    if not entry:
        return None
    stored_at, value = entry
    if time.time() - stored_at > _CACHE_TTL_SECONDS:
        _RESEARCH_CACHE.pop(key, None)
        return None
    return value


def _cache_set(key: str, value: Dict[str, Any]) -> None:
    if len(_RESEARCH_CACHE) > 200:
        # Cheap bound so a long-running process cannot grow without limit.
        for stale in list(_RESEARCH_CACHE.keys())[:100]:
            _RESEARCH_CACHE.pop(stale, None)
    _RESEARCH_CACHE[key] = (time.time(), value)


def _research_from_geo(
    name: str,
    geo: Dict[str, Any],
    month: int,
    tier: str,
) -> Dict[str, Any]:
    """Build one web-researched row from pre-resolved coordinates (no LLM)."""
    lat = float(geo["lat"])
    lng = float(geo["lng"])
    month_name = MONTH_NAMES[month - 1]
    display_name = name.strip().split(",")[0].strip() or name.strip()
    country = detect_country(str(geo.get("display_name") or ""))

    queries = {
        "weather": f"{display_name} weather in {month_name} average high low temperature",
        "cost": f"{display_name} average daily travel cost per day budget",
        "season": f"{display_name} best time to visit month by month weather crowds",
        "safety": f"{display_name} safety travel advisory crime",
        "vibes": f"{display_name} top attractions things to do known for",
    }
    all_results: Dict[str, List[Dict[str, str]]] = {}
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        futures = {pool.submit(_safe_search, q): key for key, q in queries.items()}
        try:
            for future in as_completed(futures, timeout=18):
                key = futures[future]
                try:
                    all_results[key] = future.result()
                except Exception:
                    all_results[key] = []
        except TimeoutError:
            for future, key in futures.items():
                if key not in all_results and future.done():
                    try:
                        all_results[key] = future.result()
                    except Exception:
                        all_results[key] = []

    weather_results = all_results.get("weather", [])
    cost_results = all_results.get("cost", [])
    season_results = all_results.get("season", [])
    safety_results = all_results.get("safety", [])
    vibe_results = all_results.get("vibes", [])

    high, low = parse_temperatures(weather_results)
    notes: List[str] = []
    climate_from_model = False
    if high is None or low is None:
        high, low = climate_estimate(lat, month)
        climate_from_model = True
        notes.append("Temperature uses a latitude climate estimate (no live figures found).")

    rain_index = parse_rain_index(weather_results)
    if rain_index < 0:
        rain_index = 1
    high_int = int(round(high))
    low_int = int(round(low))
    rain_text = rain_label(rain_index)
    temp_text = temperature_label(high_int)
    weather = {
        "month": month,
        "month_name": month_name,
        "avg_high_c": high_int,
        "avg_low_c": low_int,
        "condition": rain_text,
        "temperature_label": temp_text,
        "rain_index": rain_index,
        "summary": f"{temp_text} · {high_int}°/{low_int}°C · {rain_text}",
    }

    premier_usd = parse_daily_cost_usd(cost_results)
    if premier_usd is None:
        premier_usd = 120
        notes.append("Daily cost uses a standard mid-range placeholder (no price data found).")
    currency = detect_currency(country, cost_results + season_results + vibe_results)

    best = parse_best_months(season_results)
    if not best:
        # Pick the four months whose modeled climate is closest to comfortable.
        scores = []
        for candidate in range(1, 13):
            h, l = climate_estimate(lat, candidate)
            scores.append((abs(h - 23) + abs(l - 13), candidate))
        scores.sort()
        best = sorted(candidate for _, candidate in scores[:4])
        notes.append("Best season estimated from climate model (no season data found).")
    peak = parse_peak_months(season_results)
    if not peak:
        if len(best) > 6:
            # "Year-round" destinations still have a busier season. Use the
            # two months with the most comfortable modeled temperatures.
            comfort = []
            for candidate in range(1, 13):
                h, l = climate_estimate(lat, candidate)
                comfort.append((abs(h - 23) + abs(l - 13), candidate))
            comfort.sort()
            peak = sorted(candidate for _, candidate in comfort[:2])
        else:
            peak = best
    best_season = {
        "months": best,
        "label": month_label(best),
        "peak_label": month_label(peak),
        "summary": f"Best in {month_label(best)} · Peak in {month_label(peak)}",
    }

    safety_score = parse_safety_score(safety_results)
    safety = {"score": safety_score, "label": SAFETY_LABELS.get(safety_score, "Check advisories")}
    crowd = crowd_for({"best_months": best, "peak_months": peak}, month)
    vibes = parse_vibes(vibe_results)

    pseudo_dest = {"premier_usd": premier_usd, "currency": currency["code"]}
    daily_cost = daily_cost_for(pseudo_dest, tier)

    combined = weather_results + cost_results + season_results + safety_results + vibe_results
    sources = _source_links(combined, limit=4)
    if climate_from_model and sources:
        notes.append("Web results were used for season, cost, safety and vibe fields.")

    return {
        "name": display_name,
        "country": country,
        "lat": lat,
        "lng": lng,
        "currency": currency,
        "weather": weather,
        "daily_cost": daily_cost,
        "distance": None,
        "best_season": best_season,
        "safety": safety,
        "crowd": crowd,
        "vibes": vibes,
        "source": "web_search",
        "source_label": SOURCE_LABELS["web_search"],
        "sources": sources,
        "research_notes": notes,
    }


def research_destination(
    name: str,
    month: int,
    tier: str,
    origin: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Geocode + live web research for a single destination, with caching."""
    geo = geocode(name)
    if not geo or geo.get("lat") is None:
        raise ValueError(f"Could not locate '{name}'. Check the spelling or add the country name.")
    lat = float(geo.get("lat"))
    lng = float(geo.get("lng"))
    if not (-90 <= lat <= 90 and -180 <= lng <= 180):
        raise ValueError(f"Could not locate '{name}'. Check the spelling or add the country name.")

    cache_key = f"{name.strip().lower()}|{month}|{tier}"
    cached = _cache_get(cache_key)
    if cached is None:
        cached = _research_from_geo(name, geo, month, tier)
        _cache_set(cache_key, cached)
    row = copy.deepcopy(cached)
    row["distance"] = distance_for(origin, {"lat": row["lat"], "lng": row["lng"]}) if origin else None
    return row


def build_hybrid_comparison(
    destinations: List[str],
    month: int,
    tier: str,
    origin_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Atlas cities load instantly; any other typed place is researched live."""
    if not 1 <= int(month) <= 12:
        raise ValueError("Month must be between 1 and 12.")
    month = int(month)
    cleaned = [d.strip() for d in destinations if isinstance(d, str) and d.strip()]
    if not 2 <= len(cleaned) <= 3:
        raise ValueError("Pick 2 or 3 destinations to compare.")
    seen = set()
    unique: List[str] = []
    for name in cleaned:
        key = name.lower()
        if key in seen:
            raise ValueError(f"Duplicate destination: {name}")
        seen.add(key)
        unique.append(name)

    origin: Optional[Dict[str, Any]] = None
    if origin_name and origin_name.strip():
        origin = research_origin(origin_name)

    # Resolve atlas rows up front and geocode unknown places sequentially
    # (OpenStreetMap asks for one request per second).
    rows: List[Optional[Dict[str, Any]]] = []
    pending: List[Tuple[int, str, Dict[str, Any]]] = []
    for index, name in enumerate(unique):
        found = find_destination(name)
        if found:
            from backend.compare import compare_destination

            row = compare_destination(name, month, tier, origin)
            row["source"] = "atlas"
            row["source_label"] = SOURCE_LABELS["atlas"]
            rows.append(row)
        else:
            geo = geocode(name)
            if not geo or geo.get("lat") is None:
                raise ValueError(f"Could not locate '{name}'. Check the spelling or add the country name.")
            lat = float(geo.get("lat"))
            lng = float(geo.get("lng"))
            if not (-90 <= lat <= 90 and -180 <= lng <= 180):
                raise ValueError(f"Could not locate '{name}'. Check the spelling or add the country name.")
            rows.append(None)
            pending.append((index, name, geo))

    # Unknown places run their web searches in parallel with each other.
    if pending:
        with ThreadPoolExecutor(max_workers=min(3, len(pending))) as pool:
            futures = {}
            for index, name, geo in pending:
                cache_key = f"{name.strip().lower()}|{month}|{tier}"
                cached = _cache_get(cache_key)
                if cached is not None:
                    row = copy.deepcopy(cached)
                    row["distance"] = (
                        distance_for(origin, {"lat": row["lat"], "lng": row["lng"]}) if origin else None
                    )
                    rows[index] = row
                    continue
                futures[pool.submit(_research_from_geo, name, geo, month, tier)] = (index, cache_key)

            for future in as_completed(futures):
                index, cache_key = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    print(f"[Compare] research failed: {exc}")
                    raise ValueError("Web research failed for one destination. Please retry.")
                _cache_set(cache_key, row)
                row = copy.deepcopy(row)
                row["distance"] = (
                    distance_for(origin, {"lat": row["lat"], "lng": row["lng"]}) if origin else None
                )
                rows[index] = row

    results = [row for row in rows if row is not None]
    highlights = compute_highlights(results, origin)
    return _assemble(results, origin, month, tier, highlights)
