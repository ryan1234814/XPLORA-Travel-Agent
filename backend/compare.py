"""Side-by-side destination comparison logic (pure Python, no I/O)."""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Dict, List, Optional

from backend.destination_data import (
    CURRENCY_INFO,
    MONTH_NAMES,
    MONTH_SHORT,
    SAFETY_LABELS,
    TIER_MULTIPLIERS,
    find_destination,
)

EARTH_RADIUS_KM = 6371.0
CRUISE_SPEED_KMH = 800.0


def haversine_km(a_lat: float, a_lng: float, b_lat: float, b_lng: float) -> float:
    lat1 = math.radians(a_lat)
    lat2 = math.radians(b_lat)
    d_lat = math.radians(b_lat - a_lat)
    d_lng = math.radians(b_lng - a_lng)
    h = math.sin(d_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(d_lng / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


def month_label(months: List[int]) -> str:
    """Compress sorted month numbers into readable ranges: [3,4,10,11] -> 'Mar–Apr, Oct–Nov'."""
    if not months:
        return "Year-round"
    ordered = sorted(set(m for m in months if isinstance(m, int) and 1 <= m <= 12))
    if not ordered:
        return "Year-round"
    ranges: List[str] = []
    start = prev = ordered[0]
    for month in ordered[1:]:
        if month == prev + 1:
            prev = month
            continue
        ranges.append(_range_label(start, prev))
        start = prev = month
    ranges.append(_range_label(start, prev))
    return ", ".join(ranges)


def _range_label(start: int, end: int) -> str:
    if start == end:
        return MONTH_SHORT[start - 1]
    return f"{MONTH_SHORT[start - 1]}–{MONTH_SHORT[end - 1]}"


def temperature_label(avg_high_c: float) -> str:
    if avg_high_c <= 5:
        return "Cold"
    if avg_high_c <= 14:
        return "Cool"
    if avg_high_c <= 22:
        return "Mild"
    if avg_high_c <= 29:
        return "Warm"
    return "Hot"


def rain_label(rain_index: int) -> str:
    return {
        0: "Dry and clear",
        1: "Mostly dry",
        2: "Mixed with some showers",
        3: "Wet season — pack rain gear",
    }.get(int(rain_index), "Variable")


def weather_for(dest: Dict[str, Any], month: int) -> Dict[str, Any]:
    idx = month - 1
    high = dest["high"][idx]
    low = dest["low"][idx]
    rain = dest["rain"][idx]
    t_label = temperature_label(high)
    r_label = rain_label(rain)
    return {
        "month": month,
        "month_name": MONTH_NAMES[idx],
        "avg_high_c": high,
        "avg_low_c": low,
        "condition": r_label,
        "temperature_label": t_label,
        "rain_index": rain,
        "summary": f"{t_label} · {high}°/{low}°C · {r_label}",
    }


def daily_cost_for(dest: Dict[str, Any], tier: str) -> Dict[str, Any]:
    multiplier = TIER_MULTIPLIERS.get(tier, 1.0)
    usd_typical = dest["premier_usd"] * multiplier
    usd_low = round(usd_typical * 0.85)
    usd_high = round(usd_typical * 1.15)
    currency = CURRENCY_INFO.get(dest["currency"], {"symbol": "$", "name": "US Dollar", "fx": 1.0})
    fx = currency["fx"]
    return {
        "tier": tier,
        "usd_low": usd_low,
        "usd_high": usd_high,
        "local_low": round(usd_low * fx),
        "local_high": round(usd_high * fx),
        "symbol": currency["symbol"],
        "code": dest["currency"],
        "currency_name": currency["name"],
    }


def best_season_for(dest: Dict[str, Any]) -> Dict[str, Any]:
    best = sorted(dest["best_months"])
    peak = sorted(dest["peak_months"])
    return {
        "months": best,
        "label": month_label(best),
        "peak_label": month_label(peak),
        "summary": f"Best in {month_label(best)} · Peak in {month_label(peak)}",
    }


def crowd_for(dest: Dict[str, Any], month: int) -> Dict[str, Any]:
    if month in dest["peak_months"]:
        return {"level": "high", "label": "Busy", "note": "Peak season — book stays early"}
    if month in dest["best_months"]:
        return {"level": "medium", "label": "Moderate", "note": "Popular season, steady crowds"}
    return {"level": "low", "label": "Quiet", "note": "Off-season calm and better rates"}


def distance_for(origin: Dict[str, Any], dest: Dict[str, Any]) -> Dict[str, Any]:
    km = haversine_km(origin["lat"], origin["lng"], dest["lat"], dest["lng"])
    km_rounded = round(km)
    # Short hops are not worth a flight; keep the estimate simple and explicit.
    flight_hours = round(km / CRUISE_SPEED_KMH + 0.5, 1) if km > 0 else 0.0
    return {
        "from": origin["name"],
        "km": km_rounded,
        "flight_hours": flight_hours,
    }


def compare_destination(
    raw_destination: str,
    month: int,
    tier: str,
    origin: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    dest = find_destination(raw_destination)
    if dest is None:
        raise ValueError(f"Unknown destination: {raw_destination.strip()}. Pick a city from the atlas list.")
    currency = CURRENCY_INFO.get(dest["currency"], {"symbol": "$", "name": "US Dollar"})
    safety_score = int(dest["safety"])
    row: Dict[str, Any] = {
        "name": dest["name"],
        "country": dest["country"],
        "lat": dest["lat"],
        "lng": dest["lng"],
        "currency": {
            "symbol": currency["symbol"],
            "code": dest["currency"],
            "name": currency["name"],
        },
        "weather": weather_for(dest, month),
        "daily_cost": daily_cost_for(dest, tier),
        "distance": distance_for(origin, dest) if origin else None,
        "best_season": best_season_for(dest),
        "safety": {"score": safety_score, "label": SAFETY_LABELS.get(safety_score, "Check advisories")},
        "crowd": crowd_for(dest, month),
        "vibes": list(dest["vibes"]),
    }
    return row


def build_comparison(
    destinations: List[str],
    month: int,
    tier: str,
    origin_name: Optional[str] = None,
) -> Dict[str, Any]:
    if not 1 <= int(month) <= 12:
        raise ValueError("Month must be between 1 and 12.")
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
        found_origin = find_destination(origin_name)
        if found_origin is None:
            raise ValueError(
                f"Unknown origin: {origin_name.strip()}. Pick a city from the atlas list, or leave origin empty."
            )
        origin = {
            "name": found_origin["name"],
            "country": found_origin["country"],
            "lat": found_origin["lat"],
            "lng": found_origin["lng"],
        }

    results = [compare_destination(name, int(month), tier, origin) for name in unique]
    highlights = compute_highlights(results, origin)
    return _assemble(results, origin, int(month), tier, highlights)


def compute_highlights(
    results: List[Dict[str, Any]],
    origin: Optional[Dict[str, Any]],
) -> Dict[str, Optional[str]]:
    highlights: Dict[str, Optional[str]] = {"cheapest": None, "closest": None, "calmest": None, "warmest": None}
    if not results:
        return highlights
    cheapest = min(results, key=lambda r: r["daily_cost"]["usd_low"])
    highlights["cheapest"] = cheapest["name"]
    warmest = max(results, key=lambda r: r["weather"]["avg_high_c"])
    highlights["warmest"] = warmest["name"]
    crowd_rank = {"low": 0, "medium": 1, "high": 2}
    calmest = min(results, key=lambda r: crowd_rank.get(r["crowd"]["level"], 1))
    if calmest["crowd"]["level"] != "high":
        highlights["calmest"] = calmest["name"]
    if origin:
        with_distance = [r for r in results if r.get("distance")]
        if with_distance:
            closest = min(with_distance, key=lambda r: r["distance"]["km"])
            highlights["closest"] = closest["name"]
    return highlights


def _assemble(
    results: List[Dict[str, Any]],
    origin: Optional[Dict[str, Any]],
    month: int,
    tier: str,
    highlights: Dict[str, Optional[str]],
) -> Dict[str, Any]:
    return {
        "month": month,
        "month_name": MONTH_NAMES[month - 1],
        "budget_tier": tier,
        "origin": origin,
        "results": results,
        "highlights": highlights,
        "generated_on": date.today().isoformat(),
    }
