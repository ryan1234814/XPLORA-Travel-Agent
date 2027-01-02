"""Structured destination atlas for the side-by-side comparison lab.

Every destination carries the same comparable fields: coordinates, local
currency, per-tier daily cost anchor, best/peak months, safety score, vibe tags
and a 12-month climate profile (average high/low in Celsius plus a 0-3 rain
index). Values are curated estimates for planning, not live forecasts.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

CURRENCY_INFO: Dict[str, Dict[str, Any]] = {
    "JPY": {"symbol": "¥", "name": "Japanese Yen", "fx": 150.0},
    "EUR": {"symbol": "€", "name": "Euro", "fx": 0.92},
    "GBP": {"symbol": "£", "name": "British Pound", "fx": 0.79},
    "ISK": {"symbol": "kr", "name": "Icelandic Króna", "fx": 138.0},
    "MAD": {"symbol": "د.م.", "name": "Moroccan Dirham", "fx": 10.0},
    "TRY": {"symbol": "₺", "name": "Turkish Lira", "fx": 32.5},
    "AED": {"symbol": "د.إ", "name": "UAE Dirham", "fx": 3.67},
    "JOD": {"symbol": "JD", "name": "Jordanian Dinar", "fx": 0.709},
    "INR": {"symbol": "₹", "name": "Indian Rupee", "fx": 83.5},
    "THB": {"symbol": "฿", "name": "Thai Baht", "fx": 35.0},
    "IDR": {"symbol": "Rp", "name": "Indonesian Rupiah", "fx": 15800.0},
    "SGD": {"symbol": "S$", "name": "Singapore Dollar", "fx": 1.35},
    "VND": {"symbol": "₫", "name": "Vietnamese Dong", "fx": 24500.0},
    "KRW": {"symbol": "₩", "name": "South Korean Won", "fx": 1350.0},
    "ZAR": {"symbol": "R", "name": "South African Rand", "fx": 18.5},
    "AUD": {"symbol": "A$", "name": "Australian Dollar", "fx": 1.55},
    "NZD": {"symbol": "NZ$", "name": "New Zealand Dollar", "fx": 1.68},
    "USD": {"symbol": "$", "name": "US Dollar", "fx": 1.0},
    "MXN": {"symbol": "MX$", "name": "Mexican Peso", "fx": 17.0},
    "PEN": {"symbol": "S/", "name": "Peruvian Sol", "fx": 3.70},
    "CLP": {"symbol": "CL$", "name": "Chilean Peso", "fx": 920.0},
    "CAD": {"symbol": "C$", "name": "Canadian Dollar", "fx": 1.36},
    "CHF": {"symbol": "CHF", "name": "Swiss Franc", "fx": 0.88},
    "CNY": {"symbol": "¥", "name": "Chinese Yuan", "fx": 7.25},
    "HKD": {"symbol": "HK$", "name": "Hong Kong Dollar", "fx": 7.82},
    "TWD": {"symbol": "NT$", "name": "Taiwan Dollar", "fx": 32.0},
    "MYR": {"symbol": "RM", "name": "Malaysian Ringgit", "fx": 4.70},
    "PHP": {"symbol": "₱", "name": "Philippine Peso", "fx": 56.0},
    "CZK": {"symbol": "CZK", "name": "Czech Koruna", "fx": 23.0},
    "HUF": {"symbol": "HUF", "name": "Hungarian Forint", "fx": 360.0},
    "DKK": {"symbol": "kr", "name": "Danish Krone", "fx": 6.85},
    "SEK": {"symbol": "kr", "name": "Swedish Krona", "fx": 10.5},
    "NOK": {"symbol": "kr", "name": "Norwegian Krone", "fx": 10.8},
    "BRL": {"symbol": "R$", "name": "Brazilian Real", "fx": 5.0},
    "ARS": {"symbol": "$", "name": "Argentine Peso", "fx": 350.0},
    "EGP": {"symbol": "E£", "name": "Egyptian Pound", "fx": 48.0},
    "KES": {"symbol": "KSh", "name": "Kenyan Shilling", "fx": 153.0},
}

# Tier multipliers applied to the Premier anchor (per person, per day, USD).
TIER_MULTIPLIERS: Dict[str, float] = {
    "Essential": 0.4,
    "Premier": 1.0,
    "Elite": 2.2,
    "Legendary": 5.0,
}

SAFETY_LABELS: Dict[int, str] = {
    5: "Very safe",
    4: "Safe",
    3: "Generally safe",
    2: "Stay alert",
    1: "Extra caution",
}

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _d(
    name: str,
    country: str,
    lat: float,
    lng: float,
    currency: str,
    premier_usd: int,
    best: List[int],
    peak: List[int],
    safety: int,
    vibes: List[str],
    high: List[int],
    low: List[int],
    rain: List[int],
) -> Dict[str, Any]:
    return {
        "name": name,
        "country": country,
        "lat": lat,
        "lng": lng,
        "currency": currency,
        "premier_usd": premier_usd,
        "best_months": best,
        "peak_months": peak,
        "safety": safety,
        "vibes": vibes,
        "high": high,
        "low": low,
        "rain": rain,
    }


DESTINATIONS: List[Dict[str, Any]] = [
    _d("Kyoto", "Japan", 35.0116, 135.7681, "JPY", 160,
       best=[3, 4, 10, 11], peak=[3, 4, 11], safety=5,
       vibes=["Temples", "Food", "Gardens", "Heritage"],
       high=[9, 10, 14, 20, 25, 28, 32, 33, 29, 22, 17, 12],
       low=[1, 1, 4, 9, 14, 19, 23, 24, 20, 13, 8, 3],
       rain=[1, 1, 2, 2, 2, 3, 3, 3, 2, 1, 1, 1]),
    _d("Tokyo", "Japan", 35.6762, 139.6503, "JPY", 175,
       best=[3, 4, 10, 11], peak=[3, 4, 7, 8], safety=5,
       vibes=["Neon", "Food", "Shopping", "Museums"],
       high=[10, 11, 14, 19, 23, 26, 30, 31, 27, 22, 17, 12],
       low=[2, 3, 6, 11, 16, 20, 24, 25, 21, 15, 9, 4],
       rain=[1, 1, 2, 2, 2, 3, 2, 2, 3, 2, 1, 1]),
    _d("Santorini", "Greece", 36.4618, 25.3753, "EUR", 165,
       best=[5, 6, 9, 10], peak=[7, 8], safety=5,
       vibes=["Caldera", "Sunsets", "Islands", "Romance"],
       high=[14, 14, 16, 19, 24, 28, 30, 30, 26, 22, 18, 15],
       low=[9, 9, 10, 13, 17, 21, 23, 23, 20, 16, 13, 10],
       rain=[2, 2, 1, 1, 0, 0, 0, 0, 1, 1, 2, 2]),
    _d("Athens", "Greece", 37.9838, 23.7275, "EUR", 115,
       best=[4, 5, 9, 10], peak=[6, 7, 8], safety=4,
       vibes=["Ancient ruins", "Food", "Nightlife", "Museums"],
       high=[13, 14, 17, 21, 26, 31, 34, 34, 29, 23, 18, 14],
       low=[6, 6, 8, 11, 15, 20, 23, 23, 19, 15, 11, 8],
       rain=[2, 2, 1, 1, 1, 0, 0, 0, 1, 2, 2, 2]),
    _d("Rome", "Italy", 41.9028, 12.4964, "EUR", 140,
       best=[4, 5, 9, 10], peak=[6, 7, 8], safety=4,
       vibes=["Ancient ruins", "Food", "Art", "Piazzas"],
       high=[12, 14, 17, 20, 25, 29, 32, 32, 27, 22, 16, 13],
       low=[3, 4, 6, 9, 13, 17, 20, 20, 16, 12, 8, 4],
       rain=[2, 2, 2, 2, 2, 1, 0, 1, 2, 2, 2, 2]),
    _d("Amalfi", "Italy", 40.634, 14.6027, "EUR", 170,
       best=[5, 6, 9, 10], peak=[7, 8], safety=4,
       vibes=["Coast", "Lemon groves", "Boats", "Food"],
       high=[13, 13, 16, 19, 24, 28, 31, 31, 27, 22, 17, 14],
       low=[6, 6, 8, 11, 15, 19, 22, 22, 18, 14, 10, 7],
       rain=[2, 2, 2, 2, 1, 1, 0, 0, 2, 2, 2, 2]),
    _d("Lisbon", "Portugal", 38.7223, -9.1393, "EUR", 105,
       best=[4, 5, 6, 9, 10], peak=[7, 8], safety=5,
       vibes=["Trams", "Coast", "Tiles", "Nightlife"],
       high=[15, 16, 18, 20, 23, 26, 29, 29, 26, 22, 18, 15],
       low=[8, 9, 10, 12, 14, 17, 19, 19, 18, 15, 11, 9],
       rain=[3, 2, 2, 2, 1, 1, 0, 0, 1, 2, 3, 3]),
    _d("Barcelona", "Spain", 41.3874, 2.1686, "EUR", 130,
       best=[5, 6, 9, 10], peak=[6, 7, 8], safety=4,
       vibes=["Architecture", "Beaches", "Food", "Nightlife"],
       high=[14, 15, 17, 20, 24, 28, 31, 31, 27, 23, 18, 15],
       low=[5, 6, 8, 11, 15, 19, 22, 22, 19, 15, 10, 7],
       rain=[2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2]),
    _d("Paris", "France", 48.8566, 2.3522, "EUR", 150,
       best=[4, 5, 6, 9, 10], peak=[6, 7, 8], safety=4,
       vibes=["Museums", "Cafés", "Architecture", "Fashion"],
       high=[7, 8, 12, 16, 20, 23, 26, 26, 21, 16, 11, 8],
       low=[2, 2, 4, 7, 11, 14, 16, 16, 13, 9, 5, 3],
       rain=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
    _d("London", "United Kingdom", 51.5072, -0.1276, "GBP", 165,
       best=[5, 6, 9], peak=[6, 7, 8], safety=4,
       vibes=["Museums", "Theatre", "Parks", "Pubs"],
       high=[8, 9, 11, 14, 18, 21, 23, 23, 20, 16, 11, 8],
       low=[3, 3, 4, 6, 9, 12, 14, 14, 12, 9, 6, 3],
       rain=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
    _d("Reykjavík", "Iceland", 64.1466, -21.9426, "ISK", 190,
       best=[6, 7, 8, 9], peak=[7, 8], safety=5,
       vibes=["Waterfalls", "Lava fields", "Northern lights", "Hot springs"],
       high=[2, 2, 3, 6, 9, 12, 14, 13, 11, 7, 4, 2],
       low=[-3, -3, -2, 1, 4, 7, 9, 9, 7, 3, 0, -2],
       rain=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
    _d("Marrakech", "Morocco", 31.6295, -7.9811, "MAD", 95,
       best=[3, 4, 5, 10, 11], peak=[3, 4, 10], safety=4,
       vibes=["Souks", "Riads", "Desert", "Spices"],
       high=[18, 20, 23, 26, 30, 35, 38, 38, 33, 28, 23, 19],
       low=[6, 8, 10, 13, 16, 20, 22, 22, 19, 15, 11, 7],
       rain=[2, 2, 1, 1, 0, 0, 0, 0, 0, 1, 2, 2]),
    _d("Istanbul", "Turkey", 41.0082, 28.9784, "TRY", 90,
       best=[4, 5, 9, 10], peak=[6, 7, 8], safety=4,
       vibes=["Bazaars", "Mosques", "Ferries", "Food"],
       high=[9, 10, 12, 17, 22, 27, 29, 29, 25, 20, 15, 11],
       low=[3, 3, 5, 9, 13, 18, 21, 21, 17, 13, 8, 5],
       rain=[3, 2, 2, 2, 1, 1, 1, 1, 1, 2, 2, 3]),
    _d("Dubai", "United Arab Emirates", 25.2048, 55.2708, "AED", 190,
       best=[11, 12, 1, 2, 3], peak=[12, 1, 2], safety=5,
       vibes=["Skyscrapers", "Desert", "Beaches", "Shopping"],
       high=[24, 26, 30, 35, 39, 41, 42, 42, 39, 35, 30, 26],
       low=[15, 17, 20, 23, 27, 29, 31, 31, 28, 24, 20, 17],
       rain=[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    _d("Petra", "Jordan", 30.3285, 35.4444, "JOD", 105,
       best=[3, 4, 5, 10, 11], peak=[3, 4, 10], safety=4,
       vibes=["Rose city", "Ancient ruins", "Desert", "Hiking"],
       high=[14, 17, 21, 26, 30, 33, 35, 35, 32, 27, 21, 16],
       low=[3, 5, 8, 12, 16, 19, 21, 21, 18, 14, 9, 5],
       rain=[1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1]),
    _d("New Delhi", "India", 28.6139, 77.209, "INR", 55,
       best=[2, 3, 10, 11], peak=[11, 12, 1, 2], safety=3,
       vibes=["Street food", "Mughal heritage", "Markets", "Temples"],
       high=[21, 24, 30, 37, 40, 39, 35, 33, 33, 31, 27, 22],
       low=[8, 11, 16, 22, 27, 29, 27, 26, 24, 19, 13, 9],
       rain=[1, 1, 1, 1, 1, 3, 3, 3, 2, 1, 0, 1]),
    _d("Jaipur", "India", 26.9124, 75.7873, "INR", 50,
       best=[2, 3, 10, 11], peak=[11, 12, 1, 2], safety=3,
       vibes=["Palaces", "Pink city", "Markets", "Forts"],
       high=[22, 25, 31, 37, 40, 39, 34, 32, 33, 31, 27, 23],
       low=[8, 11, 16, 22, 27, 29, 27, 25, 24, 19, 13, 9],
       rain=[1, 1, 1, 1, 1, 2, 3, 3, 2, 1, 0, 1]),
    _d("Bangkok", "Thailand", 13.7563, 100.5018, "THB", 85,
       best=[11, 12, 1, 2], peak=[12, 1, 2], safety=4,
       vibes=["Street food", "Temples", "Nightlife", "Markets"],
       high=[32, 33, 34, 35, 34, 33, 33, 32, 32, 32, 31, 31],
       low=[22, 24, 25, 26, 26, 26, 25, 25, 25, 24, 23, 21],
       rain=[0, 1, 1, 2, 3, 3, 3, 3, 3, 2, 1, 0]),
    _d("Bali", "Indonesia", -8.4095, 115.1889, "IDR", 75,
       best=[4, 5, 6, 9, 10], peak=[7, 8], safety=4,
       vibes=["Beaches", "Temples", "Rice terraces", "Surf"],
       high=[31, 31, 31, 32, 31, 30, 29, 29, 30, 31, 31, 31],
       low=[24, 24, 24, 24, 23, 22, 22, 22, 23, 24, 24, 24],
       rain=[3, 3, 2, 1, 1, 1, 0, 0, 1, 2, 3, 3]),
    _d("Singapore", "Singapore", 1.3521, 103.8198, "SGD", 185,
       best=[2, 3, 6, 7, 8], peak=[6, 7, 12], safety=5,
       vibes=["Skylines", "Hawker food", "Gardens", "Shopping"],
       high=[30, 31, 31, 32, 32, 31, 31, 31, 31, 31, 31, 30],
       low=[24, 24, 25, 25, 25, 25, 25, 25, 25, 25, 24, 24],
       rain=[3, 2, 3, 3, 2, 2, 2, 2, 3, 3, 3, 3]),
    _d("Hanoi", "Vietnam", 21.0278, 105.8342, "VND", 60,
       best=[3, 4, 10, 11], peak=[10, 11, 12], safety=4,
       vibes=["Old quarter", "Street food", "Lakes", "Coffee"],
       high=[19, 20, 23, 27, 31, 33, 33, 32, 31, 28, 25, 21],
       low=[13, 14, 17, 21, 24, 26, 26, 26, 25, 22, 18, 15],
       rain=[1, 1, 2, 2, 3, 3, 3, 3, 2, 1, 1, 1]),
    _d("Seoul", "South Korea", 37.5665, 126.978, "KRW", 130,
       best=[4, 5, 9, 10], peak=[5, 7, 8, 10], safety=5,
       vibes=["Palaces", "Cafés", "Shopping", "Street food"],
       high=[2, 5, 11, 18, 23, 27, 29, 30, 26, 20, 12, 5],
       low=[-6, -4, 2, 8, 13, 18, 22, 22, 17, 10, 3, -3],
       rain=[1, 1, 2, 2, 2, 3, 3, 3, 2, 1, 1, 1]),
    _d("Cape Town", "South Africa", -33.9249, 18.4241, "ZAR", 90,
       best=[11, 12, 1, 2, 3], peak=[12, 1, 2], safety=3,
       vibes=["Table Mountain", "Coast", "Wine", "Penguins"],
       high=[26, 26, 25, 22, 20, 18, 17, 18, 19, 22, 24, 25],
       low=[16, 16, 15, 12, 10, 8, 7, 8, 9, 11, 13, 15],
       rain=[1, 1, 1, 2, 2, 3, 3, 2, 2, 1, 1, 1]),
    _d("Sydney", "Australia", -33.8688, 151.2093, "AUD", 145,
       best=[3, 4, 5, 9, 10, 11], peak=[12, 1, 2], safety=5,
       vibes=["Harbour", "Beaches", "Coffee", "Opera House"],
       high=[26, 26, 25, 23, 20, 18, 17, 18, 20, 22, 24, 25],
       low=[19, 19, 18, 15, 12, 10, 9, 10, 12, 14, 16, 18],
       rain=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
    _d("Queenstown", "New Zealand", -45.0312, 168.6626, "NZD", 150,
       best=[3, 4, 9, 10, 11], peak=[7, 8], safety=5,
       vibes=["Alpine lakes", "Adventure", "Skiing", "Hiking"],
       high=[22, 22, 19, 15, 11, 8, 7, 9, 13, 16, 18, 20],
       low=[10, 10, 8, 5, 2, -1, -2, 0, 3, 5, 7, 9],
       rain=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
    _d("New York", "United States", 40.7128, -74.006, "USD", 200,
       best=[4, 5, 6, 9, 10], peak=[6, 7, 8, 12], safety=4,
       vibes=["Skylines", "Museums", "Theatre", "Food"],
       high=[4, 6, 11, 17, 22, 27, 29, 28, 25, 18, 12, 7],
       low=[-3, -1, 3, 8, 13, 18, 21, 21, 17, 11, 6, 1],
       rain=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
    _d("Mexico City", "Mexico", 19.4326, -99.1332, "MXN", 85,
       best=[3, 4, 11, 12], peak=[11, 12, 3, 4], safety=3,
       vibes=["Museums", "Street food", "Markets", "Pyramids"],
       high=[22, 24, 26, 27, 26, 25, 23, 23, 23, 22, 22, 21],
       low=[7, 8, 10, 12, 13, 13, 12, 12, 12, 11, 9, 8],
       rain=[0, 1, 1, 2, 3, 3, 3, 3, 3, 2, 1, 0]),
    _d("Cusco", "Peru", -13.5319, -71.9675, "PEN", 75,
       best=[5, 6, 7, 8, 9], peak=[6, 7, 8], safety=3,
       vibes=["Inca ruins", "Andes", "Markets", "Hiking"],
       high=[19, 19, 19, 20, 20, 19, 19, 20, 21, 21, 21, 20],
       low=[7, 7, 7, 6, 4, 2, 1, 2, 4, 6, 7, 7],
       rain=[3, 3, 3, 2, 1, 0, 0, 0, 1, 2, 2, 3]),
    _d("Patagonia", "Chile", -50.9423, -73.4068, "CLP", 95,
       best=[11, 12, 1, 2, 3], peak=[12, 1, 2], safety=4,
       vibes=["Glaciers", "Hiking", "Mountains", "Wilderness"],
       high=[14, 14, 12, 9, 6, 4, 3, 5, 8, 11, 13, 14],
       low=[6, 6, 4, 2, 0, -2, -3, -1, 1, 3, 5, 6],
       rain=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
    _d("Banff", "Canada", 51.1784, -115.5708, "CAD", 160,
       best=[6, 7, 8, 9], peak=[7, 8], safety=5,
       vibes=["Turquoise lakes", "Rockies", "Hiking", "Skiing"],
       high=[-3, 1, 6, 11, 16, 20, 23, 22, 17, 10, 3, -2],
       low=[-12, -9, -5, -1, 4, 8, 10, 9, 5, 0, -6, -11],
       rain=[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
]

_BY_KEY: Dict[str, Dict[str, Any]] = {}
for _entry in DESTINATIONS:
    _BY_KEY[_entry["name"].strip().lower()] = _entry
    _BY_KEY[_entry["country"].strip().lower()] = _entry
    _BY_KEY[f"{_entry['name'].strip().lower()}, {_entry['country'].strip().lower()}"] = _entry


def list_destinations() -> List[Dict[str, Any]]:
    """Public catalog rows for pickers (no climate arrays)."""
    return [
        {
            "name": d["name"],
            "country": d["country"],
            "lat": d["lat"],
            "lng": d["lng"],
            "currency": d["currency"],
            "vibes": list(d["vibes"]),
        }
        for d in DESTINATIONS
    ]


def find_destination(query: str) -> Optional[Dict[str, Any]]:
    """Resolve a free-text place to a catalog entry. Tries exact and first comma part."""
    if not query:
        return None
    normalized = " ".join(query.strip().lower().split())
    if not normalized:
        return None
    if normalized in _BY_KEY:
        return _BY_KEY[normalized]
    parts = [p.strip() for p in normalized.split(",") if p.strip()]
    # Only match the city part ("Kyoto, Japan" -> Kyoto). Never resolve an
    # arbitrary "Somewhere, Chile" to a different city just because the country
    # name appears in the atlas.
    if len(parts) >= 2:
        joined = f"{parts[0]}, {parts[1]}"
        if joined in _BY_KEY:
            return _BY_KEY[joined]
    if parts and parts[0] in _BY_KEY:
        return _BY_KEY[parts[0]]
    return None
