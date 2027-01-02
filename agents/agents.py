from typing import List,Dict,Any,Optional,Annotated,TypedDict
import warnings
# Suppress the deprecated langchain.verbose warning from langchain_core
warnings.filterwarnings("ignore", category=UserWarning, message=".*Importing verbose from langchain root module.*")
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage, BaseMessage
from langgraph.graph import StateGraph,END
import json
import re
import time
from datetime import datetime
from langchain_openai import ChatOpenAI
from ddgs import DDGS
from config.langgraph_config import LangGraphConfig as config
from config.api_config import api_config
import requests
import threading

# Generic retry logic for capacity / rate-limit errors (429, 503, etc.)
def is_rate_limit_error(exception):
    """Check if the error is a rate limit or capacity error that should trigger a retry or fallback."""
    error_str = str(exception).lower()
    return any(phrase in error_str for phrase in [
        "ratelimit", "rate limit", "slow down", "429", "503",
        "capacity", "overloaded", "over load", "high load",
        "service unavailable", "try again", "too many requests",
        "temporarily unavailable", "server busy"
    ])

def _safe_message_content(message: Any) -> str:
    """Convert a LangChain message (or any object) into a displayable string."""
    if message is None:
        return ""
    
    # If it has a content attribute (Common for LangChain messages)
    content = getattr(message, "content", None)
    
    if content is not None:
        # If content is a list (e.g., Gemini multi-modal/structured content)
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict) and "text" in part:
                    text_parts.append(part["text"])
            return "".join(text_parts)
        return str(content)
        
    # Fallback to string representation if no content attribute found
    return str(message)

def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort JSON parser for model outputs, handling markdown and extra text."""
    if not text or not isinstance(text, str):
        return None
    
    # Strip whitespace
    text = text.strip()
    
    # Try direct parse
    try:
        return json.loads(text)
    except Exception:
        pass

    # Try cleaning markdown code block markers
    try:
        cleaned = text
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        return json.loads(cleaned)
    except Exception:
        pass

    # Try extraction with regex - greedy match handles nested structures correctly
    try:
        json_match = re.search(r'(\{.*\})', text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))
    except Exception:
        pass

    # Try extracting a top-level JSON array (e.g. day-completion responses)
    try:
        arr_match = re.search(r'(\[.*\])', text, re.DOTALL)
        if arr_match:
            return json.loads(arr_match.group(1))
    except Exception:
        pass

    return None


def _normalize_weather_data(parsed: Any, destination: str, travel_dates: str) -> Dict[str, Any]:
    # Ensure it's a dict
    if not isinstance(parsed, dict):
        parsed = {}
    
    # Standardize values / handle camelCase
    destination_val = parsed.get("destination") or destination
    travel_dates_val = parsed.get("travel_dates") or travel_dates
    
    # extract temperature_c
    temp_c = parsed.get("temperature_c") or parsed.get("temperature")
    if not isinstance(temp_c, dict):
        temp_c = {}
        
    expected_low = temp_c.get("expected_low")
    if expected_low is None:
        expected_low = temp_c.get("expectedLow") or temp_c.get("low") or temp_c.get("min")
        
    expected_high = temp_c.get("expected_high")
    if expected_high is None:
        expected_high = temp_c.get("expectedHigh") or temp_c.get("high") or temp_c.get("max")
        
    typical_range = temp_c.get("typical_range")
    if typical_range is None:
        typical_range = temp_c.get("typicalRange") or temp_c.get("range")
        
    notes = temp_c.get("notes")
    if notes is None:
        notes = temp_c.get("note") or temp_c.get("description")
        
    conditions_summary = parsed.get("conditions_summary")
    if conditions_summary is None:
        conditions_summary = parsed.get("conditionsSummary") or parsed.get("conditions") or parsed.get("summary")
        
    best_times = parsed.get("best_times")
    if best_times is None:
        best_times = parsed.get("bestTimes") or parsed.get("best_time") or []
        
    activity_suggestions = parsed.get("activity_suggestions")
    if activity_suggestions is None:
        activity_suggestions = parsed.get("activitySuggestions") or parsed.get("activities") or []
        
    packing = parsed.get("packing") or parsed.get("packing_list") or []

    # If expected_high/low are still missing or invalid, generate reasonable defaults
    try:
        if expected_low is not None:
            expected_low = float(expected_low)
    except (ValueError, TypeError):
        expected_low = None
        
    try:
        if expected_high is not None:
            expected_high = float(expected_high)
    except (ValueError, TypeError):
        expected_high = None
        
    if expected_low is None or expected_high is None:
        # Default fallback
        expected_low = 12.0
        expected_high = 22.0
        dest_lower = destination.lower()
        if "kyoto" in dest_lower or "tokyo" in dest_lower or "japan" in dest_lower:
            if "spring" in (travel_dates_val or "").lower():
                expected_low = 10.0
                expected_high = 20.0
            elif "summer" in (travel_dates_val or "").lower():
                expected_low = 22.0
                expected_high = 31.0
            elif "autumn" in (travel_dates_val or "").lower() or "fall" in (travel_dates_val or "").lower():
                expected_low = 12.0
                expected_high = 21.0
            elif "winter" in (travel_dates_val or "").lower():
                expected_low = 2.0
                expected_high = 10.0
                
    if not typical_range:
        typical_range = f"{int(expected_low)}°C - {int(expected_high)}°C"
        
    if not notes:
        notes = f"Ideal weather conditions expected during {travel_dates_val}."
        
    if not conditions_summary:
        conditions_summary = "Pleasant weather with clear to partly cloudy skies."
        
    if not isinstance(best_times, list):
        best_times = [str(best_times)] if best_times else ["Morning", "Afternoon"]
        
    if not isinstance(activity_suggestions, list):
        activity_suggestions = [str(activity_suggestions)] if activity_suggestions else ["Sightseeing", "Walking tours"]
        
    if not isinstance(packing, list):
        packing = [str(packing)] if packing else ["Layered clothing", "Comfortable walking shoes"]
        
    return {
        "destination": destination_val,
        "travel_dates": travel_dates_val,
        "temperature_c": {
            "expected_low": expected_low,
            "expected_high": expected_high,
            "typical_range": typical_range,
            "notes": notes
        },
        "conditions_summary": conditions_summary,
        "best_times": best_times,
        "activity_suggestions": activity_suggestions,
        "packing": packing
    }


def _normalize_local_expert_data(parsed: Any, destination: str) -> Dict[str, Any]:
    if not isinstance(parsed, dict):
        parsed = {}
        
    summary = parsed.get("summary")
    if not summary:
        summary = f"Gathering contemporary cultural nuances, unwritten customs, and heritage secrets for {destination} to enhance your perspective."
        
    def get_section(key: str, default_title: str) -> Dict[str, Any]:
        sec = parsed.get(key)
        if not isinstance(sec, dict):
            sec = {}
        title = sec.get("title") or default_title
        insights = sec.get("insights") or sec.get("details") or sec.get("points")
        if not isinstance(insights, list):
            insights = [str(insights)] if insights else []
        return {"title": title, "insights": insights}
        
    sensory = parsed.get("sensory_profile") or parsed.get("sensory")
    if not isinstance(sensory, dict):
        sensory = {}
    sensory_title = sensory.get("title") or "Sensory Signature"
    scents = sensory.get("scents") or sensory.get("scent") or []
    if not isinstance(scents, list):
        scents = [str(scents)] if scents else []
    sounds = sensory.get("sounds") or sensory.get("sound") or []
    if not isinstance(sounds, list):
        sounds = [str(sounds)] if sounds else []
    colors = sensory.get("colors") or sensory.get("color") or []
    if not isinstance(colors, list):
        colors = [str(colors)] if colors else []
        
    # Standard fallbacks for Kyoto if parsing or LLM fails
    if not scents and "kyoto" in destination.lower():
        scents = ["Incense wood in ancient temples", "Damp moss after mountain rain", "Roasted green tea (Hojicha) from traditional shops"]
    if not sounds and "kyoto" in destination.lower():
        sounds = ["Clack of wooden Geta shoes on stone pathways", "Distant resonance of temple bells", "Gentle murmur of the Kamogawa river"]
    if not colors and "kyoto" in destination.lower():
        colors = ["Moss Green (#3D5230)", "Vermilion (#E60012)", "Ink Black (#1C1C1C)"]
        
    return {
        "summary": summary,
        "contemporary_behaviors": get_section("contemporary_behaviors", "Living Rhythms & Emerging Trends"),
        "unwritten_customs": get_section("unwritten_customs", "Unwritten Social Codes & Customs"),
        "folklore_heritage": get_section("folklore_heritage", "Folklore, Beliefs & Hidden Heritage"),
        "sensory_profile": {
            "title": sensory_title,
            "scents": scents or ["Local herbal scents", "Damp morning air"],
            "sounds": sounds or ["Distant street chatter", "Traditional music notes"],
            "colors": colors or ["Earthy brown (#8B5A2B)", "Warm sand (#D2B48C)"]
        },
        "guidebook_vs_reality": get_section("guidebook_vs_reality", "Guidebook Expectations vs. Modern Reality"),
        "authenticity_signals": get_section("authenticity_signals", "Living Authenticity Signals")
    }


# Currency mapping: destination keyword -> (symbol, code, name)
_CURRENCY_MAP = {
    # Europe
    "paris": ("€", "EUR", "Euro"),
    "france": ("€", "EUR", "Euro"),
    "london": ("£", "GBP", "British Pound"),
    "uk": ("£", "GBP", "British Pound"),
    "england": ("£", "GBP", "British Pound"),
    "scotland": ("£", "GBP", "British Pound"),
    "rome": ("€", "EUR", "Euro"),
    "italy": ("€", "EUR", "Euro"),
    "florence": ("€", "EUR", "Euro"),
    "venice": ("€", "EUR", "Euro"),
    "amsterdam": ("€", "EUR", "Euro"),
    "netherlands": ("€", "EUR", "Euro"),
    "berlin": ("€", "EUR", "Euro"),
    "germany": ("€", "EUR", "Euro"),
    "munich": ("€", "EUR", "Euro"),
    "barcelona": ("€", "EUR", "Euro"),
    "spain": ("€", "EUR", "Euro"),
    "madrid": ("€", "EUR", "Euro"),
    "lisbon": ("€", "EUR", "Euro"),
    "portugal": ("€", "EUR", "Euro"),
    "porto": ("€", "EUR", "Euro"),
    "seville": ("€", "EUR", "Euro"),
    "sevilla": ("€", "EUR", "Euro"),
    "valencia": ("€", "EUR", "Euro"),
    "granada": ("€", "EUR", "Euro"),
    "faro": ("€", "EUR", "Euro"),
    "milan": ("€", "EUR", "Euro"),
    "naples": ("€", "EUR", "Euro"),
    "nice": ("€", "EUR", "Euro"),
    "lyon": ("€", "EUR", "Euro"),
    "marseille": ("€", "EUR", "Euro"),
    "frankfurt": ("€", "EUR", "Euro"),
    "brussels": ("€", "EUR", "Euro"),
    "belgium": ("€", "EUR", "Euro"),
    "salzburg": ("€", "EUR", "Euro"),
    "edinburgh": ("£", "GBP", "British Pound"),
    "hiroshima": ("¥", "JPY", "Japanese Yen"),
    "nara": ("¥", "JPY", "Japanese Yen"),
    "fukuoka": ("¥", "JPY", "Japanese Yen"),
    "sapporo": ("¥", "JPY", "Japanese Yen"),
    "busan": ("₩", "KRW", "South Korean Won"),
    "athens": ("€", "EUR", "Euro"),
    "greece": ("€", "EUR", "Euro"),
    "santorini": ("€", "EUR", "Euro"),
    "zurich": ("CHF", "CHF", "Swiss Franc"),
    "switzerland": ("CHF", "CHF", "Swiss Franc"),
    "vienna": ("€", "EUR", "Euro"),
    "austria": ("€", "EUR", "Euro"),
    "prague": ("CZK", "CZK", "Czech Koruna"),
    "czech": ("CZK", "CZK", "Czech Koruna"),
    "budapest": ("HUF", "HUF", "Hungarian Forint"),
    "hungary": ("HUF", "HUF", "Hungarian Forint"),
    "copenhagen": ("kr", "DKK", "Danish Krone"),
    "denmark": ("kr", "DKK", "Danish Krone"),
    "stockholm": ("kr", "SEK", "Swedish Krona"),
    "sweden": ("kr", "SEK", "Swedish Krona"),
    "oslo": ("kr", "NOK", "Norwegian Krone"),
    "norway": ("kr", "NOK", "Norwegian Krone"),
    "dublin": ("€", "EUR", "Euro"),
    "ireland": ("€", "EUR", "Euro"),
    "moscow": ("₽", "RUB", "Russian Ruble"),
    "russia": ("₽", "RUB", "Russian Ruble"),
    "istanbul": ("₺", "TRY", "Turkish Lira"),
    "turkey": ("₺", "TRY", "Turkish Lira"),
    "croatia": ("€", "EUR", "Euro"),
    "split": ("€", "EUR", "Euro"),
    # Asia
    "tokyo": ("¥", "JPY", "Japanese Yen"),
    "japan": ("¥", "JPY", "Japanese Yen"),
    "kyoto": ("¥", "JPY", "Japanese Yen"),
    "osaka": ("¥", "JPY", "Japanese Yen"),
    "hokkaido": ("¥", "JPY", "Japanese Yen"),
    "beijing": ("¥", "CNY", "Chinese Yuan"),
    "china": ("¥", "CNY", "Chinese Yuan"),
    "shanghai": ("¥", "CNY", "Chinese Yuan"),
    "chengdu": ("¥", "CNY", "Chinese Yuan"),
    "hong kong": ("HK$", "HKD", "Hong Kong Dollar"),
    "taiwan": ("NT$", "TWD", "Taiwan Dollar"),
    "taipei": ("NT$", "TWD", "Taiwan Dollar"),
    "bangkok": ("฿", "THB", "Thai Baht"),
    "thailand": ("฿", "THB", "Thai Baht"),
    "phuket": ("฿", "THB", "Thai Baht"),
    "chiang mai": ("฿", "THB", "Thai Baht"),
    "bali": ("Rp", "IDR", "Indonesian Rupiah"),
    "indonesia": ("Rp", "IDR", "Indonesian Rupiah"),
    "singapore": ("S$", "SGD", "Singapore Dollar"),
    "kuala lumpur": ("RM", "MYR", "Malaysian Ringgit"),
    "malaysia": ("RM", "MYR", "Malaysian Ringgit"),
    "manila": ("₱", "PHP", "Philippine Peso"),
    "philippines": ("₱", "PHP", "Philippine Peso"),
    "seoul": ("₩", "KRW", "South Korean Won"),
    "korea": ("₩", "KRW", "South Korean Won"),
    "india": ("₹", "INR", "Indian Rupee"),
    "delhi": ("₹", "INR", "Indian Rupee"),
    "mumbai": ("₹", "INR", "Indian Rupee"),
    "jaipur": ("₹", "INR", "Indian Rupee"),
    "goa": ("₹", "INR", "Indian Rupee"),
    "munnar": ("₹", "INR", "Indian Rupee"),
    "kerala": ("₹", "INR", "Indian Rupee"),
    "kochi": ("₹", "INR", "Indian Rupee"),
    "cochin": ("₹", "INR", "Indian Rupee"),
    "varanasi": ("₹", "INR", "Indian Rupee"),
    "agra": ("₹", "INR", "Indian Rupee"),
    "udaipur": ("₹", "INR", "Indian Rupee"),
    "rishikesh": ("₹", "INR", "Indian Rupee"),
    "ladakh": ("₹", "INR", "Indian Rupee"),
    "kashmir": ("₹", "INR", "Indian Rupee"),
    "himachal": ("₹", "INR", "Indian Rupee"),
    "manali": ("₹", "INR", "Indian Rupee"),
    "shimla": ("₹", "INR", "Indian Rupee"),
    "darjeeling": ("₹", "INR", "Indian Rupee"),
    "ooty": ("₹", "INR", "Indian Rupee"),
    "coorg": ("₹", "INR", "Indian Rupee"),
    "pondicherry": ("₹", "INR", "Indian Rupee"),
    "hampi": ("₹", "INR", "Indian Rupee"),
    "andaman": ("₹", "INR", "Indian Rupee"),
    "bangalore": ("₹", "INR", "Indian Rupee"),
    "bengaluru": ("₹", "INR", "Indian Rupee"),
    "chennai": ("₹", "INR", "Indian Rupee"),
    "hyderabad": ("₹", "INR", "Indian Rupee"),
    "kolkata": ("₹", "INR", "Indian Rupee"),
    "hanoi": ("₫", "VND", "Vietnamese Dong"),
    "vietnam": ("₫", "VND", "Vietnamese Dong"),
    "ho chi minh": ("₫", "VND", "Vietnamese Dong"),
    "cambodia": ("៛", "KHR", "Cambodian Riel"),
    "phnom penh": ("៛", "KHR", "Cambodian Riel"),
    "nepal": ("NPR", "NPR", "Nepalese Rupee"),
    "sri lanka": ("Rs", "LKR", "Sri Lankan Rupee"),
    # Middle East
    "dubai": ("د.إ", "AED", "UAE Dirham"),
    "uae": ("د.إ", "AED", "UAE Dirham"),
    "abu dhabi": ("د.إ", "AED", "UAE Dirham"),
    "qatar": ("QR", "QAR", "Qatari Riyal"),
    "doha": ("QR", "QAR", "Qatari Riyal"),
    "saudi arabia": ("﷼", "SAR", "Saudi Riyal"),
    "riyadh": ("﷼", "SAR", "Saudi Riyal"),
    "oman": ("ر.ع", "OMR", "Omani Rial"),
    "bahrain": ("BD", "BHD", "Bahraini Dinar"),
    "israel": ("₪", "ILS", "Israeli Shekel"),
    "tel aviv": ("₪", "ILS", "Israeli Shekel"),
    "jordan": ("JD", "JOD", "Jordanian Dinar"),
    # Oceania
    "sydney": ("A$", "AUD", "Australian Dollar"),
    "australia": ("A$", "AUD", "Australian Dollar"),
    "melbourne": ("A$", "AUD", "Australian Dollar"),
    "gold coast": ("A$", "AUD", "Australian Dollar"),
    "new zealand": ("NZ$", "NZD", "New Zealand Dollar"),
    "auckland": ("NZ$", "NZD", "New Zealand Dollar"),
    "queenstown": ("NZ$", "NZD", "New Zealand Dollar"),
    # Americas
    "new york": ("$", "USD", "US Dollar"),
    "los angeles": ("$", "USD", "US Dollar"),
    "san francisco": ("$", "USD", "US Dollar"),
    "miami": ("$", "USD", "US Dollar"),
    "las vegas": ("$", "USD", "US Dollar"),
    "chicago": ("$", "USD", "US Dollar"),
    "canada": ("C$", "CAD", "Canadian Dollar"),
    "toronto": ("C$", "CAD", "Canadian Dollar"),
    "vancouver": ("C$", "CAD", "Canadian Dollar"),
    "mexico": ("MX$", "MXN", "Mexican Peso"),
    "cancun": ("MX$", "MXN", "Mexican Peso"),
    "playa del carmen": ("MX$", "MXN", "Mexican Peso"),
    "brazil": ("R$", "BRL", "Brazilian Real"),
    "rio de janeiro": ("R$", "BRL", "Brazilian Real"),
    "sao paulo": ("R$", "BRL", "Brazilian Real"),
    "argentina": ("$", "ARS", "Argentine Peso"),
    "buenos aires": ("$", "ARS", "Argentine Peso"),
    "peru": ("S/", "PEN", "Peruvian Sol"),
    "lima": ("S/", "PEN", "Peruvian Sol"),
    "cuzco": ("S/", "PEN", "Peruvian Sol"),
    "colombia": ("COL$", "COP", "Colombian Peso"),
    "bogota": ("COL$", "COP", "Colombian Peso"),
    "cartagena": ("COL$", "COP", "Colombian Peso"),
    "chile": ("CL$", "CLP", "Chilean Peso"),
    "santiago": ("CL$", "CLP", "Chilean Peso"),
    "costa rica": ("₡", "CRC", "Costa Rican Colón"),
    "caribbean": ("$", "USD", "US Dollar"),
    "cuba": ("CUC", "CUC", "Cuban Peso"),
    # Africa
    "cape town": ("R", "ZAR", "South African Rand"),
    "south africa": ("R", "ZAR", "South African Rand"),
    "johannesburg": ("R", "ZAR", "South African Rand"),
    "cairo": ("E£", "EGP", "Egyptian Pound"),
    "egypt": ("E£", "EGP", "Egyptian Pound"),
    "marrakech": ("د.م.", "MAD", "Moroccan Dirham"),
    "morocco": ("د.م.", "MAD", "Moroccan Dirham"),
    "kenya": ("KSh", "KES", "Kenyan Shilling"),
    "nairobi": ("KSh", "KES", "Kenyan Shilling"),
    "tanzania": ("TSh", "TZS", "Tanzanian Shilling"),
    "zanzibar": ("TSh", "TZS", "Tanzanian Shilling"),
    "ethiopia": ("Br", "ETB", "Ethiopian Birr"),
    "accra": ("GH₵", "GHS", "Ghanaian Cedi"),
    "ghana": ("GH₵", "GHS", "Ghanaian Cedi"),
    # Default
    "usa": ("$", "USD", "US Dollar"),
    "united states": ("$", "USD", "US Dollar"),
}

# Budget tier -> approximate price ranges per day per person in USD (used as fallback reference)
_BUDGET_TIERS = {
    "Essential": (50, 100),
    "Premier": (150, 300),
    "Elite": (300, 600),
    "Legendary": (600, 1500),
}

# Approximate USD to local currency multipliers (rough, for fallback pricing)
_USD_TO_LOCAL_APPROX = {
    "EUR": 0.92, "GBP": 0.79, "CHF": 0.88, "JPY": 150.0, "CNY": 7.25,
    "HKD": 7.82, "TWD": 32.0, "THB": 35.0, "IDR": 15800.0, "SGD": 1.35,
    "MYR": 4.70, "PHP": 56.0, "KRW": 1350.0, "INR": 83.5, "VND": 24500.0,
    "KHR": 4100.0, "LKR": 310.0, "NPR": 133.5,
    "AED": 3.67, "QAR": 3.64, "SAR": 3.75, "OMR": 0.385, "BHD": 0.376,
    "ILS": 3.65, "JOD": 0.709,
    "AUD": 1.55, "NZD": 1.68,
    "CAD": 1.36, "MXN": 17.0, "BRL": 5.0, "ARS": 350.0,
    "PEN": 3.70, "COP": 3950.0, "CLP": 920.0, "CRC": 520.0, "CUC": 1.0,
    "ZAR": 18.5, "EGP": 48.0, "MAD": 10.0, "KES": 153.0, "TZS": 2500.0,
    "ETB": 56.0, "GHS": 15.5, "DKK": 6.85, "SEK": 10.5, "NOK": 10.8,
    "CZK": 23.0, "HUF": 360.0, "TRY": 32.5, "RUB": 92.0, "RSD": 108.0,
}


def _get_currency_for_destination(destination: str) -> tuple:
    """Return (symbol, code, name) for the destination's local currency.
    Falls back to USD if no match is found."""
    dest_lower = destination.lower()
    # Try longest match first to handle multi-word destinations
    for key in sorted(_CURRENCY_MAP.keys(), key=len, reverse=True):
        if key in dest_lower:
            return _CURRENCY_MAP[key]
    return ("$", "USD", "US Dollar")


# Approximate city coordinates for inter-city distance + mode estimates.
# Unknown cities are geocoded lazily through _city_coordinates().
_CITY_COORDS: Dict[str, tuple] = {
    "lisbon": (38.7223, -9.1393), "porto": (41.1579, -8.6291),
    "seville": (37.3891, -5.9845), "madrid": (40.4168, -3.7038),
    "barcelona": (41.3874, 2.1686), "valencia": (39.4699, -0.3763),
    "granada": (37.1773, -3.5986), "faro": (37.0194, -7.9304),
    "paris": (48.8566, 2.3522), "london": (51.5072, -0.1276),
    "edinburgh": (55.9533, -3.1883), "dublin": (53.3498, -6.2603),
    "brussels": (50.8503, 4.3517), "amsterdam": (52.3676, 4.9041),
    "berlin": (52.52, 13.405), "munich": (48.1351, 11.582),
    "zurich": (47.3769, 8.5417), "vienna": (48.2082, 16.3738),
    "prague": (50.0755, 14.4378), "budapest": (47.4979, 19.0402),
    "rome": (41.9028, 12.4964), "florence": (43.7696, 11.2558),
    "venice": (45.4408, 12.3155), "milan": (45.4642, 9.19),
    "amalfi": (40.634, 14.6027), "athens": (37.9838, 23.7275),
    "santorini": (36.4618, 25.3753), "istanbul": (41.0082, 28.9784),
    "copenhagen": (55.6761, 12.5683), "stockholm": (59.3293, 18.0686),
    "oslo": (59.9139, 10.7522), "reykjavik": (64.1466, -21.9426),
    "tokyo": (35.6762, 139.6503), "kyoto": (35.0116, 135.7681),
    "osaka": (34.6937, 135.5023), "hiroshima": (34.3853, 132.4553),
    "seoul": (37.5665, 126.978), "beijing": (39.9042, 116.4074),
    "shanghai": (31.2304, 121.4737), "hong kong": (22.3193, 114.1694),
    "taipei": (25.033, 121.5654), "bangkok": (13.7563, 100.5018),
    "singapore": (1.3521, 103.8198), "bali": (-8.4095, 115.1889),
    "kuala lumpur": (3.139, 101.6869), "hanoi": (21.0278, 105.8342),
    "manila": (14.5995, 120.9842), "new delhi": (28.6139, 77.209),
    "delhi": (28.6139, 77.209), "mumbai": (19.076, 72.8777),
    "jaipur": (26.9124, 75.7873), "dubai": (25.2048, 55.2708),
    "abu dhabi": (24.4539, 54.3773), "cairo": (30.0444, 31.2357),
    "marrakech": (31.6295, -7.9811), "petra": (30.3285, 35.4444),
    "cape town": (-33.9249, 18.4241), "nairobi": (-1.2921, 36.8219),
    "new york": (40.7128, -74.006), "boston": (42.3601, -71.0589),
    "chicago": (41.8781, -87.6298), "los angeles": (34.0522, -118.2437),
    "san francisco": (37.7749, -122.4194), "toronto": (43.6532, -79.3832),
    "vancouver": (49.2827, -123.1207), "banff": (51.1784, -115.5708),
    "mexico city": (19.4326, -99.1332), "lima": (-12.0464, -77.0428),
    "cusco": (-13.5319, -71.9675), "buenos aires": (-34.6037, -58.3816),
    "rio de janeiro": (-22.9068, -43.1729), "santiago": (-33.4489, -70.6693),
    "sydney": (-33.8688, 151.2093), "melbourne": (-37.8136, 144.9631),
    "auckland": (-36.8509, 174.7645), "queenstown": (-45.0312, 168.6626),
    "patagonia": (-50.9423, -73.4068),
}
_GEOCODE_CACHE: Dict[str, Optional[tuple]] = {}


def _stops_for_state(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalise the trip stops from the graph state."""
    raw = state.get('stops') or []
    stops: List[Dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict):
            city = str(item.get('city', '')).strip()
            try:
                days = int(item.get('days', 1))
            except (TypeError, ValueError):
                days = 1
            if city and days > 0:
                stops.append({'city': city, 'days': days})
        elif isinstance(item, str) and item.strip():
            stops.append({'city': item.strip(), 'days': 1})
    if not stops:
        destination = str(state.get('destination', '')).strip()
        try:
            duration = int(state.get('duration', 3) or 3)
        except (TypeError, ValueError):
            duration = 3
        stops = [{'city': destination, 'days': duration}] if destination else []
    return stops


def _city_coordinates(city: str) -> Optional[tuple]:
    """(lat, lng) for a city: static table first, Nominatim second."""
    key = city.strip().lower()
    if not key:
        return None
    for part in [key] + [p.strip() for p in key.split(',')]:
        if part in _CITY_COORDS:
            return _CITY_COORDS[part]
    if key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[key]
    try:
        from agents.tools.travel import geocode_place
        result = geocode_place(city)
        coords = (float(result['lat']), float(result['lng'])) if result.get('lat') and result.get('lng') else None
    except Exception:
        coords = None
    _GEOCODE_CACHE[key] = coords
    return coords


def _haversine_km(a: tuple, b: tuple) -> float:
    import math
    lat1, lng1 = map(math.radians, a)
    lat2, lng2 = map(math.radians, b)
    dlat = lat2 - lat1
    dlng = lng2 - lng1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * 6371 * math.asin(min(1.0, math.sqrt(h)))


def _format_hours(hours: float) -> str:
    if hours < 1:
        return f"{max(10, round(hours * 60))} min"
    if abs(hours - round(hours)) < 0.15:
        return f"{round(hours)} h"
    return f"{hours:.1f} h"


def _inter_city_leg(from_city: str, to_city: str, distance_km: Optional[float], budget_tier: str) -> Dict[str, Any]:
    """Default transit leg used when the LLM did not provide one, or as fields to merge."""
    tier = budget_tier if budget_tier in ('Essential', 'Premier', 'Elite', 'Legendary') else 'Premier'
    tier_mult = {'Essential': 0.7, 'Premier': 1.0, 'Elite': 1.8, 'Legendary': 3.2}[tier]
    if distance_km is None:
        mode = 'train'
        duration = 'Half a day'
        usd = 25 * tier_mult
    else:
        if distance_km < 180:
            mode = 'bus' if tier == 'Essential' else 'train'
        elif distance_km < 900:
            mode = 'train'
        else:
            mode = 'flight'
        if mode == 'flight':
            duration = _format_hours(1.0 + distance_km / 850 + 2.0)
            usd = max(60.0, distance_km * 0.11) * tier_mult
        elif mode == 'train':
            duration = _format_hours(distance_km / 110 + 0.5)
            usd = max(10.0, distance_km * {'Essential': 0.07, 'Premier': 0.12, 'Elite': 0.2, 'Legendary': 0.35}[tier])
        else:
            duration = _format_hours(distance_km / 70 + 0.5)
            usd = max(6.0, distance_km * {'Essential': 0.04, 'Premier': 0.07, 'Elite': 0.12, 'Legendary': 0.2}[tier])

    symbol, code, _ = _get_currency_for_destination(to_city)
    local = round(usd * _USD_TO_LOCAL_APPROX.get(code, 1.0))
    tips = {
        'flight': 'Book 4-8 weeks ahead for the best fare; compare the nearest regional airports.',
        'train': 'Reserve a seat in advance and arrive 15 minutes before departure.',
        'bus': 'Buy the ticket at the station or operator app and keep luggage light.',
    }
    return {
        'from_city': from_city,
        'to_city': to_city,
        'mode': mode,
        'duration': duration,
        'distance_km': round(distance_km) if distance_km is not None else None,
        'cost': f"{symbol}{local:,}",
        'currency': code,
        'currency_symbol': symbol,
        'booking_tip': tips[mode],
    }


def _build_inter_city_legs(stops: List[Dict[str, Any]], budget_tier: str) -> List[Dict[str, Any]]:
    """One transit leg for each consecutive pair of stops, in local currency."""
    legs: List[Dict[str, Any]] = []
    for first, second in zip(stops, stops[1:]):
        from_city, to_city = first['city'], second['city']
        coords_a = _city_coordinates(from_city)
        coords_b = _city_coordinates(to_city)
        distance = _haversine_km(coords_a, coords_b) if coords_a and coords_b else None
        legs.append(_inter_city_leg(from_city, to_city, distance, budget_tier))
    return legs


def _normalise_leg_mode(mode: Any) -> Optional[str]:
    value = str(mode or '').lower()
    if any(word in value for word in ('flight', 'fly', 'air')):
        return 'flight'
    if any(word in value for word in ('train', 'rail')):
        return 'train'
    if any(word in value for word in ('bus', 'coach')):
        return 'bus'
    return None


def _merge_inter_city_legs(existing: Any, stops: List[Dict[str, Any]], budget_tier: str) -> List[Dict[str, Any]]:
    """Keep LLM-provided leg details, but guarantee one leg per pair, with the
    arrival city's local currency on every leg."""
    if len(stops) < 2:
        return []
    defaults = _build_inter_city_legs(stops, budget_tier)
    provided = existing if isinstance(existing, list) else []
    merged: List[Dict[str, Any]] = []
    for index, fallback in enumerate(defaults):
        source = next(
            (leg for leg in provided if isinstance(leg, dict)
             and str(leg.get('from_city', '')).strip().lower() == fallback['from_city'].lower()
             and str(leg.get('to_city', '')).strip().lower() == fallback['to_city'].lower()),
            None,
        )
        if source is None and index < len(provided) and isinstance(provided[index], dict):
            source = provided[index]
        leg = dict(fallback)
        if source:
            mode = _normalise_leg_mode(source.get('mode'))
            if mode:
                leg['mode'] = mode
            for key in ('duration', 'booking_tip'):
                if source.get(key) and str(source[key]).strip():
                    leg[key] = str(source[key]).strip()
            cost = str(source.get('cost') or '').strip()
            if cost:
                leg['cost'] = cost
            distance = source.get('distance_km')
            if isinstance(distance, (int, float)) and distance > 0:
                leg['distance_km'] = round(distance)
        symbol, code, _ = _get_currency_for_destination(fallback['to_city'])
        leg['currency'] = code
        leg['currency_symbol'] = symbol
        # The arrival city's currency wins. If the LLM priced the leg in USD
        # for a non-USD city, use the local estimate instead.
        if code != 'USD' and ('$' in leg['cost'] or 'USD' in leg['cost']):
            leg['cost'] = fallback['cost']
        merged.append(leg)
    return merged


def _merge_itinerary_stops_and_legs(parsed: Dict[str, Any], stops: List[Dict[str, Any]], budget_tier: str) -> Dict[str, Any]:
    """Attach stop allocations, per-leg currencies and day->city mapping."""
    if not isinstance(parsed, dict):
        return parsed
    parsed['stops'] = [{'city': stop['city'], 'days': stop['days']} for stop in stops]
    parsed['legs'] = _merge_inter_city_legs(parsed.get('legs'), stops, budget_tier)
    days = sorted(
        [day for day in parsed.get('days', []) if isinstance(day, dict)],
        key=lambda day: day.get('day_number', 0) if isinstance(day.get('day_number'), int) else 0,
    )
    day_index = 0
    for stop in stops:
        for _ in range(stop['days']):
            if day_index < len(days):
                days[day_index]['city'] = stop['city']
                day_index += 1
    while day_index < len(days):
        days[day_index]['city'] = stops[-1]['city'] if stops else ''
        day_index += 1
    return parsed


def _multi_stop_fallback_days(stops: List[Dict[str, Any]], interests: List[str]) -> List[Dict[str, Any]]:
    """Template days across several cities, with continuous day numbers."""
    days: List[Dict[str, Any]] = []
    day_number = 1
    for stop in stops:
        local_days = _build_fallback_itinerary_days(stop['city'], list(range(1, stop['days'] + 1)), interests)
        for day in local_days:
            day['day_number'] = day_number
            day['day_name'] = f"Day {day_number}"
            day['city'] = stop['city']
            day_number += 1
            days.append(day)
    return days


def _format_price_range(destination: str, budget_tier: str, duration: int) -> str:
    """Generate a price_range string in the destination's local currency."""
    symbol, code, name = _get_currency_for_destination(destination)
    tier_bounds = _BUDGET_TIERS.get(budget_tier, (150, 300))
    multiplier = _USD_TO_LOCAL_APPROX.get(code, 1.0)

    low_usd = tier_bounds[0] * duration
    high_usd = tier_bounds[1] * duration

    low_local = round(low_usd * multiplier)
    high_local = round(high_usd * multiplier)

    # Format with thousand separators for readability
    low_str = f"{low_local:,}"
    high_str = f"{high_local:,}"

    return f"{symbol}{low_str} - {symbol}{high_str} {name}"


def _get_budget_cost_guide(destination: str, budget_tier: str) -> str:
    """Generate budget-specific cost guidelines for activity costs, transport, and meals.
    Returns a string with per-person cost ranges in local currency for the LLM to follow."""
    symbol, code, name = _get_currency_for_destination(destination)
    multiplier = _USD_TO_LOCAL_APPROX.get(code, 1.0)

    # Per-person daily cost ranges in USD for each budget tier
    tiers = {
        'Essential': {
            'meal_breakfast': (3, 8), 'meal_lunch': (5, 12), 'meal_dinner': (8, 18),
            'attraction_entry': (3, 15), 'local_transport': (1, 5),
            'taxi_ride': (3, 10), 'coffee_snack': (1, 3),
        },
        'Premier': {
            'meal_breakfast': (8, 20), 'meal_lunch': (15, 35), 'meal_dinner': (25, 60),
            'attraction_entry': (10, 40), 'local_transport': (3, 10),
            'taxi_ride': (8, 25), 'coffee_snack': (3, 8),
        },
        'Elite': {
            'meal_breakfast': (20, 50), 'meal_lunch': (35, 80), 'meal_dinner': (60, 150),
            'attraction_entry': (25, 80), 'local_transport': (8, 20),
            'taxi_ride': (15, 50), 'coffee_snack': (5, 15),
        },
        'Legendary': {
            'meal_breakfast': (50, 120), 'meal_lunch': (80, 200), 'meal_dinner': (150, 400),
            'attraction_entry': (50, 200), 'local_transport': (15, 40),
            'taxi_ride': (30, 100), 'coffee_snack': (10, 30),
        },
    }

    tier = tiers.get(budget_tier, tiers['Premier'])

    def fmt(usd_range):
        low = round(usd_range[0] * multiplier)
        high = round(usd_range[1] * multiplier)
        return f"{symbol}{low:,}-{symbol}{high:,} {name}"

    guide = (
        f"BUDGET TIER: {budget_tier} — ALL costs below are PER PERSON and MUST stay within these ranges:\n"
        f"- Breakfast: {fmt(tier['meal_breakfast'])}\n"
        f"- Lunch: {fmt(tier['meal_lunch'])}\n"
        f"- Dinner: {fmt(tier['meal_dinner'])}\n"
        f"- Attraction entry: {fmt(tier['attraction_entry'])}\n"
        f"- Local transport (metro/bus): {fmt(tier['local_transport'])}\n"
        f"- Taxi/rideshare ride: {fmt(tier['taxi_ride'])}\n"
        f"- Coffee/snack: {fmt(tier['coffee_snack'])}\n"
        f"CRITICAL: The total price_range ({_format_price_range(destination, budget_tier, 3)}) must match the sum of daily costs. "
        f"Do NOT invent costs outside these ranges. Walking is always Free."
    )
    return guide


def add_message(left: list, right: list) -> list:
    """Helper function to add messages"""
    return left + right

from agents.tools.travel import (
    search_destination_info, 
    search_weather_info, 
    search_hotels, 
    search_restaurants, 
    search_attractions, 
    search_local_tips, 
    search_budget_info,
    search_local_transport_options,
    search_car_rentals,
    search_real_time_transit_info,
    search_travel_blogs,
    geocode_place,
    search_place_comprehensive,
    extract_sources_from_text,
    get_scrapling_travel_data,
    scrapling_fast_search,
    scrapling_comprehensive_travel_search,
)
# Scrapling direct import for itinerary enrichment
try:
    from agents.tools.scrapling_search import scrapling_travel_search as _scrapling_travel_search_direct
    _SCRAPLING_DIRECT_AVAILABLE = True
except Exception:
    _SCRAPLING_DIRECT_AVAILABLE = False
    _scrapling_travel_search_direct = None  # type: ignore


def _search_fallback(query: str, max_retries: int = 2) -> str:
    """Search DuckDuckGo and return formatted results as a fallback when LLM is unavailable."""
    import time as _time
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(
                    query,
                    max_results=5,
                    region=config.DUCKDUCKGO_REGION,
                    safesearch=config.DUCKDUCKGO_SAFESEARCH
                ))
                if not results:
                    if attempt < max_retries:
                        _time.sleep(1)
                        continue
                    return f"No search results available for: {query}"
                formatted = []
                for i, r in enumerate(results[:5], 1):
                    formatted.append(f"{i}. {r.get('title', 'N/A')}\n   {r.get('body', 'No details')}\n   Source: {r.get('href', '')}")
                return "\n".join(formatted)
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                _time.sleep(1)
                continue
            return f"Search unavailable: {str(e)}"
    return f"Search unavailable after {max_retries + 1} attempts: {last_error}"


def _build_fallback_itinerary(destination: str, duration: int, interests: List[str], budget_range: str, pace: str, group_type: str, group_size: int, dietary: List[str], accessibility: List[str], accommodation: str, occasion: str) -> Dict[str, Any]:
    """Build a fallback itinerary using DuckDuckGo search when LLM is unavailable."""
    # Search for top attractions
    attraction_query = f"{destination} top attractions must visit places things to do"
    attraction_results = _search_fallback(attraction_query)

    # Search for restaurants
    dietary_str = ', '.join(dietary) if dietary else ''
    restaurant_query = f"{destination} best restaurants local food {dietary_str}"
    restaurant_results = _search_fallback(restaurant_query)

    # Search for local tips
    tips_query = f"{destination} travel tips local guide cultural etiquette"
    tips_results = _search_fallback(tips_query)

    # Build activities from search results
    activities_per_day = {'Relaxed': 2, 'Moderate': 3, 'Active': 4, 'Intense': 5}.get(pace, 3)

    # Real place names for this degraded path: Wikipedia yields actual named
    # attractions, which search headlines and generic templates never do. One narrow
    # category per query keeps search precise; the pools are fetched concurrently.
    from agents.tools.places_enrichment import wikipedia_place_names
    from concurrent.futures import ThreadPoolExecutor

    _parent_region = re.compile(
        r"^(tourism in |list of )|pradesh$|^state of |^district$",
        re.IGNORECASE,
    )

    def _candidate_places(term: str) -> List[str]:
        picked = []
        for name in wikipedia_place_names(term, anchor=destination):
            clean = name.strip()
            if not clean or _parent_region.search(clean):
                continue
            if clean.lower() == destination.strip().lower():
                continue
            if clean.lower() not in {p.lower() for p in picked}:
                picked.append(clean)
        return picked

    _categories = {
        'sight': [f'{destination} tourist attractions', f'{destination} museum', f'{destination} park'],
        'heritage': [f'{destination} temple', f'{destination} monument'],
        'dining': [f'{destination} restaurant', f'{destination} market'],
    }
    _terms = [(kind, term) for kind, terms in _categories.items() for term in terms]
    pools: Dict[str, List[str]] = {kind: [] for kind in _categories}
    try:
        with ThreadPoolExecutor(max_workers=min(6, len(_terms))) as executor:
            fetched = list(executor.map(lambda kt: (kt[0], _candidate_places(kt[1])), _terms))
        for kind, names in fetched:
            for name in names:
                if name.lower() not in {p.lower() for p in pools[kind]}:
                    pools[kind].append(name)
    except Exception as e:
        print(f'[Fallback] Wikipedia place lookup failed: {e}')
    sight_pool = pools['sight']
    heritage_pool = pools['heritage']
    dining_pool = pools['dining']
    used_places = set()

    # Areas used when Wikipedia has no article for a place (small towns often have
    # none). Still distinct per slot, so no two days repeat the same stop or photo.
    _generic_areas = [
        f'{destination} old town', f'{destination} market lane', f'{destination} riverside walk',
        f'{destination} heritage quarter', f'{destination} hillside viewpoint',
        f'{destination} food street', f'{destination} botanical gardens',
        f'{destination} craft bazaar', f'{destination} temple street',
    ]

    def take_place(pool: List[str], fallback: str) -> str:
        """Next unused real place, so no venue repeats across days."""
        for name in pool:
            if name.lower() not in used_places:
                used_places.add(name.lower())
                return name
        for area in _generic_areas:
            if area.lower() not in used_places:
                used_places.add(area.lower())
                return area
        return fallback

    days = []

    def _ordered_pools(*pools_: List[List[str]]) -> List[str]:
        """Real places of the preferred kind first, then any other verified venue."""
        merged: List[str] = []
        for pool_ in pools_:
            for name in pool_:
                if name.lower() not in {m.lower() for m in merged}:
                    merged.append(name)
        return merged

    for day_num in range(1, duration + 1):
        day_activities = []
        # Determine transport mode and cost based on budget tier
        transport_options = {
            'Essential': {'mode': 'Public Bus', 'cost_base': 2},
            'Premier': {'mode': 'Metro/Train', 'cost_base': 5},
            'Elite': {'mode': 'Private Taxi', 'cost_base': 15},
            'Legendary': {'mode': 'Private Chauffeur', 'cost_base': 40},
        }
        transport = transport_options.get(budget_range, transport_options['Premier'])
        symbol, code, currency_name = _get_currency_for_destination(destination)
        multiplier = _USD_TO_LOCAL_APPROX.get(code, 1.0)
        transport_cost_local = round(transport['cost_base'] * multiplier)
        transport_cost_str = f"Free" if transport['mode'] == 'Walking' else f"{symbol}{transport_cost_local:,} {currency_name}"

        # Morning activity from attractions
        morning_place = take_place(_ordered_pools(sight_pool, heritage_pool, dining_pool), f'{destination} old town')
        day_activities.append({
            'time': '09:00 AM',
            'title': f'Day {day_num} Morning - {morning_place}',
            'place_name': morning_place,
            'description': f'Start the day at {morning_place} in {destination}. Search results suggest this is among the top-rated places to visit.',
            'location': destination,
            'tag': 'Culture',
            'map_query': f'{morning_place}, {destination}',
            'transport_to_next': {
                'mode': transport['mode'],
                'duration': '20 min',
                'cost': transport_cost_str,
                'instructions': f'Take {transport["mode"]} to your next destination in {destination}'
            }
        })
        if activities_per_day >= 2:
            # A named venue beats a category label: when no eatery is verifiable, eat
            # near a confirmed attraction rather than showing 'local dining' as the place.
            lunch_place = take_place(_ordered_pools(dining_pool, sight_pool, heritage_pool), f'{destination} local dining')
            day_activities.append({
                'time': '12:30 PM',
                'title': f'Day {day_num} Lunch - {lunch_place}',
                'place_name': lunch_place,
                'description': f'Enjoy local cuisine around {lunch_place} in {destination}. {"Dietary-friendly options: " + ", ".join(dietary) if dietary else "Explore authentic local dishes."}',
                'location': f'{destination} - {lunch_place}',
                'tag': 'Gastronomy',
                'map_query': f'{lunch_place}, {destination}',
                'transport_to_next': {
                    'mode': 'Walking',
                    'duration': '15 min',
                    'cost': 'Free',
                    'instructions': f'Walk to your afternoon destination in {destination}'
                }
            })
        if activities_per_day >= 3:
            afternoon_place = take_place(_ordered_pools(heritage_pool, sight_pool, dining_pool), f'{destination} viewpoint')
            day_activities.append({
                'time': '03:00 PM',
                'title': f'Day {day_num} Afternoon - {afternoon_place}',
                'place_name': afternoon_place,
                'description': f'Continue exploring {destination} at {afternoon_place}, tailored to your interests: {", ".join(interests) if interests else "general sightseeing"}.',
                'location': f'{afternoon_place}, {destination}',
                'tag': interests[0] if interests else 'Adventure',
                'map_query': f'{afternoon_place}, {destination}'
            })

        day_themes = ['Arrival & Discovery', 'Cultural Immersion', 'Local Exploration', 'Hidden Gems',
                       'Signature Experiences', 'Adventure Day', 'Relaxation & Reflection',
                       'Farewell & Memories']
        theme_idx = (day_num - 1) % len(day_themes)

        days.append({
            'day_number': day_num,
            'day_name': f'Day {day_num}',
            'theme': day_themes[theme_idx],
            'activities': day_activities
        })

    occasion_note = f' Special occasion: {occasion}. We have included thoughtful touches for your celebration.' if occasion else ''
    dietary_note = f' Dietary accommodations ({", ".join(dietary)}) have been considered for all dining recommendations.' if dietary else ''
    acc_note = f' Preferred accommodation type: {accommodation}.' if accommodation and accommodation != 'No preference' else ''

    local_price_range = _format_price_range(destination, budget_range, duration)

    return {
        'trip_title': f'Discover {destination} - Your {duration}-Day Journey',
        'overview': f'Experience the best of {destination} over {duration} days. This itinerary is tailored for {group_size} {group_type.lower()} traveler(s) with interests in {", ".join(interests) if interests else "sightseeing"}.{occasion_note}{dietary_note}{acc_note}',
        'sustainability_score': 75,
        'price_range': local_price_range,
        'concierge_note': f'Welcome to {destination}! We have prepared this itinerary based on the best available local information. For a fully AI-curated experience, please try again when our travel architects are available.',
        'days': days
    }


def _build_fallback_weather(destination: str, travel_dates: str) -> Dict[str, Any]:
    """Build fallback weather data using DuckDuckGo search."""
    query = f"{destination} weather forecast {travel_dates} travel climate"
    results = _search_fallback(query)
    return {
        'destination': destination,
        'travel_dates': travel_dates,
        'temperature_c': {
            'expected_low': 15.0,
            'expected_high': 25.0,
            'typical_range': '15-25°C',
            'notes': 'Based on general climate data. Search results: ' + results[:200]
        },
        'conditions_summary': 'Check local weather services for current conditions',
        'best_times': ['Morning', 'Afternoon'],
        'activity_suggestions': ['Sightseeing', 'Walking tours'],
        'packing': ['Layered clothing', 'Comfortable walking shoes', 'Sun protection']
    }


def _build_fallback_transport(destination: str, origin: str, duration: int, budget_range: str) -> Dict[str, Any]:
    """Build fallback transport data using DuckDuckGo search.

    Populates every field the Mobility Strategy UI renders (comparison_tips,
    options, route_optimization.strategy) so no section shows placeholder text.
    """
    query = f"{destination} public transport how to get around getting there from {origin or 'major cities'}"
    results = _search_fallback(query)
    return {
        'flights': {
            'recommended_search_queries': [f'flights from {origin or "major hubs"} to {destination}'],
            'comparison_tips': [
                f'Compare {origin or "origin"} → {destination} fares on at least two aggregators before booking.',
                'Mid-week departures are usually cheaper than weekends.',
                'Check nearby alternate airports for the destination.',
            ],
            'notes': f'Search for flights from {origin or "your origin"} to {destination}. ' + results[:200],
        },
        'regional_trains_buses': {
            'recommended_search_queries': [f'{destination} regional train bus network'],
            'provider_hints': ['National/regional rail operator', 'Intercity bus services'],
            'comparison_tips': [
                f'Check rail vs bus for journeys under 4 hours to {destination} — rail is usually faster.',
                'Advance booking windows lower regional train fares significantly.',
                'Night trains/buses can save a night of accommodation.',
            ],
            'options': [
                {'company': 'Regional rail network', 'why': 'Fastest connections into the city centre', 'estimated_daily_rate': 'Varies by route', 'pros_cons': 'Comfortable, but peak fares are higher'},
                {'company': 'Intercity coach services', 'why': 'Budget-friendly alternative to rail', 'estimated_daily_rate': 'Low fixed fares', 'pros_cons': 'Cheaper but slower in traffic'},
            ],
            'notes': 'Check local rail and bus schedules.',
            'cost_vs_time_analysis': 'Varies by route; rail generally wins on speed, coaches on price',
        },
        'car_rentals': {
            'recommended_search_queries': [f'car rental {destination}', f'private chauffeur {destination}'],
            'options': [
                {'company': 'International rental brands (airport desks)', 'why': 'Reliable fleet and insurance options', 'estimated_daily_rate': 'Varies by season', 'pros_cons': 'Convenient pickup, but city parking can be costly'},
                {'company': 'Local chauffeur / hire-with-driver services', 'why': f'Cost-effective for {budget_range} tier groups avoiding self-drive stress', 'estimated_daily_rate': 'Day-rate based', 'pros_cons': 'Door-to-door comfort, but book ahead'},
            ],
            'notes': 'Car rental available at destination.',
        },
        'airport_transfers': {
            'recommended_search_queries': [f'{destination} airport to city centre transfer'],
            'options': [
                {'mode': 'Taxi', 'why': 'Most convenient, door-to-door after arrival', 'cost_estimate': 'Varies', 'typical_time_min': None},
                {'mode': 'Airport express bus/train', 'why': 'Fixed fare and predictable schedule into the city centre', 'cost_estimate': 'Low', 'typical_time_min': 45},
                {'mode': 'Pre-booked private transfer', 'why': 'Meet-and-greet; best value for groups or late arrivals', 'cost_estimate': 'Mid-range', 'typical_time_min': 40},
            ],
            'notes': 'Standard airport transfer options available.',
        },
        'local_transport': {
            'recommended_search_queries': [f'{destination} metro bus pass travel card'],
            'how_to_get_around': ['Public transport', 'Walking', 'Taxi/Rideshare'],
            'comparison_tips': [
                f'Buy a multi-day travel card in {destination} instead of single tickets.',
                'Validate tickets before boarding to avoid fines.',
                'Rideshare apps are usually pricier at peak hours.',
            ],
            'options': [
                {'mode': 'Metro/light rail', 'why': 'Backbone of city movement, avoids road traffic'},
                {'mode': 'City buses', 'why': 'Reach areas the rail network misses'},
                {'mode': 'Rideshare/taxi', 'why': 'Best for late nights or heavy luggage'},
            ],
            'apps': [],
            'passes': ['Multi-day travel card'],
            'notes': results[:200],
        },
        'route_optimization': {
            'strategy': f'Group {destination} attractions by neighbourhood and visit one cluster per day, starting with the farthest point from the accommodation and working back, to minimise transit fatigue.',
            'suggested_area_groupings': [],
            'sample_day_route_stops': [],
            'google_maps_directions_url': '',
        }
    }


def _summarize_mobility_for_itinerary(mobility_output: Any) -> str:
    """Compress the transport_mobility agent output into a prompt-safe summary
    covering every Mobility Strategy section for itinerary generation."""
    if not isinstance(mobility_output, dict) or not mobility_output:
        return "No mobility data available. Recommend sensible, budget-consistent transport modes based on general local knowledge."

    def _lines(key: str, label: str) -> List[str]:
        section = mobility_output.get(key)
        if not isinstance(section, dict):
            return []
        out = [f"{label}:"]
        for field in ('comparison_tips', 'how_to_get_around', 'passes', 'apps', 'provider_hints'):
            vals = section.get(field)
            if isinstance(vals, list) and vals:
                out.append(f"  {field.replace('_', ' ')}: " + '; '.join(str(v) for v in vals[:5]))
        options = section.get('options')
        if isinstance(options, list) and options:
            opts = [f"{o.get('company') or o.get('mode') or 'Option'} ({o.get('estimated_daily_rate') or o.get('cost_estimate') or 'cost n/a'})" for o in options[:4] if isinstance(o, dict)]
            if opts:
                out.append("  options: " + '; '.join(opts))
        notes = section.get('notes')
        if isinstance(notes, str) and notes.strip():
            out.append("  notes: " + notes.strip()[:200])
        return out if len(out) > 1 else []

    lines: List[str] = []
    for key, label in (
        ('flights', 'AERIAL ROUTES (flights)'),
        ('regional_trains_buses', 'REGIONAL RAIL & BUSES'),
        ('car_rentals', 'PRIVATE CHAUFFEUR & HIRE'),
        ('airport_transfers', 'PROTOCOL TRANSFERS (airport)'),
        ('local_transport', 'URBAN MOBILITY'),
    ):
        lines.extend(_lines(key, label))

    route = mobility_output.get('route_optimization')
    if isinstance(route, dict):
        if route.get('strategy'):
            lines.append(f"ROUTE OPTIMIZATION STRATEGY: {str(route['strategy'])[:300]}")
        groupings = route.get('suggested_area_groupings')
        if isinstance(groupings, list) and groupings:
            lines.append("  area groupings: " + '; '.join(str(g) for g in groupings[:6]))

    legs = mobility_output.get('inter_city_legs')
    if isinstance(legs, list) and legs:
        lines.append("INTER-CITY TRANSIT LEGS (keep the itinerary legs identical to these):")
        for leg in legs[:6]:
            if isinstance(leg, dict):
                lines.append(
                    f"  {leg.get('from_city', '?')} -> {leg.get('to_city', '?')}: {leg.get('mode', 'transit')}, "
                    f"{leg.get('duration', '')}, {leg.get('cost', '')} {leg.get('currency', '')}, "
                    f"{leg.get('distance_km', '?')} km"
                )

    return '\n'.join(lines) if lines else "No detailed mobility data available; keep transport choices practical and budget-consistent."


def _repair_truncated_json(text: str) -> Optional[Dict[str, Any]]:
    """Salvage JSON cut off mid-stream (e.g. LLM hit its max-token limit while
    generating a long multi-day itinerary): drop the dangling trailing token,
    close any open strings/brackets and re-parse whatever complete content
    survived."""
    if not text or not isinstance(text, str):
        return None
    match = re.search(r'\{[\s\S]*\}', text)
    candidate = match.group(0) if match else text[text.find('{'):] if '{' in text else ''
    if not candidate:
        return None
    # Rewind to the last comma so partially-written trailing values are dropped
    trimmed = candidate.rsplit(',', 1)[0] if ',' in candidate else candidate
    # Close a dangling open string, escaping a lone trailing backslash first
    if trimmed.count('"') % 2 == 1:
        if trimmed.endswith('\\') and trimmed.endswith('\\\\') is False:
            trimmed = trimmed[:-1]
        trimmed += '"'
    stack = []
    in_str = False
    esc = False
    for ch in trimmed:
        if in_str:
            if esc:
                esc = False
            elif ch == '\\':
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in '[{':
            stack.append(ch)
        elif ch in ']}':
            if stack and ((ch == ']' and stack[-1] == '[') or (ch == '}' and stack[-1] == '{')):
                stack.pop()
    repaired = trimmed + ''.join(']' if c == '[' else '}' for c in reversed(stack))
    try:
        parsed = json.loads(repaired)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _build_fallback_itinerary_days(destination: str, day_numbers: List[int], interests: List[str], place_pool: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Build template days for the requested day numbers.

    Used both by the last-resort path and to top up itineraries whose LLM output
    was truncated. Never caps the duration — every requested day is produced,
    cycling through real place names so every activity still resolves to a
    genuine venue (and its own photographs).
    """
    from agents.tools.places_enrichment import wikipedia_place_names
    from concurrent.futures import ThreadPoolExecutor
    if not place_pool:
        _pool_terms = [f"{destination} tourist attractions", f"{destination} museum",
                       f"{destination} park", f"{destination} temple"]
        with ThreadPoolExecutor(max_workers=4) as _ex:
            _hits = list(_ex.map(lambda t: wikipedia_place_names(t, anchor=destination, limit=8), _pool_terms))
        place_pool = []
        for names in _hits:
            for name in names:
                if not name.strip() or name.strip().lower() == destination.strip().lower():
                    continue
                if name.lower() not in {p.lower() for p in place_pool}:
                    place_pool.append(name)
    if not place_pool:
        place_pool = [f"{destination} old town", f"{destination} market lane",
                      f"{destination} riverside walk", f"{destination} heritage quarter",
                      f"{destination} hillside viewpoint", f"{destination} food street"]

    _tags = ['Culture', 'Gastronomy', 'Adventure']
    days: List[Dict[str, Any]] = []
    for i, day_num in enumerate(day_numbers):
        slot_places = [place_pool[(i * 3 + j) % len(place_pool)] for j in range(3)]
        days.append({
            "day_number": day_num,
            "day_name": f"Day {day_num}",
            "theme": "Exploration & Discovery",
            "activities": [
                {
                    "time": "09:00 AM",
                    "title": f"Morning at {slot_places[0]}",
                    "place_name": slot_places[0],
                    "description": f"Start your day at {slot_places[0]}, one of the recognised highlights of {destination}.",
                    "location": f"{slot_places[0]}, {destination}",
                    "tag": _tags[0],
                    "map_query": f"{slot_places[0]}, {destination}",
                    "transport_to_next": {
                        "mode": "Walking",
                        "duration": "15 min",
                        "cost": "Free",
                        "instructions": "Stroll through the local area"
                    }
                },
                {
                    "time": "12:30 PM",
                    "title": f"Lunch near {slot_places[1]}",
                    "place_name": slot_places[1],
                    "description": f"Enjoy authentic local flavours around {slot_places[1]} in {destination}.",
                    "location": f"{slot_places[1]}, {destination}",
                    "tag": _tags[1],
                    "map_query": f"{slot_places[1]}, {destination}",
                    "transport_to_next": {
                        "mode": "Local Transport",
                        "duration": "20 min",
                        "cost": "Budget-tier local fare",
                        "instructions": "Take local transit to the afternoon stop"
                    }
                },
                {
                    "time": "03:00 PM",
                    "title": f"Afternoon at {slot_places[2]}",
                    "place_name": slot_places[2],
                    "description": f"Wrap up the day exploring {slot_places[2]}, a popular stop in {destination}." + (f" Matches your interest in {interests[0]}." if interests else ""),
                    "location": f"{slot_places[2]}, {destination}",
                    "tag": _tags[2],
                    "map_query": f"{slot_places[2]}, {destination}"
                }
            ]
        })
    return days


def _build_fallback_local_expert(destination: str, interests: List[str]) -> Dict[str, Any]:
    """Build fallback local expert data using DuckDuckGo search."""
    query = f"{destination} local culture customs traditions etiquette tips"
    results = _search_fallback(query)
    return {
        'summary': f'Discover the living culture of {destination}. Local insights gathered from travel sources: {results[:300]}',
        'contemporary_behaviors': {'title': 'Living Rhythms & Emerging Trends', 'insights': [results[:150] if results else f'{destination} is a vibrant destination with evolving cultural trends.']},
        'unwritten_customs': {'title': 'Unwritten Social Codes & Customs', 'insights': ['Respect local customs and traditions when visiting.', 'Ask before photographing people or sacred sites.']},
        'folklore_heritage': {'title': 'Folklore, Beliefs & Hidden Heritage', 'insights': [f'{destination} has a rich cultural heritage worth exploring.']},
        'sensory_profile': {'title': 'Sensory Signature', 'scents': ['Local herbal scents', 'Street food aromas'], 'sounds': ['City ambiance', 'Local music'], 'colors': ['Earthy tones', 'Warm colors']},
        'guidebook_vs_reality': {'title': 'Guidebook Expectations vs. Modern Reality', 'insights': ['The real experience often goes beyond guidebook descriptions.']},
        'authenticity_signals': {'title': 'Living Authenticity Signals', 'insights': ['Look for locally-owned establishments.', 'Engage with residents for authentic experiences.']}
    }


class TravelPlanState(TypedDict):
    messages:Annotated[List[HumanMessage|AIMessage|SystemMessage],add_message]
    origin:str
    destination:str
    duration:int
    stops:List[Dict[str,Any]]
    budget_range:str
    interests:List[str] 
    group_size:int
    travel_dates:str
    group_type:str
    dietary_requirements:List[str]
    accessibility:List[str]
    pace:str
    accommodation_preference:str
    occasion:str
    language_preference:str
    risk_tolerance:str
    current_agent:str
    agent_outputs:Dict[str,Any]
    final_plan:  Dict[str,Any]
    iteration_count:int
    
class LangTravelAgents:
    def __init__(self):
        # Initialize LLM based on configured provider
        if config.LLM_PROVIDER == "groq":
            try:
                from langchain_groq import ChatGroq
                self.llm_type = "groq"
                self.llm = ChatGroq(
                    model=config.GROQ_MODEL,
                    groq_api_key=config.GROQ_API_KEY,
                    temperature=config.TEMPERATURE,
                    max_tokens=config.MAX_TOKENS,
                )
                print(f"[SUCCESS] Using Groq with model: {config.GROQ_MODEL}")
                print(f"[INFO] Fast and reliable - great free tier!")
                
                # Initialize OpenRouter as fallback
                self.fallback_llm = ChatOpenAI(
                    model=config.OPENROUTER_MODEL,
                    openai_api_key=config.OPENROUTER_API_KEY,
                    base_url="https://openrouter.ai/api/v1",
                    temperature=config.TEMPERATURE,
                    max_tokens=config.MAX_TOKENS,
                    timeout=60,
                    max_retries=2,
                    model_kwargs={
                        "extra_headers": {
                            "HTTP-Referer": "https://github.com/ryan1234814/XPLORA-Travel-Agent",
                            "X-Title": "XPLORA Travel Agent",
                        }
                    }
                )
                print("[INFO] Initialized OpenRouter as fallback LLM.")
            except ImportError:
                print("[ERROR] langchain-groq not installed. Run: pip install langchain-groq")
                print("[INFO] Falling back to OpenRouter...")
                config.LLM_PROVIDER = "openrouter"
        
        elif config.LLM_PROVIDER == "ollama":
            try:
                import ollama
                # Use Ollama client directly instead of LangChain wrapper
                self.ollama_client = ollama.Client(host=config.OLLAMA_BASE_URL)
                self.llm_type = "ollama"
                self.llm = None  # We'll handle invocation manually
                print(f"[SUCCESS] Using Ollama (local) with model: {config.OLLAMA_MODEL}")
                print(f"[INFO] No API keys needed - unlimited free usage!")
            except ImportError:
                print("[ERROR] ollama package not installed. Run: pip install ollama")
                print("[INFO] Falling back to OpenRouter...")
                config.LLM_PROVIDER = "openrouter"
        
        if config.LLM_PROVIDER == "openrouter":
            self.llm_type = "openrouter"
            self.llm = ChatOpenAI(
                model=config.OPENROUTER_MODEL,
                openai_api_key=config.OPENROUTER_API_KEY,
                base_url="https://openrouter.ai/api/v1",
                temperature=config.TEMPERATURE,
                max_tokens=config.MAX_TOKENS,
                timeout=60,  # Add 60 second timeout to prevent hanging
                max_retries=2,  # Retry failed requests up to 2 times
                model_kwargs={
                    "extra_headers": {
                        "HTTP-Referer": "https://github.com/ryan1234814/XPLORA-Travel-Agent",
                        "X-Title": "XPLORA Travel Agent",
                    }
                }
            )
            self.fallback_llm = None
            print(f"[SUCCESS] Using OpenRouter with model: {config.OPENROUTER_MODEL}")
        
        # Fallback for unknown providers - LLM will be unavailable, search-only mode
        if not hasattr(self, 'llm') or self.llm is None:
            self.llm_type = "unavailable"
            self.llm = None
            self.fallback_llm = None
            print(f"[WARNING] LLM provider '{config.LLM_PROVIDER}' not recognized. Running in search-only fallback mode.")
        
        self._lock = threading.Lock()
        self._last_request_time = 0
        self.request_interval = 0.1  # Reduced to 0.1 for maximum speed
        self.graph=self.create_agent_graph()

    def _invoke_with_retry(self, llm_instance, messages: List[BaseMessage], provider_name: str, max_attempts: int = 3):
        """Invoke an LLM with retry logic for rate-limit / capacity errors.
        Uses exponential backoff between attempts.
        """
        last_error = None
        for attempt in range(max_attempts):
            try:
                # Proactive Rate Limiting
                with self._lock:
                    elapsed = time.time() - self._last_request_time
                    if elapsed < self.request_interval:
                        time.sleep(self.request_interval - elapsed)
                    self._last_request_time = time.time()

                result = llm_instance.invoke(messages)
                return result
            except Exception as e:
                last_error = e
                
                if is_rate_limit_error(e) and attempt < max_attempts - 1:
                    wait_time = (2 ** attempt) * 2  # 2, 4, 8 seconds
                    print(f"[WARNING] {provider_name} capacity/rate-limit error (attempt {attempt + 1}/{max_attempts}): {str(e)[:100]}")
                    print(f"[INFO] Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                elif is_rate_limit_error(e):
                    print(f"[ERROR] {provider_name} still unavailable after {max_attempts} attempts: {str(e)[:100]}")
                else:
                    # Non-capacity error, don't retry
                    print(f"[ERROR] {provider_name} invocation failed: {type(e).__name__}: {str(e)[:200]}")
                    break
        
        # All retries exhausted or non-retryable error
        raise last_error

    def _invoke_llm(self, messages: List[BaseMessage]):
        """Robust wrapper for LLM invocation with automatic Groq -> OpenRouter fallback.
        
        Flow:
        1. If llm_type is "groq": try Groq once. On ANY failure, immediately fall back to OpenRouter (with retries).
        2. If llm_type is "openrouter": try OpenRouter directly (with retries).
        3. If llm_type is "ollama": use the Ollama client directly.
        """
        # Clean messages: Ensure no empty content
        cleaned_messages = []
        for msg in messages:
            content = _safe_message_content(msg).strip()
            if content:
                if isinstance(msg, SystemMessage):
                    cleaned_messages.append(SystemMessage(content=content))
                elif isinstance(msg, AIMessage):
                    cleaned_messages.append(AIMessage(content=content))
                else:
                    cleaned_messages.append(HumanMessage(content=content))
        
        if not cleaned_messages:
            cleaned_messages = [HumanMessage(content="Please provide travel recommendations.")]
        
        try:
            # --- UNAVAILABLE PATH (search-only fallback mode) ---
            if self.llm_type == "unavailable":
                print(f"[FALLBACK] LLM unavailable (provider: {config.LLM_PROVIDER}). Returning LLM_UNAVAILABLE for search fallback.")
                return AIMessage(content="LLM_UNAVAILABLE")

            # --- OLLAMA PATH ---
            if self.llm_type == "ollama":
                return self._invoke_ollama(cleaned_messages)
            
            # --- GROQ PATH (with automatic OpenRouter fallback) ---
            if self.llm_type == "groq":
                try:
                    # Try Groq once — fail fast on any error
                    with self._lock:
                        elapsed = time.time() - self._last_request_time
                        if elapsed < self.request_interval:
                            time.sleep(self.request_interval - elapsed)
                        self._last_request_time = time.time()
                    
                    result = self.llm.invoke(cleaned_messages)
                    print(f"[DEBUG] Groq invocation successful. Response length: {len(str(result.content)) if hasattr(result, 'content') else 'N/A'}")
                    return result
                except Exception as groq_err:
                    groq_err_str = str(groq_err)[:200]
                    print(f"[WARNING] Groq invocation failed: {type(groq_err).__name__}: {groq_err_str}")
                    
                    if hasattr(self, "fallback_llm") and self.fallback_llm:
                        print(f"[INFO] Automatically falling back to OpenRouter...")
                        # Retry OpenRouter up to 3 times with backoff
                        try:
                            fallback_result = self._invoke_with_retry(
                                self.fallback_llm, cleaned_messages, 
                                provider_name="OpenRouter (Groq fallback)", max_attempts=3
                            )
                            print(f"[SUCCESS] OpenRouter fallback generated response.")
                            return fallback_result
                        except Exception as fb_err:
                            print(f"[ERROR] OpenRouter fallback also failed: {type(fb_err).__name__}: {str(fb_err)[:200]}")
                            return AIMessage(content="LLM_UNAVAILABLE")
                    else:
                        return AIMessage(content="LLM_UNAVAILABLE")
            
            # --- OPENROUTER PATH (primary, with retries) ---
            if self.llm_type == "openrouter":
                try:
                    result = self._invoke_with_retry(
                        self.llm, cleaned_messages,
                        provider_name="OpenRouter", max_attempts=3
                    )
                    print(f"[DEBUG] OpenRouter invocation successful.")
                    return result
                except Exception as or_err:
                    print(f"[ERROR] OpenRouter invocation failed after retries: {type(or_err).__name__}: {str(or_err)[:200]}")
                    return AIMessage(content="LLM_UNAVAILABLE")
                    
        except Exception as e:
            print(f"[ERROR] All LLM invocation paths failed: {type(e).__name__}: {str(e)[:200]}")
            print(f"[ERROR] Full error details: {repr(e)}")
            return AIMessage(content="LLM_UNAVAILABLE")

    def _invoke_ollama(self, cleaned_messages: List[BaseMessage]):
        """Invoke Ollama directly via its Python client."""
        ollama_messages = []
        for msg in cleaned_messages:
            if isinstance(msg, SystemMessage):
                ollama_messages.append({"role": "system", "content": msg.content})
            elif isinstance(msg, AIMessage):
                ollama_messages.append({"role": "assistant", "content": msg.content})
            else:
                ollama_messages.append({"role": "user", "content": msg.content})
        
        print(f"[DEBUG] Calling Ollama with {len(ollama_messages)} messages")
        if ollama_messages:
            print(f"[DEBUG] First message preview: {ollama_messages[0]['content'][:100]}...")
        
        response = self.ollama_client.chat(
            model=config.OLLAMA_MODEL,
            messages=ollama_messages,
            options={
                "temperature": config.TEMPERATURE,
                "num_predict": config.MAX_TOKENS,
                "num_ctx": 8192,
            }
        )
        
        try:
            content = response.message.content
            print(f"[DEBUG] Ollama API response length: {len(content)}")
            return AIMessage(content=content)
        except AttributeError as e:
            print(f"[ERROR] Failed to extract Ollama response content: {e}")
            print(f"[ERROR] Response object: {response}")
            return AIMessage(content="")

    def create_agent_graph(self)->StateGraph:
        workflow=StateGraph(TravelPlanState)
        workflow.add_node("travel_advisor",self._travel_advisor_agent)
        workflow.add_node("weather_analyst",self._weather_analyst_agent)
        workflow.add_node("budget_optimizer",self._budget_optimizer_agent)
        workflow.add_node("local_expert",self._local_expert_agent)
        workflow.add_node("transport_mobility",self._transport_mobility_agent)
        workflow.add_node("itinerary_planner",self._itinerary_planner_agent)
        workflow.add_node("coordinator",self._coordinator_agent)
        workflow.add_node("tool_executor",self._tool_executor_agent)
        workflow.set_entry_point("coordinator")
        workflow.add_conditional_edges(
            "coordinator",
            self._coordinator_router,
            {
                "travel_advisor": "travel_advisor",
                "weather_analyst": "weather_analyst", 
                "budget_optimizer": "budget_optimizer",
                "local_expert": "local_expert",
                "transport_mobility": "transport_mobility",
                "itinerary_planner": "itinerary_planner",
                "tools": "tool_executor",
                "end": END
            }
        )
        for agent in  ["travel_advisor", "weather_analyst", "budget_optimizer", "local_expert", "transport_mobility", "itinerary_planner"]:
            workflow.add_conditional_edges(
                agent,
                self._agent_router,
                {
                    "tools": "tool_executor",
                    "coordinator": "coordinator",
                    "end": END
                }
            )
        workflow.add_edge("tool_executor","coordinator")
        return workflow.compile()
        
    def _coordinator_agent(self,state:TravelPlanState)->TravelPlanState:
         """Coordinator that ensures all agents run to provide complete data."""
         agent_outputs = state.get('agent_outputs', {})
         iteration = state.get('iteration_count', 0)
         
         weather_status = agent_outputs.get('weather_analyst', {}).get('status')
         transport_status = agent_outputs.get('transport_mobility', {}).get('status')
         local_expert_status = agent_outputs.get('local_expert', {}).get('status')
         
         # Sequential execution checking explicit completion status: weather -> transport -> local_expert -> itinerary
         if not weather_status or weather_status == 'searching':
             response = AIMessage(content="weather_analyst")
         elif not transport_status or transport_status == 'searching':
             response = AIMessage(content="transport_mobility")
         elif not local_expert_status or local_expert_status == 'searching':
             response = AIMessage(content="local_expert")
         elif 'itinerary_planner' not in agent_outputs:
             response = AIMessage(content="itinerary_planner")
         else:
             response = AIMessage(content="FINAL_PLAN")
         
         new_state=state.copy()
         new_state["messages"]=state.get("messages",[])+[response] 
         new_state["current_agent"] = "coordinator"
         new_state["iteration_count"] = iteration + 1
         return new_state
         
    def _coordinator_router(self, state: TravelPlanState) -> str:
        """Router to determine next step from coordinator"""
        messages = state.get("messages", [])
        if not messages:
            return "travel_advisor"
        last = messages[-1]
        content = getattr(last, "content", "") or ""
        content_lower = content.lower()
        if "travel_advisor" in content_lower:
            return "travel_advisor"
        if "weather_analyst" in content_lower:
            return "weather_analyst"
        if "budget_optimizer" in content_lower:
            return "budget_optimizer"
        if "local_expert" in content_lower:
            return "local_expert"
        if "transport_mobility" in content_lower or "transport" in content_lower or "mobility" in content_lower:
            return "transport_mobility"
        if "itinerary_planner" in content_lower:
            return "itinerary_planner"
        if "search" in content_lower:
            return "tools"
        if "final_plan" in content_lower:
            # If they say final plan but haven't run the itinerary planner, force it
            if "itinerary_planner" not in state.get("agent_outputs", {}):
                return "itinerary_planner"
            return "end"
        return "travel_advisor"

    def _travel_advisor_agent(self,state:TravelPlanState)->TravelPlanState:
        group_type = state.get('group_type', 'Couple')
        occasion = state.get('occasion', '')
        pace = state.get('pace', 'Moderate')
        risk_tolerance = state.get('risk_tolerance', 'Balanced')
        dietary = ', '.join(state.get('dietary_requirements', [])) or 'None'
        accommodation = state.get('accommodation_preference', 'No preference')
        accessibility = ', '.join(state.get('accessibility', [])) or 'None'
        language_pref = state.get('language_preference', 'English only')

        system_prompt = f"""You are the Travel Advisor Agent, specialized in destination expertise and recommendations.

Your expertise includes:
- Destination knowledge and highlights
- Attraction recommendations
- Cultural insights and tips
- Best practices for travelers

Current planning request:
- Destination: {state.get('destination')}
- Duration: {state.get('duration')} days
- Interests: {', '.join(state.get('interests', []))}
- Group size: {state.get('group_size')}
- Group type: {group_type}
- Pace: {pace}
- Occasion: {occasion or 'None'}
- Risk tolerance: {risk_tolerance}
- Dietary requirements: {dietary}
- Accessibility needs: {accessibility}
- Accommodation preference: {accommodation}
- Language preference: {language_pref}

Your task: Provide comprehensive destination advice including:
1. ALWAYS use 'NEED_SEARCH: [query]' first to get current, real-world data about the destination, its top attractions, and local gems.
2. Based on the search results, suggest must-see places and cultural insights.
3. Activity recommendations based on interests, group type, pace, and accessibility needs.
4. If a special occasion is mentioned, suggest relevant venues/experiences.
5. Consider dietary requirements when recommending food experiences.

If you have already received search results in the conversation history, proceed with your expert recommendations. Otherwise, start with a search.
"""
        messages=[SystemMessage(content=system_prompt)]
        if state.get("messages"):
            messages.extend(state["messages"][-2:])
        
        response = self._invoke_llm(messages)
        agent_outputs=state.get("agent_outputs",{})
        response_text = _safe_message_content(response)

        # LLM fallback: use DuckDuckGo search if LLM is unavailable
        if 'LLM_UNAVAILABLE' in response_text:
            print(f"[FALLBACK] LLM unavailable for travel_advisor, using DuckDuckGo search...")
            dest = state.get('destination', '')
            interests_str = ', '.join(state.get('interests', []))
            search_q = f"{dest} travel guide attractions {interests_str}"
            search_results = _search_fallback(search_q)
            response_text = f"Destination Guide for {dest}:\n\n{search_results}\n\nInterests: {interests_str}\nGroup: {state.get('group_size', 2)} {state.get('group_type', 'Couple')} travelers\n\nNote: AI-powered personalized recommendations are temporarily unavailable. The above are general destination highlights sourced from web search."
            response = AIMessage(content=response_text)

        agent_outputs["travel_advisor"]={
            "response": response_text,
            "output": response_text,
            "timestamp":datetime.now().isoformat(),
            "status":"completed"
        }
        new_state=state.copy()
        new_state['messages']=state.get('messages',[])+[response]
        new_state['agent_outputs']=agent_outputs
        new_state['current_agent']='travel_advisor'
        
        return new_state

    def _weather_analyst_agent(self, state: TravelPlanState) -> TravelPlanState:
        # 1. Try real-time weather from Tomorrow.io when available.
        try:
            if api_config.TOMORROW_IO_API_KEY and state.get('destination'):
                params = {
                    "location": state.get('destination'),
                    "apikey": api_config.TOMORROW_IO_API_KEY
                }
                resp = requests.get(f"{api_config.WEATHER_BASE_URL}/realtime", params=params, timeout=15)
                if resp.status_code == 200:
                    data = resp.json() or {}
                    values = data.get("data", {}).get("values", {})
                    
                    parsed = {
                        "destination": state.get('destination'),
                        "travel_dates": state.get('travel_dates'),
                        "temperature_c": {
                            "expected_low": values.get("temperature"),
                            "expected_high": values.get("temperature"),
                            "typical_range": f"{values.get('temperature', 'N/A')}°C",
                            "notes": f"Current: {values.get('temperature')}°C (Apparent: {values.get('temperatureApparent')}°C)"
                        },
                        "conditions_summary": f"Cloud cover: {values.get('cloudCover')}%, Wind: {values.get('windSpeed')} m/s",
                        "best_times": ["Morning exploration", "Evening walk"],
                        "activity_suggestions": ["Standard activities based on current conditions"],
                        "packing": ["Standard travel wear based on temperature"],
                        "source": "tomorrow_io"
                    }

                    normalized = _normalize_weather_data(parsed, state.get('destination', ''), state.get('travel_dates', ''))
                    agent_outputs = state.get("agent_outputs", {})
                    agent_outputs["weather_analyst"] = {
                        "response": json.dumps(normalized),
                        "output": normalized,
                        "timestamp": datetime.now().isoformat(),
                        "status": "completed"
                    }
                    new_state = state.copy()
                    new_state["messages"] = state.get("messages", []) + [AIMessage(content=json.dumps(normalized))]
                    new_state["current_agent"] = "weather_analyst"
                    new_state["agent_outputs"] = agent_outputs
                    return new_state
        except Exception:
            pass

        
        agent_outputs = state.get("agent_outputs", {})
        search_results = agent_outputs.get("weather_analyst", {}).get("search_results")
        
        # 3. If no search results and no OpenWeather, request a search
        if not search_results and state.get('destination'):
            response_content = f"NEED_SEARCH: {state.get('destination')} current weather and climate forecast for {state.get('travel_dates') or 'upcoming days'}"
            new_state = state.copy()
            new_state["messages"] = state.get("messages", []) + [AIMessage(content=response_content)]
            new_state["current_agent"] = "weather_analyst"
            
            # Initialize the output entry so tool executor knows where to put results
            if "weather_analyst" not in agent_outputs:
                agent_outputs["weather_analyst"] = {}
            agent_outputs["weather_analyst"]["status"] = "searching"
            new_state["agent_outputs"] = agent_outputs
            return new_state

        # 4. Final Fallback/Synthesis with search results or general knowledge
        system_prompt = f"""You are the Weather Analyst Agent. 
Provide weather-intelligent recommendations for {state.get('destination')} during {state.get('travel_dates')}.

Search Results provided to you: {search_results or "No specific search results found, use general climate knowledge."}

Your task: Return a STRICT JSON object. 
DO NOT include any markdown code blocks, backticks, or conversational text. 
ONLY return the JSON object itself.

Schema:
{{
  "destination": string,
  "travel_dates": string,
  "temperature_c": {{
    "expected_low": number | null,
    "expected_high": number | null,
    "typical_range": string,
    "notes": string
  }},
  "conditions_summary": string,
  "best_times": [string],
  "activity_suggestions": [string],
  "packing": [string]
}}
"""
        messages = [SystemMessage(content=system_prompt)]
        if state.get("messages"):
            messages.extend(state["messages"][-2:])
        
        response = self._invoke_llm(messages)
        response_text = _safe_message_content(response)

        # LLM fallback: use DuckDuckGo search if LLM is unavailable
        if 'LLM_UNAVAILABLE' in response_text:
            print(f"[FALLBACK] LLM unavailable for weather_analyst, using search data...")
            # Use existing search results directly to avoid redundant DuckDuckGo calls
            if search_results and search_results != 'Search fallback used':
                parsed_normalized = _normalize_weather_data({}, state.get('destination', ''), state.get('travel_dates', ''))
                parsed_normalized['temperature_c']['notes'] = f"Based on search results: {str(search_results)[:300]}"
                parsed_normalized['conditions_summary'] = f"Weather info gathered from local sources for {state.get('destination', '')}."
            else:
                parsed_normalized = _build_fallback_weather(state.get('destination', ''), state.get('travel_dates', ''))
            agent_outputs["weather_analyst"] = {
                "response": json.dumps(parsed_normalized),
                "output": parsed_normalized,
                "timestamp": datetime.now().isoformat(),
                "status": "completed",
                "search_results": search_results or 'Search fallback used'
            }
            new_state = state.copy()
            new_state["messages"] = state.get("messages", []) + [AIMessage(content=json.dumps(parsed_normalized))]
            new_state["current_agent"] = "weather_analyst"
            new_state["agent_outputs"] = agent_outputs
            return new_state

        parsed = _try_parse_json(response_text)
        
        parsed_normalized = _normalize_weather_data(parsed, state.get('destination', ''), state.get('travel_dates', ''))
        agent_outputs["weather_analyst"] = {
            "response": response_text,
            "output": parsed_normalized,
            "timestamp": datetime.now().isoformat(),
            "status": "completed",
            "search_results": search_results
        }
        new_state = state.copy()
        new_state["messages"] = state.get("messages", []) + [response]
        new_state["current_agent"] = "weather_analyst"
        new_state["agent_outputs"] = agent_outputs
        return new_state
    
    def _budget_optimizer_agent(self, state: TravelPlanState) -> TravelPlanState:
        """Budget optimizer agent - stub implementation"""
        group_type = state.get('group_type', 'Couple')
        dietary = ', '.join(state.get('dietary_requirements', [])) or 'None'
        pace = state.get('pace', 'Moderate')
        accommodation = state.get('accommodation_preference', 'No preference')
        occasion = state.get('occasion', '')

        system_prompt = f"""You are the Budget Optimizer Agent, specialized in cost analysis and money-saving strategies.

Your expertise includes:
- Travel cost analysis and budgeting
- Money-saving tips and strategies
- Budget allocation recommendations
- Cost-effective alternatives

Current planning request:
- Destination: {state.get('destination')}
- Duration: {state.get('duration')} days
- Budget range: {state.get('budget_range')}
- Group size: {state.get('group_size')}
- Group type: {group_type}
- Pace: {pace}
- Accommodation preference: {accommodation}
- Dietary requirements: {dietary}
- Occasion: {occasion or 'None'}

Your task: Provide budget optimization recommendations including:
1. Estimated daily and total costs
2. Budget breakdown by category (accommodation, food, activities, transport)
3. Money-saving tips and strategies
4. Cost-effective alternatives for expensive activities
5. Consider group size and type for shared costs and discounts
6. Factor in accommodation preference for accurate lodging estimates
7. If a special occasion is noted, budget for relevant extras

If you need current pricing information, respond with 'NEED_SEARCH: [budget search query]'
Otherwise, provide your budget analysis and recommendations.
"""
        
        messages = [SystemMessage(content=system_prompt)]
        if state.get("messages"):
            messages.extend(state["messages"][-2:])
        
        response = self._invoke_llm(messages)
        response_text = _safe_message_content(response)

        # LLM fallback: use DuckDuckGo search if LLM is unavailable
        if 'LLM_UNAVAILABLE' in response_text:
            print(f"[FALLBACK] LLM unavailable for budget_optimizer, using DuckDuckGo search...")
            dest = state.get('destination', '')
            dur = state.get('duration', 3)
            budget_q = f"{dest} travel budget {dur} days costs expenses {state.get('budget_range', '')}"
            search_results = _search_fallback(budget_q)
            response_text = f"Budget Analysis for {dest} ({state.get('budget_range', 'Premier')} tier, {dur} days, {state.get('group_size', 2)} travelers):\n\n{search_results}\n\nNote: AI-powered budget analysis is temporarily unavailable. The above are general cost estimates sourced from web search."
            response = AIMessage(content=response_text)

        agent_outputs = state.get("agent_outputs", {})
        agent_outputs["budget_optimizer"] = {
            "response": response_text,
            "output": response_text,
            "timestamp": datetime.now().isoformat(),
            "status": "completed"
        }

        new_state = state.copy()
        new_state["messages"] = state.get("messages", []) + [response]
        new_state["current_agent"] = "budget_optimizer"
        new_state["agent_outputs"] = agent_outputs
        return new_state


    def _transport_mobility_agent(self, state: TravelPlanState) -> TravelPlanState:
        """Transport & Mobility agent - produces structured JSON for end-to-end movement planning."""
        destination = state.get('destination', '')
        origin = state.get('origin', '')

        # PREFER Scrapling FAST search for transport data (parallel, no rate limits)
        print(f"[INFO] Using Scrapling FAST search for {destination} mobility planning...")
        search_results_combined = []
        scrapling_data = None
        try:
            scrapling_data = get_scrapling_travel_data(
                destination,
                origin=origin,
                travel_dates=state.get('travel_dates', ''),
                interests=state.get('interests', []),
                budget=state.get('budget_range', ''),
            )
            if scrapling_data:
                # Attach flight booking details directly
                flight_summary = scrapling_data.get("flight_booking_details", {}).get("summary", "")
                if flight_summary:
                    search_results_combined.append("FLIGHT BOOKING (Scrapling FAST):\n" + flight_summary)
                hotel_summary = scrapling_data.get("hotel_booking_details", {}).get("summary", "")
                if hotel_summary:
                    search_results_combined.append("HOTEL BOOKING (Scrapling FAST):\n" + hotel_summary)
                travel_details = scrapling_data.get("travel_details", "")
                if travel_details:
                    search_results_combined.append("TRAVEL DETAILS (Scrapling FAST):\n" + travel_details[:2000])
                print(f"[Scrapling] Transport data collected: {len(scrapling_data.get('sources', []))} sources")
        except Exception as e:
            print(f"[WARNING] Scrapling transport search issue: {e}")

        # Fallback / supplement with DuckDuckGo if scrapling returned little
        if not search_results_combined or (scrapling_data and len(search_results_combined) < 2):
            print(f"[INFO] Supplementing with DuckDuckGo search for {destination}...")
            try:
                transport_result = search_local_transport_options.invoke({"destination": f"{destination} public transport metro bus taxi how to get around"})
                if transport_result:
                    search_results_combined.append("LOCAL TRANSPORT (DDGS):\n" + str(transport_result))
                car_result = search_car_rentals.invoke({"destination": f"{destination} car rental options prices"})
                if car_result:
                    search_results_combined.append("CAR RENTALS (DDGS):\n" + str(car_result))
                transit_result = search_real_time_transit_info.invoke({"destination": f"{destination} flights trains bus routes from {origin or 'major cities'}"})
                if transit_result:
                    search_results_combined.append("FLIGHTS & TRAINS (DDGS):\n" + str(transit_result))
            except Exception as search_err:
                print(f"[WARNING] DuckDuckGo transport search encountered an issue: {search_err}")

        # Fallback implementation using the default LLM with search context
        print(f"[INFO] Synthesizing transport data via LLM for {destination}...")
        search_context = chr(10).join(search_results_combined) if search_results_combined else "No specific search results found, use general transport knowledge."

        group_type = state.get('group_type', 'Couple')
        accessibility = ', '.join(state.get('accessibility', [])) or 'None'
        accommodation = state.get('accommodation_preference', 'No preference')
        pace = state.get('pace', 'Moderate')
        stops = _stops_for_state(state)
        multi_city = len(stops) > 1
        stops_summary = ' → '.join(f"{stop['city']} ({stop['days']} days)" for stop in stops)
        multi_city_prompt = ''
        if multi_city:
            multi_city_prompt = f"""
MULTI-CITY ROUTE (CRITICAL):
- The traveller visits these cities in order: {stops_summary}.
- Add a top-level "inter_city_legs" array with exactly {len(stops) - 1} entries, one for each consecutive city pair.
- Each leg: {{"from_city": string, "to_city": string, "mode": "train"|"flight"|"bus", "duration": string, "distance_km": number, "cost": string, "currency": string, "currency_symbol": string, "booking_tip": string}}.
- Price each leg in the ARRIVAL city's local currency and set currency/currency_symbol to that arrival city's currency.
- Prefer trains for short and medium distances (under about 800 km), flights for longer distances, and buses for short budget legs.
"""

        system_prompt = f"""You are the Transport & Mobility Agent.

Purpose: End-to-end movement planning for a trip. Your output feeds the UI's
"Mobility Strategy" panel, which has FIVE collapsible sections plus a
"Coordinated Logic" card. EVERY section must be populated with real, specific
details so the panel never falls back to placeholder text.

Trip context:
- Origin (if provided): {origin}
- Destination: {destination}
- Route: {stops_summary}
- Duration: {state.get('duration')} days
- Group size: {state.get('group_size')}
- Group type: {group_type}
- Budget tier: {state.get('budget_range')}
- Interests: {', '.join(state.get('interests', []))}
- Accessibility needs: {accessibility}
- Pace: {pace}

Search Results from DuckDuckGo:
{search_context}

Your tasks:
1) Flight search & comparison guidance (best sites/strategies, what to compare).
2) Train/bus options (region-specific tips, when rail is better than flying).
3) Airport transfer suggestions (best options, rough timing, pitfalls).
4) Local transport guidance (cards/passes, apps, etiquette, safety).
5) Route optimization between attractions: propose an efficient order and grouping strategy.
6) Consider accessibility needs when recommending transport modes.
7) For larger groups, suggest cost-effective shared transport options.

SECTION CONTENT REQUIREMENTS (CRITICAL — the UI renders these exact fields):
- "flights" (Aerial Routes & Logistics): "comparison_tips" MUST contain 3-5 concrete tips.
- "regional_trains_buses" (Regional Rail Networks): "options" MUST contain 2-4 entries {{ "company": network/operator name, "why": string, "estimated_daily_rate": string, "pros_cons": string }} plus 3-5 "comparison_tips".
- "car_rentals" (Private Chauffeur & Hire): "options" MUST contain 2-4 real providers or chauffeur services with "company", "why", "estimated_daily_rate" and "pros_cons".
- "airport_transfers" (Protocol Transfers): "options" MUST contain 2-4 entries with non-empty "why" for each.
- "local_transport" (Urban Mobility Protocol): "options" MUST contain 2-4 entries {{ "mode": string, "why": string }} and "comparison_tips" MUST contain 3-5 practical tips (passes, apps, etiquette).
- "route_optimization" (Coordinated Logic): "strategy" MUST be a 1-3 sentence, destination-specific routing strategy (never empty, never generic).
Every "notes" field must carry at least one destination-specific fact.
{multi_city_prompt}
Use the search results above to populate real, specific transport details. If search results are sparse, supplement with your knowledge.

IMPORTANT: Return STRICT JSON with this schema (no markdown):
{{
  "flights": {{
    "recommended_search_queries": [string],
    "comparison_tips": [string],
    "notes": string
  }},
  "regional_trains_buses": {{
    "recommended_search_queries": [string],
    "provider_hints": [string],
    "comparison_tips": [string],
    "options": [{{ "company": string, "why": string, "estimated_daily_rate": string, "pros_cons": string }}],
    "cost_vs_time_analysis": string,
    "notes": string
  }},
  "car_rentals": {{
    "recommended_search_queries": [string],
    "options": [{{ "company": string, "estimated_daily_rate": string, "pros_cons": string }}],
    "notes": string
  }},
  "airport_transfers": {{
    "recommended_search_queries": [string],
    "options": [{{ "mode": string, "why": string, "cost_estimate": string, "typical_time_min": number|null }}],
    "notes": string
  }},
  "local_transport": {{
    "recommended_search_queries": [string],
    "how_to_get_around": [string],
    "comparison_tips": [string],
    "options": [{{ "mode": string, "why": string }}],
    "apps": [string],
    "passes": [string],
    "real_time_info_links": [string],
    "cost_vs_time_comparison": string,
    "notes": string
  }},
  "route_optimization": {{
    "strategy": string,
    "suggested_area_groupings": [string],
    "sample_day_route_stops": [string],
    "google_maps_directions_url": string
  }},
  "inter_city_legs": [{{ "from_city": string, "to_city": string, "mode": string, "duration": string, "distance_km": number, "cost": string, "currency": string, "currency_symbol": string, "booking_tip": string }}]
}}"""

        messages = [SystemMessage(content=system_prompt)]
        if state.get("messages"):
            messages.extend(state["messages"][-2:])
            
        response = self._invoke_llm(messages)
        response_text = _safe_message_content(response)

        # LLM fallback: use DuckDuckGo search data if LLM is unavailable
        if 'LLM_UNAVAILABLE' in response_text:
            print(f"[FALLBACK] LLM unavailable for transport_mobility, using search data...")
            fallback_data = _build_fallback_transport(destination, origin, state.get('duration', 3), state.get('budget_range', 'Premier'))
            fallback_data['inter_city_legs'] = _merge_inter_city_legs([], stops, state.get('budget_range', 'Premier'))
            agent_outputs = state.get("agent_outputs", {})
            agent_outputs["transport_mobility"] = {
                "response": json.dumps(fallback_data),
                "output": fallback_data,
                "timestamp": datetime.now().isoformat(),
                "status": "completed",
                "source": "duckduckgo_fallback"
            }
            new_state = state.copy()
            new_state["messages"] = state.get("messages", []) + [AIMessage(content=json.dumps(fallback_data))]
            new_state["current_agent"] = "transport_mobility"
            new_state["agent_outputs"] = agent_outputs
            return new_state

        parsed = _try_parse_json(response_text)
        output_data = parsed if isinstance(parsed, dict) else {"raw": response_text}

        # Multi-city: guarantee one inter-city leg per consecutive pair, priced
        # in the arrival city's local currency.
        if isinstance(output_data, dict):
            output_data['inter_city_legs'] = _merge_inter_city_legs(
                output_data.get('inter_city_legs'), stops, state.get('budget_range', 'Premier')
            )

        # Enrich with Scrapling flight booking links & travel sources (FAST, always available)
        try:
            if scrapling_data:
                if isinstance(output_data, dict):
                    # Inject scrapling flight booking links directly into output
                    output_data["flight_booking_links"] = scrapling_data.get("flight_booking_details", {}).get("links", [])
                    output_data["hotel_booking_links"] = scrapling_data.get("hotel_booking_details", {}).get("links", [])
                    output_data["useful_links"] = scrapling_data.get("useful_links", [])
                    output_data["scrapling_sources"] = scrapling_data.get("sources", [])[:10]
                    output_data["scrapling_travel_details"] = scrapling_data.get("travel_details", "")[:2000]
                print(f"[Scrapling] Enriched transport output with {len(scrapling_data.get('sources', []))} sources")
        except Exception as enrich_err:
            print(f"[WARNING] Scrapling enrichment failed: {enrich_err}")

        agent_outputs = state.get("agent_outputs", {})
        agent_outputs["transport_mobility"] = {
            "response": response_text,
            "output": output_data,
            "timestamp": datetime.now().isoformat(),
            "status": "completed",
            "source": "scrapling_fast" if scrapling_data else "duckduckgo_search",
            "scrapling_data": scrapling_data,
        }

        new_state = state.copy()
        new_state["messages"] = state.get("messages", []) + [response]
        new_state["current_agent"] = "transport_mobility"
        new_state["agent_outputs"] = agent_outputs
        return new_state
    
    def _local_expert_agent(self, state: TravelPlanState) -> TravelPlanState:
        agent_outputs = state.get("agent_outputs", {})
        search_results = agent_outputs.get("local_expert", {}).get("search_results")
        
        # 1. Request a search if search results are not present
        if not search_results and state.get('destination'):
            response_content = f"NEED_SEARCH: {state.get('destination')} contemporary local culture unwritten customs folklore sensory characteristics"
            new_state = state.copy()
            new_state["messages"] = state.get("messages", []) + [AIMessage(content=response_content)]
            new_state["current_agent"] = "local_expert"
            
            if "local_expert" not in agent_outputs:
                agent_outputs["local_expert"] = {}
            agent_outputs["local_expert"]["status"] = "searching"
            new_state["agent_outputs"] = agent_outputs
            return new_state

        # 2. Synthesize with search results
        language_pref = state.get('language_preference', 'English only')
        dietary = ', '.join(state.get('dietary_requirements', [])) or 'None'
        occasion = state.get('occasion', '')
        cultural_mode = state.get('risk_tolerance', 'Balanced')

        system_prompt = f"""You are the Local Expert Agent, specialized in deep cultural intelligence, local behaviors, and heritage.

Your task: Propose a deep cultural-intelligence brief for a trip to {state.get('destination')} with interests: {', '.join(state.get('interests', []))}.

User preferences:
- Language: {language_pref}
- Dietary requirements: {dietary}
- Occasion: {occasion or 'None'}
- Exploration style: {cultural_mode}

Search Results provided to you: {search_results or "No specific search results found, use general cultural knowledge."}

You must return a STRICT JSON object. DO NOT include any markdown code blocks, backticks, or conversational text. ONLY return the JSON object itself.

Schema:
{{
  "summary": "A concise, evocative narrative summary (3-4 sentences) that helps the user understand how the destination feels, its living identity, and what locals experience today.",
  "contemporary_behaviors": {{
    "title": "Living Rhythms & Emerging Trends",
    "insights": [string]
  }},
  "unwritten_customs": {{
    "title": "Unwritten Social Codes & Customs",
    "insights": [string]
  }},
  "folklore_heritage": {{
    "title": "Folklore, Beliefs & Hidden Heritage",
    "insights": [string]
  }},
  "sensory_profile": {{
    "title": "Sensory Signature (Scent, Sound, Color)",
    "scents": [string],
    "sounds": [string],
    "colors": [string]
  }},
  "guidebook_vs_reality": {{
    "title": "Guidebook Expectations vs. Modern Reality",
    "insights": [string]
  }},
  "authenticity_signals": {{
    "title": "Living Authenticity Signals",
    "insights": [string]
  }}
}}

Provide realistic, contemporary local insights. In 'colors', include evocative names followed by their hex codes in parentheses, e.g. "Moss Green (#3D5230)", "Vermilion (#E60012)".
"""
        messages = [SystemMessage(content=system_prompt)]
        if state.get("messages"):
            messages.extend(state["messages"][-2:])
            
        response = self._invoke_llm(messages)
        response_text = _safe_message_content(response)

        # LLM fallback: use DuckDuckGo search data if LLM is unavailable
        if 'LLM_UNAVAILABLE' in response_text:
            print(f"[FALLBACK] LLM unavailable for local_expert, using search data...")
            # Use existing search results directly to avoid redundant DuckDuckGo calls
            if search_results and search_results != 'Search fallback used':
                parsed_normalized = _normalize_local_expert_data({}, state.get('destination', ''))
                parsed_normalized['summary'] = f"Local cultural insights for {state.get('destination', '')} based on travel sources: {str(search_results)[:300]}"
            else:
                parsed_normalized = _build_fallback_local_expert(state.get('destination', ''), state.get('interests', []))
            agent_outputs["local_expert"] = {
                "response": json.dumps(parsed_normalized),
                "output": parsed_normalized,
                "timestamp": datetime.now().isoformat(),
                "status": "completed",
                "search_results": search_results or 'Search fallback used'
            }
            new_state = state.copy()
            new_state["messages"] = state.get("messages", []) + [AIMessage(content=json.dumps(parsed_normalized))]
            new_state["current_agent"] = "local_expert"
            new_state["agent_outputs"] = agent_outputs
            return new_state

        parsed = _try_parse_json(response_text)
        
        parsed_normalized = _normalize_local_expert_data(parsed, state.get('destination', ''))
        
        agent_outputs["local_expert"] = {
            "response": response_text,
            "output": parsed_normalized,
            "timestamp": datetime.now().isoformat(),
            "status": "completed",
            "search_results": search_results
        }
        
        new_state = state.copy()
        new_state["messages"] = state.get("messages", []) + [response]
        new_state["current_agent"] = "local_expert"
        new_state["agent_outputs"] = agent_outputs
        return new_state
    
    def _itinerary_planner_agent(self, state: TravelPlanState) -> TravelPlanState:
        """Itinerary planner agent - produces structured JSON for the UI"""
        
        # Gather context from other agents
        agent_outputs = state.get("agent_outputs", {})
        # Make the planner self-sufficient - it can work without other agents for speed
        destination = state.get('destination', 'Dubai')
        duration = state.get('duration', 3)
        budget_tier = state.get('budget_range', 'Premier')
        interests = ', '.join(state.get('interests', []))
        group_type = state.get('group_type', 'Couple')
        group_size = state.get('group_size', 2)
        dietary = ', '.join(state.get('dietary_requirements', [])) or 'None'
        accessibility = ', '.join(state.get('accessibility', [])) or 'None'
        pace = state.get('pace', 'Moderate')
        accommodation = state.get('accommodation_preference', 'No preference')
        occasion = state.get('occasion', '')
        language_pref = state.get('language_preference', 'English only')
        risk_tolerance = state.get('risk_tolerance', 'Balanced')

        stops = _stops_for_state(state)
        multi_city = len(stops) > 1
        stops_summary = ' → '.join(f"{stop['city']} ({stop['days']} days)" for stop in stops)
        multi_city_block = ''
        schema_extras = ''
        currency_rule = (
            f"CURRENCY: The destination is {destination}. Use {local_currency_name} ({local_currency_symbol}) "
            f"for ALL prices, costs, and price_range in the JSON. Do NOT use USD ($)."
        )
        if multi_city:
            allocation_lines = []
            currency_bits = []
            day_cursor = 1
            for stop in stops:
                end_day = day_cursor + stop['days'] - 1
                day_range = f"Day {day_cursor}" if stop['days'] == 1 else f"Days {day_cursor}-{end_day}"
                allocation_lines.append(f"  - {day_range}: {stop['city']} ({stop['days']} day{'s' if stop['days'] != 1 else ''})")
                symbol_c, code_c, name_c = _get_currency_for_destination(stop['city'])
                currency_bits.append(f"{stop['city']}: {name_c} ({symbol_c} {code_c})")
                day_cursor = end_day + 1
            multi_city_block = f"""
MULTI-CITY TRIP (CRITICAL):
- The route is: {stops_summary}. Total: {duration} days.
- Exact day allocations (do not change the order):
{chr(10).join(allocation_lines)}
- Every day object MUST include "city" set to that day's city. Every activity of that day must be a real place in that city; "location" and "map_query" use that day's city.
- Use each day's city local currency: {'; '.join(currency_bits)}. Never use USD ($) unless the city uses USD.
- Add a top-level "stops" array: [{{"city": string, "days": int}}] in visit order.
- Add a top-level "legs" array with exactly {len(stops) - 1} entries, one per consecutive city pair: {{"from_city": string, "to_city": string, "mode": "train"|"flight"|"bus", "duration": string, "distance_km": number, "cost": string, "currency": string, "currency_symbol": string, "booking_tip": string}}. Price each leg in the ARRIVAL city's local currency and set currency/currency_symbol to that arrival city's currency. Prefer trains under about 800 km, flights for longer distances, and buses for short budget legs.
"""
            currency_rule = f"CURRENCY: Multi-city trip. Use each day's city local currency: {'; '.join(currency_bits)}. Never use USD ($) unless the city uses USD."
            schema_extras = ''',
  "stops": [{"city": string, "days": int}],
  "legs": [{"from_city": string, "to_city": string, "mode": string, "duration": string, "distance_km": number, "cost": string, "currency": string, "currency_symbol": string, "booking_tip": string}]'''

        pace_guidance = {
            'Relaxed': '1-2 activities per day with long breaks and downtime',
            'Moderate': '2-3 activities per day with balanced schedule',
            'Active': '3-4 activities per day with packed itinerary',
            'Intense': '4-5 activities per day, early start to late finish'
        }.get(pace, '2-3 activities per day with balanced schedule')
        
        # Determine local currency for the destination
        local_currency_symbol, local_currency_code, local_currency_name = _get_currency_for_destination(destination)
        local_price_range = _format_price_range(destination, budget_tier, duration)

        budget_cost_guide = _get_budget_cost_guide(destination, budget_tier)

        # Feed the Mobility Strategy sections (flights, rail, chauffeur, transfers,
        # urban transport, coordinated routing) into itinerary generation so the
        # day-by-day plan stays consistent with what the panel shows.
        mobility_context = _summarize_mobility_for_itinerary(
            agent_outputs.get("transport_mobility", {}).get("output")
        )

        system_prompt = f"""Create a {duration}-day travel itinerary for {destination} in JSON format.

REQUIREMENTS:
- Return ONLY valid JSON (no markdown, no explanations)
- Each day must have DIFFERENT real locations in {destination}
- PLACE NAMING (CRITICAL): every activity must name the ACTUAL, specific place the traveller visits — the real venue, attraction, landmark or restaurant name (e.g. "Robber's Cave", "Clock Tower Dehradun", "House of MG") — never a generic label like "Local Cuisine Experience", "Morning Exploration", "dehradun dining area" or "best restaurant".
- "place_name" is the exact real-world name of that place. "title" is a short evocative heading. "location" is the neighbourhood/area plus {destination}.
- "map_query" MUST be "<place_name>, {destination}" so maps and photographs resolve to that one place. NEVER use generic queries like "restaurants in {destination}", "attractions in {destination}" or "things to do in {destination}".
- Do not repeat a place anywhere in the itinerary: all {duration} days together must use a distinct place_name per activity, and each day should explore a different set of places.
- Only name places you are confident genuinely exist in {destination}; prefer well-known, verifiable venues over invented ones.
- Include EXACTLY {duration} days with activities per day — never fewer. If you are running short on space, shorten descriptions rather than dropping a day.
- Budget: {budget_tier} ({local_currency_name}), Interests: {interests}
- Group: {group_size} {group_type} travelers
- Pace: {pace} ({pace_guidance})
- Dietary: {dietary}
- Accessibility: {accessibility}
- Accommodation: {accommodation}
- Occasion: {occasion or 'None'}
- Language: {language_pref}
- Exploration style: {risk_tolerance}
{multi_city_block}
{currency_rule}

BUDGET COST RULES (MUST FOLLOW — per person costs):
{budget_cost_guide}

IMPORTANT GUIDELINES:
- For dietary requirements, recommend restaurants and food experiences that accommodate them.
- For accessibility needs, ensure activities and venues are accessible.
- For special occasions, include relevant special touches or venues.
- Match the pace: Relaxed = fewer activities, Active = more activities per day.
- For risk_tolerance 'Conservative', stay in established tourist areas; 'Adventurous' can include hidden gems and local neighborhoods.
- Transport costs in transport_to_next MUST match the budget tier above (e.g., Essential = cheap local buses, Legendary = private taxis/charters).

MOBILITY STRATEGY (from the Transport & Mobility Agent — transport_to_next modes, costs and day ordering MUST stay consistent with this):
{mobility_context}
- Use the route_optimization strategy and suggested_area_groupings above to order each day's activities geographically.
- Where the mobility plan names specific passes, apps or transport modes, reference them in transport_to_next "instructions".

JSON FORMAT:
{{
  "trip_title": "Title for {destination}",
  "overview": "Brief trip description",
  "sustainability_score": 75,
  "price_range": "{local_price_range}",
  "concierge_note": "Welcome message"{schema_extras},
  "days": [
    {{
      "day_number": 1,
      "day_name": "Day 1",
      "theme": "Theme for day",
      "activities": [
        {{
          "time": "09:00 AM",
          "title": "Short evocative heading",
          "place_name": "Exact real place name",
          "description": "What to do here",
          "location": "Neighbourhood, {destination}",
          "tag": "Culture",
          "map_query": "<place_name>, {destination}",
          "transport_to_next": {{
            "mode": "Walking",
            "duration": "15 min",
            "cost": "Free",
            "instructions": "How to get there"
          }}
        }}
      ]
    }}
  ]
}}

Generate the JSON for {destination} now:"""
        
        messages = [SystemMessage(content=system_prompt)]
        # Don't include message history for faster, more focused responses

            
        response = self._invoke_llm(messages)
        response_text = _safe_message_content(response)

        # LLM fallback: use DuckDuckGo search-based itinerary if LLM is unavailable
        if 'LLM_UNAVAILABLE' in response_text:
            print(f"[FALLBACK] LLM unavailable for itinerary_planner, building search-based itinerary...")
            parsed = _build_fallback_itinerary(
                destination, duration, state.get('interests', []), budget_tier,
                pace, group_type, group_size,
                state.get('dietary_requirements', []), state.get('accessibility', []),
                accommodation, occasion
            )
            if multi_city:
                parsed['days'] = _multi_stop_fallback_days(stops, state.get('interests', []))
                parsed['trip_title'] = ' → '.join(stop['city'] for stop in stops)
                parsed['overview'] = f"A {duration}-day multi-city journey through {', '.join(stop['city'] for stop in stops)}."
            parsed = _merge_itinerary_stops_and_legs(parsed, stops, budget_tier)
            agent_outputs = state.get("agent_outputs", {})
            agent_outputs["itinerary_planner"] = {
                "response": json.dumps(parsed),
                "output": parsed,
                "timestamp": datetime.now().isoformat(),
                "status": "completed"
            }
            new_state = state.copy()
            new_state["messages"] = state.get("messages", []) + [AIMessage(content=json.dumps(parsed))]
            new_state["current_agent"] = "itinerary_planner"
            new_state["agent_outputs"] = agent_outputs
            return new_state

        # Debug: Print first 500 chars of response to see what Groq is generating
        print(f"[DEBUG] LLM Response (first 500 chars): {response_text[:500]}")
        
        # AGGRESSIVE HTML REMOVAL - Strip ALL HTML tags using regex
        import re
        # Remove all HTML tags
        response_text = re.sub(r'<[^>]+>', '', response_text)
        # Remove common HTML entities
        response_text = response_text.replace('&nbsp;', ' ').replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
        
        print(f"[DEBUG] After HTML removal (first 500 chars): {response_text[:500]}")
        
        # Force JSON parsing using the improved helper
        parsed = _try_parse_json(response_text)

        if not parsed or not isinstance(parsed, dict) or not parsed.get("days"):
            # The response may have been cut off at the token limit mid-itinerary;
            # close the dangling JSON and salvage whatever complete days survived.
            repaired = _repair_truncated_json(response_text)
            if repaired:
                print(f"[REPAIR] Recovered truncated JSON with {len(repaired.get('days', []))} partial day(s)")
                parsed = repaired

        if not parsed:
            print(f"[WARNING] JSON parsing failed. Response was: {response_text[:200]}")
        else:
            print(f"[SUCCESS] JSON parsed successfully with {len(parsed.get('days', []))} days")

        # Validate the parsed structure
        if parsed and isinstance(parsed, dict):
            # Ensure required fields exist
            if "days" not in parsed or not isinstance(parsed.get("days"), list):
                parsed = None
            elif len(parsed.get("days", [])) == 0:
                parsed = None
            else:
                # Validate each day has activities
                valid_days = []
                for day in parsed.get("days", []):
                    if isinstance(day, dict) and "activities" in day and isinstance(day["activities"], list):
                        if len(day["activities"]) > 0:
                            valid_days.append(day)
                
                if len(valid_days) == 0:
                    parsed = None
                else:
                    parsed["days"] = valid_days

        # Top up missing days: the LLM sometimes stops early (token limit) and
        # only the first few days survive. Complete via a focused JSON-only call,
        # then ALWAYS guarantee the full {duration} days via a template backfill.
        if parsed and isinstance(parsed, dict):
            days_list = [d for d in parsed.get("days", []) if isinstance(d, dict) and d.get("activities")]
            # Normalise: ensure every surviving day has a unique integer day_number
            seen_numbers = set()
            for idx, day in enumerate(days_list, start=1):
                num = day.get("day_number")
                if not isinstance(num, int) or num in seen_numbers:
                    num = idx
                seen_numbers.add(num)
                day["day_number"] = num
                day.setdefault("day_name", f"Day {num}")

            if len(days_list) < duration:
                missing = [d for d in range(1, duration + 1) if d not in seen_numbers]
                print(f"[LENGTH] Itinerary truncated to {len(days_list)}/{duration} days; completing missing days {missing}...")
                used_places = {str(a.get("place_name", "")).strip().lower()
                               for day in days_list for a in day.get("activities", [])
                               if isinstance(a, dict) and a.get("place_name")}
                try:
                    fill_prompt = f"""Return ONLY a JSON array (no markdown, no commentary) of {len(missing)} itinerary day objects for days {missing} of a {duration}-day trip to {destination}.
Budget: {budget_tier}. Interests: {interests}. Group: {group_size} {group_type}. Pace: {pace}. Prices in {local_currency_name} ({local_currency_symbol}).
Each day object: {{"day_number": int, "day_name": string, "theme": string, "activities": [{{"time", "title", "place_name", "description", "location", "tag", "map_query", "transport_to_next": {{"mode", "duration", "cost", "instructions"}}}}]}}
Use real, specific venue names in {destination} that do NOT repeat these already-placed ones: {', '.join(sorted(used_places))[:800] or 'none'}."""
                    fill_response = self._invoke_llm([SystemMessage(content=fill_prompt)])
                    fill_parsed = _try_parse_json(_safe_message_content(fill_response))
                    if isinstance(fill_parsed, list):
                        for day in fill_parsed:
                            if not isinstance(day, dict) or not day.get("activities"):
                                continue
                            num = day.get("day_number")
                            if not isinstance(num, int) or num in seen_numbers or num not in missing:
                                # adopt the next still-missing day number
                                num = next((m for m in missing if m not in seen_numbers), None)
                                if num is None:
                                    continue
                                day["day_number"] = num
                            seen_numbers.add(num)
                            day.setdefault("day_name", f"Day {num}")
                            days_list.append(day)
                except Exception as fill_err:
                    print(f"[WARNING] Missing-day LLM completion failed: {fill_err}")

                # Guaranteed backfill: any day the LLM still didn't produce
                still_missing = [d for d in range(1, duration + 1) if d not in seen_numbers]
                if still_missing:
                    days_list.extend(_build_fallback_itinerary_days(destination, still_missing, state.get('interests', [])))
                    print(f"[LENGTH] Template-backfilled remaining days {still_missing}")

            parsed["days"] = sorted(days_list, key=lambda d: d["day_number"])
            print(f"[LENGTH] Final itinerary: {len(parsed['days'])}/{duration} days")

        # If parsing fails or output is invalid, provide a structured fallback
        if not parsed or not isinstance(parsed, dict):
            destination = state.get('destination', 'your destination')
            duration = state.get('duration', 3)
            
            # Create a basic but valid structure with sample activities
            parsed = {
                "trip_title": f"Discover {destination}",
                "overview": f"Experience the best of {destination} with this carefully curated {duration}-day itinerary featuring local culture, cuisine, and iconic landmarks.",
                "sustainability_score": 80,
                "price_range": state.get("budget_range", "Premier"),
                "concierge_note": f"Welcome to {destination}! We've prepared a wonderful journey showcasing the destination's highlights and hidden gems.",
                "days": []
            }
            
            # Real, named places so even this last-resort path shows venues the traveller
            # can actually find — and that resolve to their own photographs.
            # Full requested duration: no 3-day cap.
            if multi_city:
                parsed["days"] = _multi_stop_fallback_days(stops, state.get('interests', []))
            else:
                parsed["days"] = _build_fallback_itinerary_days(
                    destination, list(range(1, duration + 1)), state.get('interests', [])
                )

        # Multi-city: attach stop allocations, per-leg local currencies and the
        # city label for each day, whichever path produced the days.
        if isinstance(parsed, dict):
            parsed = _merge_itinerary_stops_and_legs(parsed, stops, budget_tier)

        # Enrich itinerary with Scrapling FAST travel + flight booking data (parallel, ~1s)
        try:
            # Reuse scrapling data from transport if available, else fetch fresh
            existing_scrapling = state.get("agent_outputs", {}).get("transport_mobility", {}).get("scrapling_data")
            if existing_scrapling:
                scrapling_enrich = existing_scrapling
            else:
                scrapling_enrich = get_scrapling_travel_data(
                    destination, origin=state.get('origin', ''), travel_dates=state.get('travel_dates', ''),
                    interests=state.get('interests', []), budget=budget_tier
                )
            if scrapling_enrich and isinstance(parsed, dict):
                parsed["travel_details"] = scrapling_enrich.get("travel_details", "")
                parsed["flight_booking_details"] = scrapling_enrich.get("flight_booking_details", {})
                parsed["hotel_booking_details"] = scrapling_enrich.get("hotel_booking_details", {})
                parsed["useful_links"] = scrapling_enrich.get("useful_links", [])
                parsed["sources"] = scrapling_enrich.get("sources", [])[:15]
                parsed["scrapling_enriched"] = True
                print(f"[Scrapling] Itinerary enriched with flight links: {len(parsed['flight_booking_details'].get('links', []))} links")
        except Exception as enrich_err:
            print(f"[WARNING] Itinerary scrapling enrichment failed: {enrich_err}")

        agent_outputs = state.get("agent_outputs", {})
        agent_outputs["itinerary_planner"] = {
            "response": response_text,
            "output": parsed,
            "timestamp": datetime.now().isoformat(),
            "status": "completed"
        }
        
        new_state = state.copy()
        new_state["messages"] = state.get("messages", []) + [response]
        new_state["current_agent"] = "itinerary_planner"
        new_state["agent_outputs"] = agent_outputs
        return new_state

    
    def _tool_executor_agent(self, state: TravelPlanState) -> TravelPlanState:
        last_message = state['messages'][-1] if state.get("messages") else None
        if not last_message:
            return state
            
        content = _safe_message_content(last_message)
        if "NEED_SEARCH" in content:
            try:
                # Extract search query
                search_query = content.split("NEED_SEARCH:")[1].strip()
                current_agent = state.get("current_agent", "")
                
                print(f"[TOOL] Executing search for {current_agent}: {search_query}")
                
                # Determine which tool to use
                search_query_lower = search_query.lower()
                if "weather" in search_query_lower or current_agent == "weather_analyst":
                    tool_result = search_weather_info.invoke({"destination": search_query})
                elif "hotel" in search_query_lower or "stay" in search_query_lower:
                    tool_result = search_hotels.invoke({"destination": search_query, "budget": state.get('budget_range', 'Premier'), "accommodation_type": state.get('accommodation_preference', '')})
                elif "restaurant" in search_query_lower or "food" in search_query_lower:
                    tool_result = search_restaurants.invoke({"destination": search_query, "dietary": ', '.join(state.get('dietary_requirements', []))})
                elif "attraction" in search_query_lower or "activity" in search_query_lower:
                    tool_result = search_attractions.invoke({"destination": search_query})
                elif "budget" in search_query_lower or "cost" in search_query_lower or current_agent == "budget_optimizer":
                    tool_result = search_budget_info.invoke({"destination": search_query})
                elif "tip" in search_query_lower or "culture" in search_query_lower or current_agent == "local_expert":
                    tool_result = search_local_tips.invoke({"destination": search_query})
                elif "car rental" in search_query_lower:
                    tool_result = search_car_rentals.invoke({"destination": search_query})
                elif "transit" in search_query_lower and "real-time" in search_query_lower:
                    tool_result = search_real_time_transit_info.invoke({"destination": search_query})
                elif "transport" in search_query_lower or "metro" in search_query_lower or "taxi" in search_query_lower:
                    tool_result = search_local_transport_options.invoke({"destination": search_query})
                elif "blog" in search_query_lower or "guide" in search_query_lower or "rag" in search_query_lower:
                    tool_result = search_travel_blogs.invoke({"query": search_query})
                else:
                    tool_result = search_destination_info.invoke(search_query)
                
                # Create result message
                result_message = AIMessage(content=f"Search Results:\n\n{tool_result}")
                
                new_state = state.copy()
                new_state["messages"] = state.get("messages", []) + [result_message]
                
                # Update agent outputs with search status
                agent_outputs = state.get("agent_outputs", {})
                if current_agent:
                    agent_outputs[current_agent]["search_results"] = tool_result
                new_state["agent_outputs"] = agent_outputs
                
                return new_state
                
            except Exception as e:
                error_msg = f"Error executing tool: {str(e)}"
                error_message = AIMessage(content=error_msg)
                new_state = state.copy()
                new_state["messages"] = state.get("messages", []) + [error_message]
                return new_state
        
        return state
    def _agent_router(self, state: TravelPlanState) -> str:
        """Router to determine next step from specialized agents"""
        # Route to tool_executor if a search is requested
        messages = state.get("messages", [])
        if messages:
            last = messages[-1]
            content = getattr(last, "content", "") or ""
            if "NEED_SEARCH" in content:
                return "tools"
        return "coordinator"

    def answer_place_question(self, place: str, question: str, conversation_history: Optional[List[Dict[str, str]]] = None) -> dict:
        """Answer a question about a specific place using web research + LLM.
        This is an isolated method — NOT added to the StateGraph.
        Returns dict with answer_markdown, location, facts, sources, followup_suggestions.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Step 1 & 2: Geocode AND search IN PARALLEL (biggest speed win)
        location: dict = {}
        web_context: str = ""
        with ThreadPoolExecutor(max_workers=2) as executor:
            geo_future = executor.submit(geocode_place, place)
            search_future = executor.submit(search_place_comprehensive, place, question)
            try:
                for future in as_completed([geo_future, search_future], timeout=60):
                    try:
                        if future is geo_future:
                            location = future.result()
                        else:
                            web_context = future.result()
                    except Exception as e:
                        print(f"[WARNING] Parallel task failed: {e}")
            except TimeoutError:
                print("[WARNING] Parallel geocode/search timed out, collecting partial results")
                if geo_future.done():
                    try:
                        location = geo_future.result()
                    except Exception as e:
                        print(f"[WARNING] Geocode result failed: {e}")
                if search_future.done():
                    try:
                        web_context = search_future.result()
                    except Exception as e:
                        print(f"[WARNING] Search result failed: {e}")

        # Step 3: Build conversation history string (truncated)
        history_str = ""
        if conversation_history:
            history_parts = []
            for msg in conversation_history[-4:]:
                role = msg.get("role", "user")
                content = msg.get("content", "")[:200]
                history_parts.append(f"{role.capitalize()}: {content}")
            history_str = "\n".join(history_parts)

        # Step 4: Build messages for LLM (truncated web_context to save tokens)
        location_str = (
            f"{location.get('display_name', 'Unknown')} "
            f"({location.get('lat', 'N/A')}, {location.get('lng', 'N/A')})"
        ) if location else "Unknown location"

        # Truncate web context to fit within LLM context window efficiently
        truncated_context = web_context[:3000] if len(web_context) > 3000 else web_context

        system_prompt = (
            "You are XPLORA, an expert travel assistant. Answer from the web context below when it is relevant. "
            "If the web context is empty, irrelevant, or says no results were found, answer from your own travel "
            "knowledge and add one short italic note that details should be verified. NEVER reply with just 'Not found'. "
            "Cite sources as [1][2] only when web context was used. "
            "Format: ## Direct Answer, ## Key Details (bullets), ## Practical Info."
        )

        human_prompt = (
            f"Place: {place} ({location_str})\n"
            f"Question: {question}\n"
            f"Web Context:\n{truncated_context}\n"
        )
        if history_str:
            human_prompt += f"\nConversation:\n{history_str}\n"

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ]

        # Step 5: Invoke LLM
        llm_response = self._invoke_llm(messages)
        answer_text = _safe_message_content(llm_response)

        # Step 6: Handle LLM_UNAVAILABLE — synthesize answer from web context
        if "LLM_UNAVAILABLE" in answer_text:
            print("[FALLBACK] LLM unavailable for place Q&A, synthesizing from web context")
            answer_text = (
                f"## Answer about {place}\n\n"
                f"*Note: AI assistant is temporarily unavailable. Below are web search results.*\n\n"
                f"### Raw Search Results\n\n{web_context}\n\n"
                f"---\n"
                f"For a more detailed AI-curated answer, please try again in a few moments."
            )

        # Step 7: Extract sources (dedup already done in search_place_comprehensive)
        sources = extract_sources_from_text(web_context)[:10]

        # Step 8: Generate facts from answer
        facts: list = []
        answer_lower = answer_text.lower()
        fact_patterns = [
            ("entry fee", "Entry Fee"), ("admission", "Admission"),
            ("opening hours", "Opening Hours"), ("best time", "Best Time"),
            ("wheelchair", "Accessibility"), ("accessible", "Accessibility"),
            ("timings", "Timings"), ("free entry", "Entry Fee"),
            ("ticket", "Ticket Info"),
        ]
        for pattern, label in fact_patterns:
            if pattern in answer_lower:
                for line in answer_text.split("\n"):
                    if pattern in line.lower() and len(line.strip()) < 300:
                        clean = line.strip().lstrip("#*-• ").strip()
                        if clean and not any(f["label"] == label for f in facts):
                            facts.append({"label": label, "value": clean[:150]})
                            break
        if location and not facts:
            facts = [
                {"label": "Location", "value": location.get("display_name", place)},
                {"label": "Type", "value": location.get("type", "place")},
            ]

        # Step 9: Build follow-up suggestions
        followup_suggestions: list = []
        if place:
            followup_suggestions = [
                f"What are the opening hours for {place}?",
                f"Is {place} crowded on weekends?",
                f"Nearby food options to {place}?",
            ]

        # Step 10: Build Google Maps URLs
        lat = location.get("lat")
        lng = location.get("lng")
        google_maps_url = ""
        directions_url = ""
        if lat and lng:
            google_maps_url = f"https://www.google.com/maps/search/?api=1&query={lat},{lng}"
            directions_url = f"https://www.google.com/maps/dir/?api=1&destination={lat},{lng}"

        location_data = {
            "display_name": location.get("display_name", place) if location else place,
            "lat": lat if lat else 0,
            "lng": lng if lng else 0,
            "address": location.get("address", "") if location else "",
            "type": location.get("type", "place") if location else "place",
            "google_maps_url": google_maps_url,
            "directions_url": directions_url,
        }

        return {
            "place": place,
            "question": question,
            "answer_markdown": answer_text,
            "location": location_data,
            "facts": facts,
            "sources": sources,
            "followup_suggestions": followup_suggestions,
        }

    def generate_itinerary_description(self, destination: str, origin: str = "", travel_dates: str = "", interests: Optional[List[str]] = None, budget: str = "Premier", duration: int = 3) -> Dict[str, Any]:
        """Generate comprehensive itinerary description with ALL travel details, flight booking details and links
        using Scrapling FAST search. This is the primary method for 'itinerary description towards a particular destination'.

        Uses Scrapling parallel scraping for maximum speed, then enriches with LLM if available.
        NEVER throws — always returns structured data with links.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        interests = interests or []
        print(f"[Scrapling] Generating itinerary description for {destination} (origin={origin}, dates={travel_dates})")

        # Run scrapling travel search + geocode in parallel for speed
        scrapling_data: Dict[str, Any] = {}
        location: Dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=2) as executor:
            f_scrape = executor.submit(
                get_scrapling_travel_data, destination, origin, travel_dates, interests, budget
            )
            f_geo = executor.submit(geocode_place, destination)
            for fut in as_completed([f_scrape, f_geo], timeout=25):
                try:
                    if fut == f_scrape:
                        scrapling_data = fut.result() or {}
                    else:
                        location = fut.result() or {}
                except Exception as e:
                    print(f"[Scrapling] parallel task error: {e}")

        # Fallback if scrapling_data empty
        if not scrapling_data:
            scrapling_data = get_scrapling_travel_data(destination, origin, travel_dates, interests, budget)

        # Build comprehensive description
        travel_details = scrapling_data.get("travel_details", "")
        flight_details = scrapling_data.get("flight_booking_details", {})
        hotel_details = scrapling_data.get("hotel_booking_details", {})
        useful_links = scrapling_data.get("useful_links", [])
        sources = scrapling_data.get("sources", [])

        # Generate LLM description if available, otherwise synthesize
        description_md = ""
        try:
            system_prompt = (
                f"You are XPLORA's itinerary architect. Write a compelling 300-400 word itinerary description "
                f"for {destination} ({duration} days, interests: {', '.join(interests) or 'general'}, budget: {budget}). "
                f"Use the travel details below. Include day themes, must-see attractions, food, and transport tips. "
                f"Format with ## Overview, ## Day Highlights, ## Travel Tips. Cite sources as [1][2]."
            )
            human_prompt = f"Destination: {destination}\nTravel Details:\n{travel_details[:2500]}\n\nFlight Info:\n{flight_details.get('summary','')[:500]}"
            resp = self._invoke_llm([SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)])
            txt = _safe_message_content(resp)
            if "LLM_UNAVAILABLE" not in txt and len(txt) > 100:
                description_md = txt
        except Exception as e:
            print(f"[Scrapling] LLM description failed: {e}")

        if not description_md:
            description_md = (
                f"## Discover {destination} — Your {duration}-Day Journey\n\n"
                f"Experience the best of {destination} with curated highlights, local flavors, and seamless transport. "
                f"Interests: {', '.join(interests) or 'sightseeing'} | Budget: {budget}\n\n"
                f"### Highlights\n{travel_details[:800]}\n\n"
                f"### Getting There\n{flight_details.get('summary','Check flight booking links below.')[:500]}\n"
            )

        lat = location.get("lat", 0) if location else 0
        lng = location.get("lng", 0) if location else 0

        return {
            "destination": destination,
            "origin": origin,
            "duration": duration,
            "travel_dates": travel_dates,
            "description_markdown": description_md,
            "travel_details": travel_details,
            "flight_booking_details": flight_details,
            "hotel_booking_details": hotel_details,
            "useful_links": useful_links,
            "sources": sources[:15],
            "location": {
                "display_name": location.get("display_name", destination) if location else destination,
                "lat": lat,
                "lng": lng,
                "address": location.get("address", "") if location else "",
                "google_maps_url": f"https://www.google.com/maps/search/?api=1&query={lat},{lng}" if lat and lng else "",
            },
            "scrapling_enriched": True,
            "generated_at": datetime.now().isoformat(),
        }
