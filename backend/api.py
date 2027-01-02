import sys
import os
import secrets
import time
import uuid
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Annotated
from fastapi import APIRouter, BackgroundTasks, Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, EmailStr, Field, field_validator
from typing import List, Optional, Dict, Any, ClassVar
import json
from dotenv import load_dotenv
load_dotenv()

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.agents import LangTravelAgents, TravelPlanState
from db.database import (
    bootstrap as db_bootstrap,
    claim_password_reset_attempt,
    consume_password_reset_otp,
    create_journal_entry,
    create_password_reset_otp,
    create_user, delete_itinerary, delete_journal_entry, get_itinerary,
    get_journal_entry, get_latest_password_reset_otp,
    get_place_cache, get_rating_stats, get_trip_ratings, get_user_by_email,
    get_user_by_id, get_user_session, list_journal_entries,
    list_user_itineraries,
    clear_rate_limit_bucket, rate_limit_hits, record_rate_limit_hit,
    save_itinerary, save_trip_rating, set_place_cache, update_journal_entry,
    update_user_password,
    verify_credentials,
)
from backend.compare import build_comparison
from backend.destination_data import find_destination, list_destinations
from backend.web_compare import build_hybrid_comparison
from backend import auth
from config.api_config import get_api_status
from config.mail_config import get_mail_config

app = FastAPI()

# Singleton agent system — initialized once, reused across requests
_agent_system: Optional[LangTravelAgents] = None

def get_agent_system() -> LangTravelAgents:
    global _agent_system
    if _agent_system is None:
        _agent_system = LangTravelAgents()
    return _agent_system


@app.on_event("startup")
async def _connect_neon():
    """Create the Neon schema up front. Never fatal: the health check must still
    answer even with a bad DATABASE_URL so the deploy is not marked unhealthy."""
    db_bootstrap()


# Enable CORS for the React frontend. allow_credentials is required for the
# session cookie to survive the cross-origin call from the Vercel frontend.
# The deployed production origin is always allowed (belt-and-braces) so the
# live site works even if CORS_ORIGINS is missing or stale in the environment;
# CORS_ORIGINS adds any extra origins (e.g. local dev) on top of that.
_PROD_ORIGINS = {"https://xplora-travel-agent.vercel.app"}
_env_origins = {
    o.strip().rstrip("/")
    for o in (os.getenv("CORS_ORIGINS") or "http://localhost:3000").split(",")
    if o.strip()
}
_ALLOWED_ORIGINS = sorted(_PROD_ORIGINS | _env_origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


@app.middleware("http")
async def csrf_origin_guard(request: Request, call_next):
    """Reject state-changing requests from foreign browser origins.

    The session is an HTTP-only cookie (SameSite=None in production because the
    frontend and API are different sites), so without this an attacker's page
    could make a signed-in visitor's browser POST on their behalf. Browsers send
    ``Origin`` on cross-site writes; Bearer-token API clients send no Origin and
    cannot be forged by a third-party page, so they pass through.
    """
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return await call_next(request)
    origin = (request.headers.get("origin") or "").strip().rstrip("/")
    if origin and origin not in _ALLOWED_ORIGINS:
        return JSONResponse(status_code=403, content={"detail": "Request origin not allowed."})
    return await call_next(request)

@app.get("/")
async def health_check():
    """Lightweight health endpoint — Render's deploy health check hits `/`.
    Must stay free of DB/agent calls so cold boots respond quickly."""
    return {
        "status": "ok",
        "service": "xplora-backend",
        # Render injects RENDER_GIT_COMMIT on each deploy — lets us confirm the
        # live service is running the latest pushed commit.
        "commit": (os.getenv("RENDER_GIT_COMMIT") or "")[:7] or None,
        "branch": os.getenv("RENDER_GIT_BRANCH") or None,
        # Transport only — never exposes the key. "console" means no email
        # credentials are set on this deployment.
        "mail_provider": get_mail_config().provider,
        "api_status": get_api_status(),
    }

# ════════════════════════ accounts & sessions ════════════════════════

_dummy_hash_value = None


def _dummy_hash():
    """Hashed once so a sign-in attempt against an unknown email still costs the
    same as a real password check (no user-enumeration timing oracle)."""
    global _dummy_hash_value
    if _dummy_hash_value is None:
        _dummy_hash_value = auth.hash_password("xplora-timing-equaliser")
    return _dummy_hash_value


# Cookie is the primary transport; Bearer is accepted for API clients and tests.
_bearer = HTTPBearer(auto_error=False)
BearerCreds = Annotated[Optional[HTTPAuthorizationCredentials], Depends(_bearer)]


def _token_from_request(request: Request, bearer_creds: Optional[HTTPAuthorizationCredentials]) -> Optional[str]:
    if bearer_creds is not None:
        return bearer_creds.credentials
    return request.cookies.get(auth.COOKIE_NAME)


async def _resolve_user(request: Request, bearer_creds: BearerCreds) -> Optional[dict]:
    decoded = auth.decode_token(_token_from_request(request, bearer_creds))
    if decoded is None:
        return None
    user_id, token_version = decoded
    try:
        user = get_user_session(user_id)
    except Exception as e:
        print(f"session lookup failed: {e}")
        return None
    if not user:
        return None
    # A password reset bumps token_version; tokens minted before it are dead.
    # Tokens issued before this check existed carried no "ver" claim and decode
    # as 0, which still matches users who have never reset their password.
    if int(user.get("token_version") or 0) != token_version:
        return None
    return {k: v for k, v in user.items() if k not in ("token_version", "password_hash")}


OptionalUser = Annotated[Optional[dict], Depends(_resolve_user)]


async def require_user(user: OptionalUser) -> dict:
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in to continue")
    return user


CurrentUser = Annotated[dict, Depends(require_user)]


def _public_user(user: dict) -> dict:
    """User fields that are safe to return in a response (no token_version)."""
    return {k: v for k, v in user.items() if k not in ("token_version", "password_hash")}


def _issue_session(response: Response, user: dict) -> None:
    secure = auth.cookie_secure()
    response.set_cookie(
        key=auth.COOKIE_NAME,
        value=auth.create_token(user),
        max_age=auth.cookie_max_age(),
        path="/",
        httponly=True,
        secure=secure,
        # The frontend (*.vercel.app) and this API (*.onrender.com) are different
        # sites, so a Lax cookie is dropped on the cross-site fetch and every
        # signed-in request would look anonymous. None+Secure is the only value
        # browsers send cross-site; local http:// dev keeps Lax because None
        # requires Secure.
        samesite="none" if secure else "lax",
    )


class SignUpRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=200)
    confirm_password: Optional[str] = None
    display_name: Optional[str] = Field(default=None, max_length=80)


class SignInRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=200)


# ───────────────────────── shared rate limiting ─────────────────────────
# Counters live in Postgres so the limits hold across Render workers/restarts.
# If the database is unreachable we fall back to a per-process counter rather
# than failing open.

_fallback_hits: Dict[str, List[float]] = defaultdict(list)


def _client_ip(request: Request) -> str:
    # Render terminates TLS in front of the app and records the caller in
    # True-Client-IP. X-Forwarded-For is append-only, so the RIGHTMOST entry is
    # the address our proxy saw; the leftmost entries are client-supplied and
    # spoofable. Fall back to the socket peer when neither header is present.
    trusted = (request.headers.get("true-client-ip") or "").strip()
    if trusted:
        return trusted
    forwarded = [p.strip() for p in (request.headers.get("x-forwarded-for") or "").split(",") if p.strip()]
    if forwarded:
        return forwarded[-1]
    return request.client.host if request.client else "unknown"


def _rate_limited(bucket: str, window_seconds: int, max_hits: int) -> bool:
    """True when ``bucket`` already has ``max_hits`` events in the window."""
    try:
        return len(rate_limit_hits(bucket, window_seconds)) >= max_hits
    except Exception as e:
        print(f"rate-limit lookup failed, using process-local counter: {e}")
        now = time.time()
        hits = [t for t in _fallback_hits[bucket] if now - t < window_seconds]
        _fallback_hits[bucket] = hits
        return len(hits) >= max_hits


def _record_hit(bucket: str, window_seconds: int) -> None:
    try:
        record_rate_limit_hit(bucket, window_seconds)
    except Exception as e:
        print(f"rate-limit record failed: {e}")
        _fallback_hits[bucket].append(time.time())


def _enforce_rate_limit(request: Request, scope: str, window_seconds: int, max_hits: int) -> None:
    """Raise 429 when this client has spent its allowance for ``scope``."""
    bucket = f"{scope}:{_client_ip(request)}"
    if _rate_limited(bucket, window_seconds, max_hits):
        raise HTTPException(status_code=429, detail="Too many requests. Please try again in a few minutes.")
    _record_hit(bucket, window_seconds)


def _enforce_user_rate_limit(
    request: Request, user: dict, scope: str, window_seconds: int, max_hits: int
) -> None:
    """Per-account quota for expensive endpoints, plus a per-IP backstop.

    The per-user bucket keeps one account (or one stolen session) from running
    up provider bills; the per-IP bucket stops one client cycling accounts.
    """
    user_bucket = f"{scope}:user:{user.get('id')}"
    ip_bucket = f"{scope}:ip:{_client_ip(request)}"
    if _rate_limited(user_bucket, window_seconds, max_hits) or _rate_limited(
        ip_bucket, window_seconds, max_hits * 2
    ):
        raise HTTPException(
            status_code=429,
            detail="You've reached the limit for now. Please try again later.",
        )
    _record_hit(user_bucket, window_seconds)
    _record_hit(ip_bucket, window_seconds)


# Sign-in throttling: per email (credential stuffing against one account) and
# per IP (spraying many accounts). Failures only are counted for the email key.
_LOGIN_WINDOW_SECONDS = 300
_LOGIN_MAX_FAILURES = 8
_LOGIN_IP_MAX_FAILURES = 60


auth_router = APIRouter(prefix="/api/auth", tags=["auth"])


@auth_router.post("/signup", status_code=201)
async def signup(req: SignUpRequest, response: Response):
    problem = auth.password_problem(req.password, req.confirm_password)
    if problem:
        raise HTTPException(status_code=422, detail=problem)
    user = create_user(req.email, auth.hash_password(req.password), req.display_name)
    if user is None:
        raise HTTPException(status_code=409, detail="That email is already registered. Sign in instead.")
    _issue_session(response, user)
    return {"user": _public_user(user)}


@auth_router.post("/login")
async def login(req: SignInRequest, response: Response, request: Request):
    key = req.email.lower().strip()
    ip = _client_ip(request)
    email_bucket = f"login:email:{key}"
    ip_bucket = f"login:ip:{ip}"
    if _rate_limited(email_bucket, _LOGIN_WINDOW_SECONDS, _LOGIN_MAX_FAILURES) or _rate_limited(
        ip_bucket, _LOGIN_WINDOW_SECONDS, _LOGIN_IP_MAX_FAILURES
    ):
        raise HTTPException(status_code=429, detail="Too many sign-in attempts. Try again in a few minutes.")
    user, reason = verify_credentials(req.email, req.password)
    if reason == "db_error":
        raise HTTPException(status_code=503, detail="Database unavailable. Please retry.")
    if user is None:
        _record_hit(email_bucket, _LOGIN_WINDOW_SECONDS)
        _record_hit(ip_bucket, _LOGIN_WINDOW_SECONDS)
        if reason == "unknown_email":
            _dummy_hash()  # equalise response time for unknown emails
        # Deliberately vague: never reveal whether the email exists.
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    # Successful sign-in clears the email failure count but not the IP one,
    # so a valid account cannot be used to reset an IP's spray allowance.
    try:
        clear_rate_limit_bucket(email_bucket)
    except Exception as e:
        print(f"rate-limit clear failed: {e}")
        _fallback_hits.pop(email_bucket, None)
    _issue_session(response, user)
    return {"user": _public_user(user)}


@auth_router.post("/logout")
async def logout(response: Response):
    response.delete_cookie(auth.COOKIE_NAME, path="/")
    return {"ok": True}


# ─────────────────────── password reset via email OTP ───────────────────────

class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    email: EmailStr
    otp: str = Field(min_length=6, max_length=6, pattern=r"^\d{6}$")
    new_password: str = Field(min_length=8, max_length=200)
    confirm_password: Optional[str] = None


_FORGOT_WINDOW_SECONDS = 900
_FORGOT_MAX_REQUESTS = 5
_FORGOT_COOLDOWN_SECONDS = 30
_FORGOT_IP_MAX_REQUESTS = 20
_RESET_IP_MAX_REQUESTS = 50

_RESET_SENT_MESSAGE = (
    "If an account exists for that email, we've sent a 6-digit code. "
    f"It expires in {auth.RESET_OTP_TTL_MINUTES} minutes."
)
_RESET_BAD_CODE = "That code is incorrect or has expired."


def _forgot_rate_limited(email_key: str, ip: str) -> bool:
    # Per-email: max sends per window plus a minimum gap between sends.
    email_bucket = f"forgot:email:{email_key}"
    if _rate_limited(email_bucket, _FORGOT_WINDOW_SECONDS, _FORGOT_MAX_REQUESTS):
        return True
    try:
        hits = rate_limit_hits(email_bucket, _FORGOT_COOLDOWN_SECONDS)
        if hits:
            return True
    except Exception:
        pass
    # Per-IP: stops one client hammering many different addresses.
    if _rate_limited(f"forgot:ip:{ip}", _FORGOT_WINDOW_SECONDS, _FORGOT_IP_MAX_REQUESTS):
        return True
    return False


@auth_router.post("/forgot-password")
async def forgot_password(req: ForgotPasswordRequest, request: Request):
    email_key = req.email.lower().strip()
    ip = _client_ip(request)
    if _forgot_rate_limited(email_key, ip):
        raise HTTPException(
            status_code=429,
            detail="Please wait a moment before requesting another code.",
        )
    _record_hit(f"forgot:email:{email_key}", _FORGOT_WINDOW_SECONDS)
    _record_hit(f"forgot:ip:{ip}", _FORGOT_WINDOW_SECONDS)

    try:
        user = get_user_by_email(req.email)
    except Exception as e:
        print(f"forgot-password lookup failed: {e}")
        raise HTTPException(status_code=503, detail="Database unavailable. Please retry.")

    if user:
        otp = f"{secrets.randbelow(1_000_000):06d}"
        expires_at = datetime.now(timezone.utc) + timedelta(
            minutes=auth.RESET_OTP_TTL_MINUTES
        )
        try:
            otp_id = create_password_reset_otp(
                user["id"], auth.hash_password(otp), expires_at
            )
        except Exception as e:
            print(f"forgot-password store failed: {e}")
            raise HTTPException(status_code=503, detail="Could not create a reset code. Please retry.")

        from backend.mailer import send_password_reset_otp

        sent = send_password_reset_otp(
            to_email=user["email"],
            user_name=user.get("display_name"),
            otp=otp,
        )
        if not sent:
            if otp_id:
                consume_password_reset_otp(otp_id, user["id"])
            raise HTTPException(
                status_code=503,
                detail="We couldn't send the email right now. Please try again in a moment.",
            )

    return {"message": _RESET_SENT_MESSAGE}


@auth_router.post("/reset-password")
async def reset_password(req: ResetPasswordRequest, request: Request):
    problem = auth.password_problem(req.new_password, req.confirm_password)
    if problem:
        raise HTTPException(status_code=422, detail=problem)

    # Per-IP cap on verification attempts: the 5-attempt limit below is per OTP
    # row, so without this an attacker could request fresh codes and keep
    # guessing forever.
    ip = _client_ip(request)
    if _rate_limited(f"reset:ip:{ip}", _FORGOT_WINDOW_SECONDS, _RESET_IP_MAX_REQUESTS):
        raise HTTPException(status_code=429, detail="Too many attempts. Please wait a few minutes.")
    _record_hit(f"reset:ip:{ip}", _FORGOT_WINDOW_SECONDS)

    try:
        user = get_user_by_email(req.email)
        row = get_latest_password_reset_otp(user["id"]) if user else None
    except Exception as e:
        print(f"reset-password lookup failed: {e}")
        raise HTTPException(status_code=503, detail="Database unavailable. Please retry.")

    if (
        not user
        or not row
        or not row.get("valid")
        or int(row.get("attempts") or 0) >= auth.RESET_OTP_MAX_ATTEMPTS
    ):
        # Equalise timing for unknown emails / missing codes.
        auth.verify_password(req.otp, _dummy_hash())
        raise HTTPException(status_code=400, detail=_RESET_BAD_CODE)

    # Claim the attempt atomically BEFORE verifying, so parallel guesses
    # cannot all pass the cap check above and race each other.
    try:
        claimed = claim_password_reset_attempt(
            row["id"], user["id"], auth.RESET_OTP_MAX_ATTEMPTS
        )
    except Exception as e:
        print(f"reset-password attempt claim failed: {e}")
        raise HTTPException(status_code=503, detail="Database unavailable. Please retry.")
    if not claimed:
        raise HTTPException(status_code=400, detail=_RESET_BAD_CODE)

    if not auth.verify_password(req.otp, row["code_hash"]):
        # The claim above already incremented attempts; nothing else to do.
        raise HTTPException(status_code=400, detail=_RESET_BAD_CODE)

    try:
        # Consume atomically: two concurrent requests with the correct code
        # could both pass verify, but only one wins the conditional UPDATE.
        consumed = consume_password_reset_otp(row["id"], user["id"])
    except Exception as e:
        print(f"reset-password consume failed: {e}")
        raise HTTPException(status_code=503, detail="Could not update your password. Please retry.")
    if not consumed:
        raise HTTPException(status_code=400, detail=_RESET_BAD_CODE)

    try:
        # update_user_password also bumps token_version, revoking every
        # session issued before this reset (including a stolen one).
        update_user_password(user["id"], auth.hash_password(req.new_password))
    except Exception as e:
        print(f"reset-password update failed: {e}")
        raise HTTPException(status_code=503, detail="Could not update your password. Please retry.")

    return {"message": "Your password has been updated. Sign in with your new password."}


@auth_router.get("/me")
async def me(user: CurrentUser):
    return {"user": _public_user(user)}


@auth_router.get("/itineraries")
async def my_itineraries(user: CurrentUser, limit: int = 50):
    return {"itineraries": list_user_itineraries(user["id"], limit=limit)}


@auth_router.get("/itineraries/{itinerary_id}")
async def my_itinerary(itinerary_id: int, user: CurrentUser):
    stored = get_itinerary(itinerary_id, user_id=user["id"])
    if not stored:
        raise HTTPException(status_code=404, detail="Itinerary not found")
    stored["itinerary_data"] = stored.get("itinerary_data") or {}
    return stored


@auth_router.delete("/itineraries/{itinerary_id}")
async def delete_my_itinerary(itinerary_id: int, user: CurrentUser):
    if not delete_itinerary(itinerary_id, user["id"]):
        raise HTTPException(status_code=404, detail="Itinerary not found")
    return {"ok": True}


app.include_router(auth_router)


class StopAllocation(BaseModel):
    city: str
    days: int = 1

    @field_validator('city')
    @classmethod
    def city_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError('Each stop needs a city name.')
        return v.strip()

    @field_validator('days')
    @classmethod
    def days_must_be_valid(cls, v: int) -> int:
        if v < 1 or v > 14:
            raise ValueError('Each stop must have between 1 and 14 days.')
        return v


class PlanRequest(BaseModel):
    origin: Optional[str] = ""
    destination: str
    duration: int = 3
    # Optional multi-city itinerary: [{city, days}, ...] in visit order.
    stops: Optional[List[StopAllocation]] = None
    budget: str = "Premier"
    interests: List[str] = ["Wellness", "Gastronomy"]
    travel_dates: Optional[str] = ""
    group_size: Optional[int] = 2
    group_type: Optional[str] = "Couple"
    dietary_requirements: Optional[List[str]] = []
    accessibility: Optional[List[str]] = []
    pace: Optional[str] = "Moderate"
    accommodation_preference: Optional[str] = "No preference"
    occasion: Optional[str] = ""
    language_preference: Optional[str] = "English only"
    risk_tolerance: Optional[str] = "Balanced"
    title: Optional[str] = ""

    VALID_BUDGETS: ClassVar[List[str]] = ["Essential", "Premier", "Elite", "Legendary"]
    VALID_PACES: ClassVar[List[str]] = ["Relaxed", "Moderate", "Active", "Intense"]
    VALID_GROUP_TYPES: ClassVar[List[str]] = ["Solo", "Couple", "Family", "Friends", "Business"]
    VALID_RISK_TOLERANCES: ClassVar[List[str]] = ["Conservative", "Balanced", "Adventurous"]
    VALID_OCCASIONS: ClassVar[List[str]] = ["", "Honeymoon", "Birthday", "Anniversary", "Graduation", "Proposal", "Retirement", "Festival/Celebration"]
    VALID_ACCOMMODATION: ClassVar[List[str]] = ["No preference", "Hotel", "Hostel", "Airbnb/Vacation Rental", "Boutique/Heritage Stay", "Camping/Glamping", "Luxury Resort"]
    VALID_LANGUAGE: ClassVar[List[str]] = ["English only", "Basic local phrases", "Conversational local", "Fluent local"]
    VALID_INTERESTS: ClassVar[List[str]] = [
        "Wellness", "Gastronomy", "Photography", "History", "Adventure", "Art",
        "Nature & Outdoors", "Nightlife", "Shopping", "Sports", "Architecture",
        "Music & Festivals", "Wildlife", "Spirituality"
    ]
    VALID_DIETARY: ClassVar[List[str]] = [
        "Vegetarian", "Vegan", "Halal", "Kosher", "Gluten-free",
        "Nut allergy", "Lactose intolerant", "No restrictions"
    ]
    VALID_ACCESSIBILITY: ClassVar[List[str]] = [
        "Wheelchair", "Limited mobility", "Stroller-friendly",
        "Visual support", "Hearing support", "None"
    ]

    @field_validator('destination')
    @classmethod
    def destination_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError('Destination is required.')
        return v.strip()

    @field_validator('duration')
    @classmethod
    def duration_must_be_valid(cls, v: int) -> int:
        if v < 1 or v > 21:
            raise ValueError('Duration must be between 1 and 21 days.')
        return v

    @field_validator('stops')
    @classmethod
    def stops_must_be_valid(cls, v: Optional[List[StopAllocation]]) -> Optional[List[StopAllocation]]:
        if not v:
            return v
        if len(v) > 5:
            raise ValueError('A trip can have up to 5 city stops.')
        total = sum(stop.days for stop in v)
        if total > 21:
            raise ValueError('A multi-city trip can be up to 21 days in total.')
        return v

    @field_validator('group_size')
    @classmethod
    def group_size_must_be_valid(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and (v < 1 or v > 12):
            raise ValueError('Group size must be between 1 and 12.')
        return v

    @field_validator('budget')
    @classmethod
    def budget_must_be_valid(cls, v: str) -> str:
        if v not in cls.VALID_BUDGETS:
            raise ValueError(f'Budget must be one of: {", ".join(cls.VALID_BUDGETS)}')
        return v

    @field_validator('pace')
    @classmethod
    def pace_must_be_valid(cls, v: Optional[str]) -> Optional[str]:
        if v and v not in cls.VALID_PACES:
            raise ValueError(f'Pace must be one of: {", ".join(cls.VALID_PACES)}')
        return v

    @field_validator('group_type')
    @classmethod
    def group_type_must_be_valid(cls, v: Optional[str]) -> Optional[str]:
        if v and v not in cls.VALID_GROUP_TYPES:
            raise ValueError(f'Group type must be one of: {", ".join(cls.VALID_GROUP_TYPES)}')
        return v

    @field_validator('risk_tolerance')
    @classmethod
    def risk_tolerance_must_be_valid(cls, v: Optional[str]) -> Optional[str]:
        if v and v not in cls.VALID_RISK_TOLERANCES:
            raise ValueError(f'Risk tolerance must be one of: {", ".join(cls.VALID_RISK_TOLERANCES)}')
        return v

    @field_validator('occasion')
    @classmethod
    def occasion_must_be_valid(cls, v: Optional[str]) -> Optional[str]:
        if v and v not in cls.VALID_OCCASIONS:
            raise ValueError(f'Occasion must be one of: {", ".join(cls.VALID_OCCASIONS)}')
        return v

    @field_validator('accommodation_preference')
    @classmethod
    def accommodation_must_be_valid(cls, v: Optional[str]) -> Optional[str]:
        if v and v not in cls.VALID_ACCOMMODATION:
            raise ValueError(f'Accommodation must be one of: {", ".join(cls.VALID_ACCOMMODATION)}')
        return v

    @field_validator('language_preference')
    @classmethod
    def language_must_be_valid(cls, v: Optional[str]) -> Optional[str]:
        if v and v not in cls.VALID_LANGUAGE:
            raise ValueError(f'Language preference must be one of: {", ".join(cls.VALID_LANGUAGE)}')
        return v

    @field_validator('interests')
    @classmethod
    def interests_must_be_valid(cls, v: List[str]) -> List[str]:
        if not v:
            raise ValueError('At least one interest is required.')
        invalid = [i for i in v if i not in cls.VALID_INTERESTS]
        if invalid:
            raise ValueError(f'Invalid interests: {", ".join(invalid)}. Must be from: {", ".join(cls.VALID_INTERESTS)}')
        return v

    @field_validator('dietary_requirements')
    @classmethod
    def dietary_must_be_valid(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v:
            invalid = [i for i in v if i not in cls.VALID_DIETARY]
            if invalid:
                raise ValueError(f'Invalid dietary requirements: {", ".join(invalid)}')
        return v or []

    @field_validator('accessibility')
    @classmethod
    def accessibility_must_be_valid(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        if v:
            invalid = [i for i in v if i not in cls.VALID_ACCESSIBILITY]
            if invalid:
                raise ValueError(f'Invalid accessibility options: {", ".join(invalid)}')
        return v or []

class ItineraryDescriptionRequest(BaseModel):
    destination: str
    origin: Optional[str] = ""
    travel_dates: Optional[str] = ""
    interests: Optional[List[str]] = None
    budget: Optional[str] = "Premier"
    duration: Optional[int] = 3

    @field_validator('destination')
    @classmethod
    def validate_dest(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError('Destination is required.')
        return v.strip()

    @field_validator('duration')
    @classmethod
    def validate_dur(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and (v < 1 or v > 14):
            raise ValueError('Duration must be 1-14')
        return v


class AskPlaceRequest(BaseModel):
    place: str
    question: str
    conversation_id: Optional[str] = None

    @field_validator('place')
    @classmethod
    def validate_place(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError('Place is required.')
        v = v.strip()
        if len(v) < 1 or len(v) > 120:
            raise ValueError('Place must be between 1 and 120 characters.')
        return v

    @field_validator('question')
    @classmethod
    def validate_question(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError('Question is required.')
        v = v.strip()
        if len(v) < 3:
            raise ValueError('Question must be at least 3 characters.')
        if len(v) > 500:
            raise ValueError('Question must be at most 500 characters.')
        return v


@app.post("/api/ask-place")
async def ask_place(req: AskPlaceRequest, request: Request, user: CurrentUser):
    """Answer a question about a specific place using web research + LLM.

    Requires a session and is rate-limited: every call spends LLM tokens and
    scrapes the web, so it must not be an open proxy for anonymous callers.
    """
    _enforce_user_rate_limit(request, user, "ask-place", window_seconds=3600, max_hits=60)
    try:
        agent_system = get_agent_system()
        result = agent_system.answer_place_question(
            place=req.place,
            question=req.question,
            conversation_history=[],
        )

        conversation_id = req.conversation_id or str(uuid.uuid4())

        # Safely parse lat/lng as floats
        location = result.get("location", {})
        try:
            lat = float(location.get("lat", 0))
            lng = float(location.get("lng", 0))
        except (ValueError, TypeError):
            lat = 0.0
            lng = 0.0

        return {
            "place": result.get("place", req.place),
            "question": result.get("question", req.question),
            "conversation_id": conversation_id,
            "answer_markdown": result.get("answer_markdown", ""),
            "location": {
                "display_name": location.get("display_name", req.place),
                "lat": lat,
                "lng": lng,
                "address": location.get("address", ""),
                "type": location.get("type", "place"),
                "google_maps_url": location.get("google_maps_url", ""),
                "directions_url": location.get("directions_url", ""),
            },
            "facts": result.get("facts", []),
            "sources": result.get("sources", []),
            "followup_suggestions": result.get("followup_suggestions", []),
        }

    except Exception as e:
        print(f"Error in ask-place: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Place research temporarily unavailable. Try again."
        )


@app.post("/api/itinerary-description")
async def itinerary_description(req: ItineraryDescriptionRequest, request: Request, user: CurrentUser):
    """FAST itinerary description with travel details, flight booking details and links via Scrapling."""
    _enforce_user_rate_limit(request, user, "itinerary-description", window_seconds=3600, max_hits=60)
    try:
        agent_system = get_agent_system()
        result = agent_system.generate_itinerary_description(
            destination=req.destination,
            origin=req.origin or "",
            travel_dates=req.travel_dates or "",
            interests=req.interests or [],
            budget=req.budget or "Premier",
            duration=req.duration or 3,
        )
        return result
    except Exception as e:
        print(f"Error in itinerary-description: {str(e)}")
        raise HTTPException(status_code=500, detail="Itinerary description temporarily unavailable. Try again.")


@app.get("/api/scrapling-search")
async def scrapling_search_endpoint(request: Request, user: CurrentUser, q: str = "", origin: str = "", destination: str = "", travel_dates: str = ""):
    """Direct FAST Scrapling search — returns travel details + flight links for any destination."""
    _enforce_user_rate_limit(request, user, "scrapling-search", window_seconds=3600, max_hits=60)
    if not q and not destination:
        raise HTTPException(status_code=400, detail="Query or destination required")
    if len(destination or q) > 200 or len(origin) > 200 or len(travel_dates) > 100:
        raise HTTPException(status_code=422, detail="Search terms are too long.")
    dest = destination or q
    try:
        from agents.tools.scrapling_search import scrapling_travel_search
        agent_system = get_agent_system()  # ensure init
        data = scrapling_travel_search(dest, origin=origin, travel_dates=travel_dates)
        return data
    except Exception as e:
        print(f"Error in scrapling-search: {e}")
        raise HTTPException(status_code=500, detail="Search temporarily unavailable. Try again.")


@app.post("/api/generate-itinerary")
async def generate_itinerary(req: PlanRequest, background_tasks: BackgroundTasks, request: Request, user: CurrentUser):
    _enforce_user_rate_limit(request, user, "generate-itinerary", window_seconds=3600, max_hits=30)
    try:
        agent_system = get_agent_system()

        # Normalise optional multi-city stops. The first stop is the primary city;
        # `duration` becomes the sum of all stop days.
        if req.stops:
            if len(req.stops) >= 2:
                stops_payload = [{"city": stop.city, "days": stop.days} for stop in req.stops]
                effective_duration = sum(stop["days"] for stop in stops_payload)
            else:
                stops_payload = [{"city": req.stops[0].city, "days": req.duration}]
                effective_duration = req.duration
        else:
            stops_payload = [{"city": req.destination, "days": req.duration}]
            effective_duration = req.duration
        effective_destination = stops_payload[0]["city"]
        effective_title = req.title or (
            " → ".join(stop["city"] for stop in stops_payload)
            if len(stops_payload) > 1
            else f"Trip to {effective_destination}"
        )

        state = TravelPlanState(
            messages=[],
            origin=req.origin,
            destination=effective_destination,
            duration=effective_duration,
            stops=stops_payload,
            budget_range=req.budget,
            interests=req.interests,
            group_size=req.group_size,
            travel_dates=req.travel_dates or "",
            group_type=req.group_type,
            dietary_requirements=req.dietary_requirements,
            accessibility=req.accessibility,
            pace=req.pace,
            accommodation_preference=req.accommodation_preference,
            occasion=req.occasion,
            language_preference=req.language_preference,
            risk_tolerance=req.risk_tolerance,
            current_agent="",
            agent_outputs={},
            final_plan={},
            iteration_count=0
        )

        # Execution logic
        # We'll use graph.invoke(state) to get the final state once
        # If we wanted to stream progress, we could use a WebSocket/EventSource
        final_state = agent_system.graph.invoke(state, config={"recursion_limit": 50})
        
        # Extract the results from agent_outputs
        itinerary_data = final_state.get("agent_outputs", {})

        # Ensure Scrapling FAST travel/flight details are present (fallback enrichment)
        try:
            has_flight = False
            # Check itinerary planner output
            itin_out = itinerary_data.get("itinerary_planner", {}).get("output", {})
            if isinstance(itin_out, dict) and itin_out.get("flight_booking_details"):
                has_flight = True
            if not has_flight:
                from agents.tools.scrapling_search import scrapling_travel_search as _sts
                sc_data = _sts(effective_destination, origin=req.origin or "", travel_dates=req.travel_dates or "", interests=req.interests, budget=req.budget)
                # Attach at top-level and into itinerary_planner for frontend
                itinerary_data["scrapling_travel_search"] = sc_data
                if isinstance(itin_out, dict):
                    itin_out["flight_booking_details"] = itin_out.get("flight_booking_details") or sc_data.get("flight_booking_details", {})
                    itin_out["hotel_booking_details"] = itin_out.get("hotel_booking_details") or sc_data.get("hotel_booking_details", {})
                    itin_out["useful_links"] = itin_out.get("useful_links") or sc_data.get("useful_links", [])
                    itin_out["sources"] = itin_out.get("sources") or sc_data.get("sources", [])[:10]
                    itin_out["travel_details"] = itin_out.get("travel_details") or sc_data.get("travel_details", "")
        except Exception as enrich_e:
            print(f"[WARNING] Post-enrichment failed: {enrich_e}")
        
        # Store in Neon Postgres, owned by the signed-in user when there is one
        itinerary_id = save_itinerary(
            req.origin, 
            effective_destination, 
            effective_duration, 
            req.budget, 
            req.interests, 
            itinerary_data,
            travel_dates=req.travel_dates,
            group_size=req.group_size,
            group_type=req.group_type,
            dietary_requirements=req.dietary_requirements,
            accessibility=req.accessibility,
            pace=req.pace,
            accommodation_preference=req.accommodation_preference,
            occasion=req.occasion,
            title=effective_title,
            user_id=(user or {}).get("id")
        )

        # Email the signed-in user from the centralized sender. This runs as a
        # background task so a slow/unavailable mail provider can never delay
        # the response or break itinerary generation. Guests have no address.
        if itinerary_id and user and user.get("email"):
            try:
                from backend.mailer import send_itinerary_email

                background_tasks.add_task(
                    send_itinerary_email,
                    to_email=user["email"],
                    user_name=user.get("display_name"),
                    itinerary_id=itinerary_id,
                    summary={
                        "user_id": user.get("id"),
                        "destination": effective_destination,
                        "origin": req.origin,
                        "duration": effective_duration,
                        "budget": req.budget,
                        "travel_dates": req.travel_dates,
                        "interests": req.interests,
                        "group_size": req.group_size,
                        "group_type": req.group_type,
                        "itinerary_data": itinerary_data,
                    },
                )
            except Exception as mail_error:
                print(f"[mail] Could not schedule itinerary email: {mail_error}")

        # Clean the output (some components might return strings instead of dicts)
        # The invoke function handles most of the robust parsing
        
        return itinerary_data

    except Exception as e:
        print(f"Error in generation: {str(e)}")
        # Instead of crashing, try to return whatever partial data we have
        try:
            # If the agent system was created but graph failed, return partial results
            if 'agent_system' in dir() and agent_system:
                itinerary_data = state.get("agent_outputs", {})
                if itinerary_data:
                    return itinerary_data
        except Exception:
            pass
        # Return a graceful error that the frontend can handle
        raise HTTPException(status_code=500, detail="Travel planning encountered an issue. Please try again.")

class TripRatingRequest(BaseModel):
    destination: str
    rating: int
    feedback: Optional[str] = ""
    origin: Optional[str] = ""
    trip_title: Optional[str] = ""

    @field_validator('rating')
    @classmethod
    def validate_rating(cls, v: int):
        if v < 1 or v > 5:
            raise ValueError('Rating must be 1-5')
        return v


@app.post("/api/trip-rating")
async def post_trip_rating(req: TripRatingRequest, request: Request, user: CurrentUser):
    _enforce_user_rate_limit(request, user, "trip-rating", window_seconds=3600, max_hits=60)
    ok = save_trip_rating(
        req.destination, req.rating, req.feedback or "", req.origin or "",
        req.trip_title or "", user_id=(user or {}).get("id"),
    )
    if not ok:
        raise HTTPException(status_code=500, detail="Could not save rating")
    stats = get_rating_stats(req.destination)
    return {"ok": True, "stats": stats}


@app.get("/api/trip-rating")
async def get_trip_rating(destination: str = "", limit: int = 20):
    ratings = get_trip_ratings(destination or None, limit=min(limit, 50))
    stats = get_rating_stats(destination or None)
    return {"ratings": ratings, "stats": stats}


@app.get("/api/place-enrichment")
async def place_enrichment(request: Request, user: CurrentUser, q: str, offset: int = 0, use_cache: bool = True):
    _enforce_user_rate_limit(request, user, "place-enrichment", window_seconds=3600, max_hits=300)
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="q required")
    q = q.strip()[:300]
    offset = max(0, min(int(offset or 0), 50))
    # Check cache first. Rows are only trusted when they record which source
    # produced them, which retires the older invented ratings/photos.
    if use_cache:
        cached = get_place_cache(q)
        cached_source = (cached.get("raw") or {}).get("source") if cached else None
        if cached and cached_source and (cached.get("rating") is not None or cached.get("photos")):
            from agents.tools.places_enrichment import _rotate
            return {
                **cached,
                "query": q,
                "source": cached_source,
                "photos": _rotate(_scrub_photo_urls(cached.get("photos") or []), offset),
                "cached": True,
            }
    try:
        from agents.tools.places_enrichment import enrich_place
        data = enrich_place(q, offset=offset)
        # Save to cache (best-effort)
        try:
            set_place_cache(q, data)
        except Exception:
            pass
        return {**data, "cached": False}
    except Exception as e:
        print(f"place-enrichment error: {e}")
        raise HTTPException(status_code=500, detail="Enrichment failed")


def _scrub_photo_urls(photos: List[str]) -> List[str]:
    """Rewrite legacy cached Google photo URLs to the key-free proxy.

    Older rows in place_reviews_cache stored Google photo URLs with our API key
    in the query string. Rather than emitting those to browsers (or dropping
    the photo), extract the photo_reference and point at /api/place-photo.
    """
    from urllib.parse import parse_qs, urlparse, quote_plus

    out: List[str] = []
    for p in photos or []:
        if not isinstance(p, str) or not p:
            continue
        if "key=" not in p:
            out.append(p)
            continue
        try:
            qs = parse_qs(urlparse(p).query)
            ref = (qs.get("photo_reference") or [""])[0]
            if ref:
                width = (qs.get("maxwidth") or ["800"])[0]
                out.append(f"/api/place-photo?ref={quote_plus(ref)}&maxwidth={width}")
        except Exception:
            continue
    return out


@app.post("/api/places-batch")
async def places_batch(body: Dict[str, Any], request: Request, user: CurrentUser):
    _enforce_user_rate_limit(request, user, "places-batch", window_seconds=3600, max_hits=60)
    queries = body.get("queries", [])
    if not isinstance(queries, list) or not queries:
        raise HTTPException(status_code=400, detail="queries list required")
    queries = [str(x).strip()[:300] for x in queries if str(x).strip()][:10]
    try:
        from agents.tools.places_enrichment import enrich_place
        from concurrent.futures import ThreadPoolExecutor
        results = {}
        # Try cache first
        uncached = []
        for qq in queries:
            c = get_place_cache(qq)
            if c and c.get("rating"):
                results[qq] = {**c, "query": qq, "photos": _scrub_photo_urls(c.get("photos") or []), "cached": True}
            else:
                uncached.append(qq)
        if uncached:
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = {ex.submit(enrich_place, qq): qq for qq in uncached}
                for fut, qq in futs.items():
                    try:
                        data = fut.result(timeout=10)
                        results[qq] = {**data, "cached": False}
                        try:
                            set_place_cache(qq, data)
                        except Exception:
                            pass
                    except Exception as e:
                        print(f"batch enrich {qq} failed: {e}")
                        results[qq] = {"query": qq, "rating": None, "photos": [], "reviews": []}
        return {"results": results}
    except Exception as e:
        print(f"places-batch error: {e}")
        raise HTTPException(status_code=500, detail="Enrichment failed")


@app.get("/api/place-photo")
async def place_photo(request: Request, ref: str = "", maxwidth: int = 800):
    """Proxy Google Place photos so the API key never reaches the browser.

    Public on purpose: a browser <img> load cannot attach an Authorization
    header, and the same-origin cookie works without CORS. It never echoes the
    key, only proxies Google-hosted imagery for an opaque reference, and is
    rate-limited per IP so it cannot be used to drain the Places quota.
    """
    _enforce_rate_limit(request, "place-photo", window_seconds=3600, max_hits=600)
    if not ref or len(ref) > 1000 or any(c.isspace() for c in ref):
        raise HTTPException(status_code=400, detail="ref required")
    width = max(80, min(int(maxwidth or 800), 1600))
    try:
        from agents.tools.places_enrichment import fetch_place_photo
        fetched = fetch_place_photo(ref, maxwidth=width)
    except Exception as e:
        print(f"place-photo error: {e}")
        fetched = None
    if not fetched:
        raise HTTPException(status_code=404, detail="Photo not available")
    content, content_type = fetched
    return Response(
        content=content,
        media_type=content_type,
        headers={"Cache-Control": "public, max-age=86400, immutable"},
    )



# ════════════════════ destination compare lab ════════════════════

class CompareRequest(BaseModel):
    destinations: List[str] = Field(min_length=2, max_length=3)
    origin: Optional[str] = Field(default=None, max_length=80)
    month: int = Field(ge=1, le=12)
    budget_tier: str = Field(default="Premier", max_length=20)

    @field_validator("destinations")
    @classmethod
    def _clean_destinations(cls, value: List[str]) -> List[str]:
        cleaned = [" ".join((item or "").strip().split()) for item in value]
        if any(not item or len(item) > 80 for item in cleaned):
            raise ValueError("Each destination needs a name of 1-80 characters.")
        return cleaned

    @field_validator("origin")
    @classmethod
    def _clean_origin(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = " ".join(value.strip().split())
        return cleaned or None

    @field_validator("budget_tier")
    @classmethod
    def _valid_tier(cls, value: str) -> str:
        allowed = {"Essential", "Premier", "Elite", "Legendary"}
        if value not in allowed:
            raise ValueError("Budget tier must be Essential, Premier, Elite or Legendary.")
        return value


@app.get("/api/compare-destinations/catalog")
async def compare_catalog():
    """Pick list for the comparison lab. No auth needed: static curated data."""
    return {"destinations": list_destinations()}


@app.post("/api/compare-destinations")
def compare_destinations_endpoint(req: CompareRequest, request: Request, user: CurrentUser):
    """One structured call returns every comparable field for 2-3 destinations.

    Cities in the curated atlas answer instantly. Any other typed place is
    researched live with a real web search and geocoding (no LLM). Uses a sync
    handler so FastAPI runs the searches in its worker thread pool.
    """
    # Live web research for unknown places can fan out to third-party services,
    # so require a signed-in account and apply a per-user/IP quota.
    _enforce_user_rate_limit(request, user, "compare", 3600, 120)
    try:
        return build_hybrid_comparison(
            destinations=req.destinations,
            month=req.month,
            tier=req.budget_tier,
            origin_name=req.origin,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


# ════════════════════ travel journal & passport ════════════════════

class JournalEntryRequest(BaseModel):
    destination: str = Field(min_length=1, max_length=120)
    country: Optional[str] = Field(default=None, max_length=80)
    start_date: Optional[str] = Field(default=None, max_length=10)
    end_date: Optional[str] = Field(default=None, max_length=10)
    story: Optional[str] = Field(default=None, max_length=4000)
    highlights: List[str] = Field(default_factory=list, max_length=8)
    rating: Optional[int] = Field(default=None, ge=1, le=5)
    photo_url: Optional[str] = Field(default=None, max_length=1000)
    lat: Optional[float] = Field(default=None, ge=-90, le=90)
    lng: Optional[float] = Field(default=None, ge=-180, le=180)

    @field_validator("destination")
    @classmethod
    def _clean_destination(cls, value: str) -> str:
        cleaned = " ".join((value or "").strip().split())
        if not cleaned:
            raise ValueError("Destination is required.")
        return cleaned

    @field_validator("country", "story", "start_date", "end_date")
    @classmethod
    def _clean_optional_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("highlights")
    @classmethod
    def _clean_highlights(cls, value: List[str]) -> List[str]:
        cleaned = [" ".join((item or "").strip().split()) for item in value]
        cleaned = [item for item in cleaned if item]
        if len(cleaned) > 8:
            raise ValueError("Add up to 8 highlights.")
        if any(len(item) > 200 for item in cleaned):
            raise ValueError("Each highlight must be 200 characters or fewer.")
        return cleaned

    @field_validator("photo_url")
    @classmethod
    def _safe_photo_url(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        from urllib.parse import urlparse
        parsed = urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("Photo URL must start with http:// or https://")
        return cleaned

    @field_validator("start_date", "end_date")
    @classmethod
    def _iso_date(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError:
            raise ValueError("Dates must use the YYYY-MM-DD format.")
        return value


def _journal_payload(req: JournalEntryRequest) -> Dict[str, Any]:
    from datetime import date as _date

    start = _date.fromisoformat(req.start_date) if req.start_date else None
    end = _date.fromisoformat(req.end_date) if req.end_date else None
    if start and end and end < start:
        raise HTTPException(status_code=422, detail="End date must be on or after the start date.")

    lat, lng = req.lat, req.lng
    if lat is None or lng is None:
        found = find_destination(req.destination)
        if found:
            lat, lng = found["lat"], found["lng"]

    return {
        "destination": req.destination,
        "country": req.country,
        "start_date": start,
        "end_date": end,
        "story": req.story,
        "highlights": req.highlights,
        "rating": req.rating,
        "photo_url": req.photo_url,
        "lat": lat,
        "lng": lng,
    }


journal_router = APIRouter(prefix="/api/journal", tags=["journal"])


@journal_router.get("")
async def my_journal(user: CurrentUser):
    return {"entries": list_journal_entries(user["id"])}


@journal_router.post("", status_code=201)
async def add_journal_entry(req: JournalEntryRequest, user: CurrentUser):
    try:
        entry = create_journal_entry(user["id"], _journal_payload(req))
    except HTTPException:
        raise
    except Exception as e:
        print(f"add_journal_entry failed: {e}")
        raise HTTPException(status_code=503, detail="Could not save this memory. Please retry.")
    if not entry:
        raise HTTPException(status_code=503, detail="Could not save this memory. Please retry.")
    return {"entry": entry}


@journal_router.put("/{entry_id}")
async def edit_journal_entry(entry_id: int, req: JournalEntryRequest, user: CurrentUser):
    try:
        entry = update_journal_entry(entry_id, user["id"], _journal_payload(req))
    except HTTPException:
        raise
    except Exception as e:
        print(f"edit_journal_entry failed: {e}")
        raise HTTPException(status_code=503, detail="Could not update this memory. Please retry.")
    if not entry:
        raise HTTPException(status_code=404, detail="Journal entry not found")
    return {"entry": entry}


@journal_router.delete("/{entry_id}")
async def remove_journal_entry(entry_id: int, user: CurrentUser):
    if not delete_journal_entry(entry_id, user["id"]):
        raise HTTPException(status_code=404, detail="Journal entry not found")
    return {"ok": True}


app.include_router(journal_router)



if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
