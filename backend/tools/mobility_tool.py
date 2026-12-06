"""Deterministic sandbox mobility (cab) tool functions."""

import asyncio
import hashlib
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from backend.tools.routing_tool import RouteEstimate, build_uber_deep_link

DEFAULT_CAB_VENDOR = "Demo City Cabs"
DEFAULT_CAB_ETA_MINS = 6

_CAB_FARES_INR: dict[str, int] = {
    "prime sedan": 420,
    "sedan": 420,
    "mini": 360,
    "hatchback": 360,
    "suv": 650,
    "innova": 650,
    "prime suv": 650,
}


class CabQuote(BaseModel):
    """Structured cab quote / booking payload matching the build contract."""

    quote_id: str
    provider: str = DEFAULT_CAB_VENDOR
    cab_type: str = "Prime Sedan"
    pickup: str
    drop: str
    pickup_time: str
    passenger_name: str = "Guest"
    fare_inr: int = Field(gt=0)
    eta_mins: int = DEFAULT_CAB_ETA_MINS
    distance_km: Optional[float] = None
    travel_mins: Optional[int] = None
    route_source: Optional[str] = None
    booking_url: Optional[str] = None
    fare_options: list[dict[str, Any]] = Field(default_factory=list)
    status: Literal["QUOTED", "BOOKED"] = "QUOTED"
    booking_id: Optional[str] = None


def format_spoken_time(raw: str) -> str:
    """Normalize 24-hour or ':00' clock strings into crisp spoken 12-hour times."""
    text = (raw or "").strip()
    if not text:
        return ""
    match = re.fullmatch(
        r"(\d{1,2})(?::(\d{2}))?\s*(?:(AM|PM|am|pm))?(?:\s+(IST))?",
        text,
    )
    if not match:
        return text
    hour = int(match.group(1))
    mins = match.group(2)
    mer = match.group(3).upper() if match.group(3) else None
    tz = f" {match.group(4).upper()}" if match.group(4) else ""
    if mer is None:
        if hour == 0:
            hour, mer = 12, "AM"
        elif 12 <= hour <= 23:
            mer = "PM"
            if hour > 12:
                hour -= 12
        elif 1 <= hour <= 11:
            mer = "PM" if 1 <= hour <= 8 else "AM"
        else:
            return text
    minute_part = f":{mins}" if (mins and mins != "00") else ""
    return f"{hour}{minute_part} {mer}{tz}"


def _deterministic_code(prefix: str, seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return f"{prefix}-{digest}"


_LIVE_RATE_CARD: dict[str, tuple[int, float, float, int]] = {
    "mini": (70, 16.0, 1.5, 150),
    "hatchback": (70, 16.0, 1.5, 150),
    "prime sedan": (90, 19.0, 2.0, 190),
    "sedan": (90, 19.0, 2.0, 190),
    "prime suv": (140, 25.0, 2.5, 260),
    "suv": (140, 25.0, 2.5, 260),
    "innova": (140, 25.0, 2.5, 260),
    "auto": (35, 13.0, 1.0, 60),
    "bike": (25, 8.0, 0.8, 45),
}

_PROVIDER_CATALOG: dict[str, dict[str, tuple[str, tuple[int, float, float, int]]]] = {
    "Uber": {
        "mini": ("Uber Go", (80, 17.5, 1.8, 165)),
        "sedan": ("Uber Premier", (95, 19.5, 2.0, 205)),
        "suv": ("Uber XL", (150, 26.0, 2.5, 290)),
        "auto": ("Uber Auto", (40, 13.5, 1.1, 65)),
    },
    "Ola": {
        "mini": ("Ola Mini", (72, 16.5, 1.6, 155)),
        "sedan": ("Ola Prime Sedan", (90, 19.0, 2.0, 195)),
        "suv": ("Ola Prime SUV", (140, 25.0, 2.5, 270)),
        "auto": ("Ola Auto", (38, 13.0, 1.0, 60)),
    },
    "Rapido": {
        "mini": ("Rapido Cab", (65, 15.5, 1.5, 140)),
        "sedan": ("Rapido Cab", (78, 17.5, 1.7, 170)),
        "auto": ("Rapido Auto", (32, 12.5, 1.0, 55)),
        "bike": ("Rapido Bike", (25, 8.0, 0.8, 45)),
    },
}


def _vehicle_tier(cab_type: str) -> Literal["mini", "sedan", "suv", "auto", "bike"]:
    lowered = (cab_type or "").lower()
    if "bike" in lowered or "moto" in lowered:
        return "bike"
    if "auto" in lowered:
        return "auto"
    if "suv" in lowered or "innova" in lowered or "xl" in lowered:
        return "suv"
    if "mini" in lowered or "go" in lowered or "hatchback" in lowered:
        return "mini"
    return "sedan"


def _normalize_provider_name(provider: Optional[str], cab_type: str) -> Optional[str]:
    for source in (provider or "", cab_type or ""):
        low = source.lower()
        if "uber" in low:
            return "Uber"
        if "ola" in low:
            return "Ola"
        if "rapido" in low:
            return "Rapido"
    return None


def _card_fare(card: tuple[int, float, float, int], distance_km: float, duration_mins: int) -> int:
    base, per_km, per_min, min_fare = card
    return max(min_fare, round(base + distance_km * per_km + duration_mins * per_min))


def calculate_fare_inr(cab_type: str, distance_km: float, duration_mins: int) -> int:
    """Compute realistic INR cab fare from live route distance and travel duration."""
    lowered = (cab_type or "Prime Sedan").strip().lower()
    card = _LIVE_RATE_CARD["prime sedan"]
    for key, candidate in _LIVE_RATE_CARD.items():
        if key in lowered:
            card = candidate
            break
    return _card_fare(card, distance_km, duration_mins)


def _resolve_cab_type_and_fare(cab_type: str) -> tuple[str, int]:
    cleaned = (cab_type or "Prime Sedan").strip()
    lowered = cleaned.lower()
    for key, fare in _CAB_FARES_INR.items():
        if key in lowered:
            canonical = (
                "Prime Sedan"
                if "sedan" in lowered
                else ("Prime SUV" if "suv" in lowered or "innova" in lowered else cleaned)
            )
            return canonical, fare
    return cleaned or "Prime Sedan", 420


async def get_cab_quote(
    pickup: str,
    drop: str,
    pickup_time: str,
    cab_type: str = "Prime Sedan",
    passenger_name: str = "Guest",
    *,
    provider: Optional[str] = None,
    quote_id: Optional[str] = None,
    delay_seconds: float = 0.3,
    route: Optional[RouteEstimate] = None,
) -> dict[str, Any]:
    """Fetch a live-routed (Uber / Ola / Rapido) or deterministic sandbox cab quote."""
    pickup_clean = (pickup or "").strip()
    drop_clean = (drop or "").strip()
    time_clean = format_spoken_time(pickup_time)
    if not pickup_clean:
        raise ValueError("pickup location is required for a cab quote.")
    if not drop_clean:
        raise ValueError("drop location is required for a cab quote.")
    if not time_clean:
        raise ValueError("pickup_time is required for a cab quote.")

    if delay_seconds > 0:
        await asyncio.sleep(delay_seconds)

    canonical_type, fare_inr = _resolve_cab_type_and_fare(cab_type)
    resolved_provider = _normalize_provider_name(provider, cab_type)
    vendor_name = resolved_provider or DEFAULT_CAB_VENDOR
    eta_mins = DEFAULT_CAB_ETA_MINS
    distance_km: Optional[float] = None
    travel_mins: Optional[int] = None
    route_source: Optional[str] = None
    booking_url: Optional[str] = None
    fare_options: list[dict[str, Any]] = []

    if route is not None:
        distance_km = float(route.distance_km)
        travel_mins = int(route.duration_mins)
        route_source = str(route.source)
        eta_mins = travel_mins
        tier = _vehicle_tier(cab_type)
        if resolved_provider == "Rapido" and tier not in _PROVIDER_CATALOG["Rapido"]:
            tier = "sedan"
        if resolved_provider is None and tier == "bike":
            resolved_provider = "Rapido"

        for prov_name, tiers in _PROVIDER_CATALOG.items():
            if tier in tiers:
                prod_label, card = tiers[tier]
                fare_options.append(
                    {
                        "provider": prov_name,
                        "product": prod_label,
                        "fare_inr": _card_fare(card, distance_km, travel_mins),
                    }
                )
        fare_options.sort(key=lambda item: item["fare_inr"])

        chosen = None
        if resolved_provider:
            chosen = next(
                (item for item in fare_options if item["provider"] == resolved_provider), None
            )
            if chosen is None and resolved_provider in _PROVIDER_CATALOG:
                fallback_tier = next(iter(_PROVIDER_CATALOG[resolved_provider]))
                prod_label, card = _PROVIDER_CATALOG[resolved_provider][fallback_tier]
                chosen = {
                    "provider": resolved_provider,
                    "product": prod_label,
                    "fare_inr": _card_fare(card, distance_km, travel_mins),
                }
        if chosen is None:
            # Default to Uber when unbranded or pick best corporate option cleanly.
            chosen = next((item for item in fare_options if item["provider"] == "Uber"), None) or fare_options[0]

        vendor_name = str(chosen["provider"])
        canonical_type = str(chosen["product"])
        fare_inr = int(chosen["fare_inr"])
        booking_url = build_uber_deep_link(pickup_clean, drop_clean, route)
    elif resolved_provider:
        tier = _vehicle_tier(cab_type)
        if resolved_provider in _PROVIDER_CATALOG:
            tiers = _PROVIDER_CATALOG[resolved_provider]
            chosen_tier = tier if tier in tiers else next(iter(tiers))
            canonical_type = tiers[chosen_tier][0]

    resolved_quote_id = quote_id or _deterministic_code(
        "CAB-Q",
        f"{pickup_clean}|{drop_clean}|{time_clean}|{vendor_name}|{canonical_type}|{distance_km or 'fixed'}",
    )

    quote = CabQuote(
        quote_id=resolved_quote_id,
        provider=vendor_name,
        cab_type=canonical_type,
        pickup=pickup_clean,
        drop=drop_clean,
        pickup_time=time_clean,
        passenger_name=(passenger_name or "Guest").strip() or "Guest",
        fare_inr=fare_inr,
        eta_mins=eta_mins,
        distance_km=distance_km,
        travel_mins=travel_mins,
        route_source=route_source,
        booking_url=booking_url,
        fare_options=fare_options,
        status="QUOTED",
        booking_id=None,
    )
    return quote.model_dump()


async def book_cab(
    quote: dict[str, Any] | CabQuote,
    idempotency_key: str,
    *,
    delay_seconds: float = 0.4,
) -> dict[str, Any]:
    """Book a previously quoted sandbox cab idempotently using an operation key."""
    if not idempotency_key or not idempotency_key.strip():
        raise ValueError("idempotency_key is required to book a cab.")

    parsed = quote if isinstance(quote, CabQuote) else CabQuote.model_validate(quote)
    expected_booking_id = _deterministic_code("CAB", idempotency_key.strip())

    # If this exact operation already succeeded, return the existing booked result without re-delaying.
    if parsed.status == "BOOKED" and parsed.booking_id == expected_booking_id:
        return parsed.model_dump()

    if delay_seconds > 0:
        await asyncio.sleep(delay_seconds)

    booked = parsed.model_copy(
        update={
            "status": "BOOKED",
            "booking_id": expected_booking_id,
        }
    )
    return booked.model_dump()
