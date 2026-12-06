"""Deterministic sandbox mobility (cab) tool functions."""

import asyncio
import hashlib
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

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
    quote_id: Optional[str] = None,
    delay_seconds: float = 0.3,
) -> dict[str, Any]:
    """Fetch a deterministic sandbox cab quote for the given route and pickup time."""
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
    resolved_quote_id = quote_id or _deterministic_code(
        "CAB-Q", f"{pickup_clean}|{drop_clean}|{time_clean}|{canonical_type}"
    )

    quote = CabQuote(
        quote_id=resolved_quote_id,
        provider=DEFAULT_CAB_VENDOR,
        cab_type=canonical_type,
        pickup=pickup_clean,
        drop=drop_clean,
        pickup_time=time_clean,
        passenger_name=(passenger_name or "Guest").strip() or "Guest",
        fare_inr=fare_inr,
        eta_mins=DEFAULT_CAB_ETA_MINS,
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
