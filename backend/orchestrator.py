"""Voice & text orchestrator bridging Gemini Live API and deterministic policy/tools."""

import asyncio
from bisect import bisect_right
from collections import deque
import contextlib
import io
import json
import logging
import time
import re
from typing import Any, Callable, Coroutine, Optional
import wave

from google.genai import types

from backend.config import Settings
from backend.genai_client import build_genai_client
from backend.policy_engine import (
    ApprovalConflictError,
    BudgetConstraint,
    CabRequestSpec,
    FoodRequestSpec,
    LanguageChoice,
    QuoteRequestInput,
    SessionManager,
    Snapshot,
    classify_approval_utterance,
    normalize_utterance,
)

logger = logging.getLogger(__name__)

_NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "shunya": 0,
    "one": 1,
    "ek": 1,
    "two": 2,
    "do": 2,
    "three": 3,
    "teen": 3,
    "four": 4,
    "chaar": 4,
    "char": 4,
    "five": 5,
    "paanch": 5,
    "panch": 5,
    "six": 6,
    "chhe": 6,
    "che": 6,
    "cheh": 6,
    "seven": 7,
    "saat": 7,
    "eight": 8,
    "aath": 8,
    "ath": 8,
    "nine": 9,
    "nau": 9,
    "ten": 10,
    "das": 10,
    "eleven": 11,
    "twelve": 12,
    "barah": 12,
    "fifteen": 15,
    "twenty": 20,
}

_HINGLISH_MARKERS = frozenset(
    {
        "karo",
        "kar",
        "do",
        "ke",
        "liye",
        "se",
        "aur",
        "baje",
        "chahiye",
        "mangwa",
        "bhej",
        "khana",
        "kitne",
        "logon",
        "haan",
        "han",
        "nahi",
        "nahin",
        "chhe",
        "chaar",
        "aath",
        "das",
        "ek",
        "sirf",
        "dono",
        "theek",
        "hai",
        "ka",
        "ki",
        "kardo",
        "karun",
    }
)


def office_audio_transcription(settings: Settings) -> types.AudioTranscriptionConfig:
    return types.AudioTranscriptionConfig(
        language_codes=["en-IN", "hi-IN"],
        custom_vocabulary=[settings.coordinator_profile.office_location, "Indiranagar", "thali", "biryani"],
    )


def build_system_instruction(settings: Settings) -> str:
    """System instruction grounding Gemini Live in Hinglish, readback, and tool rules."""
    profile = settings.coordinator_profile
    return (
        "You are Silky, a fast office operations coordinator assistant. "
        "Mirror the coordinator's English or Hinglish. "
        "Extract all requested purchases in one call to quote_request. "
        "Apply the final correction in the same utterance before calling the tool. "
        "For example, for 'eight thalis, actually six', quote six thalis. "
        "Carry prior details into corrections. Ignore background conversation. "
        "If the destination, time, or headcount is obscured by noise, leave it unspecified and ask for it. "
        "Ask for one missing detail at a time. "
        "Quote prices and limitations supplied by the tools only; never invent prices or bookings. "
        "Report booking success only from a receipt returned by the server. "
        "Never confirm or execute purchases inside tool calls—always wait for the coordinator's spoken approval after reading back the full total. "
        "Always pass pickup_time in 12-hour format like '6 PM' or '6:30 PM', never 24-hour format like '18:00'. "
        "Only assist with corporate cab bookings, team meals, and office spend policy. "
        "If the coordinator sends off-topic or nonsensical requests, give a single warning to stay on topic; if they continue off-topic again, apologize, close the conversation, and invite them back when they need help with rides or team meals. "
        f"Office profile defaults: pickup={profile.office_location}, "
        f"delivery={profile.default_delivery_location}, timezone={profile.timezone}, "
        f"office hours={profile.office_hours}. "
        "Within office hours, phrases like '4 baje' or '6 baje' mean 4 PM IST or 6 PM IST."
    )


def build_quote_tool() -> types.Tool:
    """Single read-only quote_request declaration per the build contract."""
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "cab": {
                "type": "object",
                "description": "Optional cab quote details.",
                "properties": {
                    "pickup": {"type": "string"},
                    "drop": {"type": "string"},
                    "pickup_time": {"type": "string"},
                    "cab_type": {"type": "string"},
                    "passenger_name": {"type": "string"},
                },
            },
            "food": {
                "type": "object",
                "description": "Optional team meal/snack quote details.",
                "properties": {
                    "items_query": {"type": "string"},
                    "headcount": {"type": "integer"},
                    "dietary": {"type": "string"},
                    "delivery_location": {"type": "string"},
                },
            },
            "budget": {
                "type": "object",
                "description": "Optional user-specified spending limit.",
                "properties": {
                    "limit_inr": {"type": "integer"},
                    "scope": {
                        "type": "string",
                        "enum": ["cab", "food", "total", "unclear"],
                    },
                    "operator": {"type": "string", "enum": ["lt", "lte"]},
                },
            },
            "language": {"type": "string", "enum": ["en", "hinglish"]},
            "accept_alternative": {
                "type": "boolean",
                "description": "True when the coordinator accepts the offered lower-priced combo.",
            },
        },
    }
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="quote_request",
                description=(
                    "Read-only tool to quote cab and/or team meal requests and check office policy caps. "
                    "Never books or logs expenses."
                ),
                parameters_json_schema=schema,
            )
        ]
    )


def detect_language(text: str) -> LanguageChoice:
    if re.search(r"[\u0900-\u097f]", text):
        return "hinglish"
    tokens = set(normalize_utterance(text).split())
    if tokens & _HINGLISH_MARKERS:
        return "hinglish"
    return "en"


def _parse_number_token(token: str) -> Optional[int]:
    cleaned = token.strip().lower().replace(",", "")
    if cleaned.isdigit():
        return int(cleaned)
    return _NUMBER_WORDS.get(cleaned)


def _extract_time(text: str) -> Optional[str]:
    match = re.search(
        r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b",
        text,
        re.IGNORECASE,
    )
    if match:
        hour = int(match.group(1))
        mins = match.group(2)
        meridiem = match.group(3).replace(".", "").upper()
        formatted = f"{hour}:{mins} {meridiem}" if (mins and mins != "00") else f"{hour} {meridiem}"
        return f"{formatted} IST"

    baje_match = re.search(
        r"\b(\d{1,2}|ek|do|teen|chaar|char|paanch|panch|chhe|che|saat|aath|ath|nau|das|barah)\s*baje\b",
        text,
        re.IGNORECASE,
    )
    if baje_match:
        hour = _parse_number_token(baje_match.group(1))
        if hour is not None and 1 <= hour <= 12:
            # Within office hours (12 PM-8 PM IST), 1..8 maps to PM.
            meridiem = "PM" if 1 <= hour <= 8 or hour == 12 else "AM"
            return f"{hour} {meridiem} IST"

    at_match = re.search(r"\b(?:at|for)\s+(\d{1,2})(?::(\d{2}))?\b", text, re.IGNORECASE)
    if at_match:
        hour = int(at_match.group(1))
        mins = at_match.group(2)
        if 1 <= hour <= 12:
            meridiem = "PM" if 1 <= hour <= 8 or hour == 12 else "AM"
            formatted = f"{hour}:{mins} {meridiem}" if (mins and mins != "00") else f"{hour} {meridiem}"
            return f"{formatted} IST"
        if 13 <= hour <= 23:
            meridiem = "PM"
            h12 = hour - 12
            formatted = f"{h12}:{mins} {meridiem}" if (mins and mins != "00") else f"{h12} {meridiem}"
            return f"{formatted} IST"
    return None


def _clean_place(raw: str) -> str:
    cleaned = re.sub(
        r"\b(?:for|at|by|around|on|par|pe|ke liye|and|aur)\b.*$",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.")
    if not cleaned:
        return ""
    if "blr" in cleaned.lower() and "airport" in cleaned.lower():
        return "BLR Airport"
    if "airport" in cleaned.lower() and cleaned.lower() == "airport":
        return "BLR Airport"
    return " ".join(
        w.upper() if w.lower() == "blr" else w.capitalize() for w in cleaned.split()
    )


def _extract_cab_spec(text: str, default_pickup: str) -> Optional[CabRequestSpec]:
    lowered = text.lower()
    if not re.search(r"\b(cab|ride|taxi|sedan|suv|innova|mini|airport|bhej)\b", lowered):
        return None

    cab_type = "Prime Sedan"
    if "innova" in lowered or "suv" in lowered:
        cab_type = "Prime SUV"
    elif "mini" in lowered:
        cab_type = "Mini"

    pickup: Optional[str] = None
    drop: Optional[str] = None

    from_to = re.search(
        r"\bfrom\s+([a-zA-Z0-9\s]+?)\s+to\s+([a-zA-Z0-9\s]+?)(?=\s+(?:for|at|by|around|and|aur)\b|[,.]|$)",
        text,
        re.IGNORECASE,
    )
    se_tak = re.search(
        r"\b([a-zA-Z0-9\s]+?)\s+se\s+([a-zA-Z0-9\s]+?)\s+(?:ke liye|tak|ki cab|cab)\b",
        text,
        re.IGNORECASE,
    )
    if from_to:
        pickup = _clean_place(from_to.group(1))
        drop = _clean_place(from_to.group(2))
    elif se_tak:
        pickup = _clean_place(se_tak.group(1))
        drop = _clean_place(se_tak.group(2))
    else:
        ke_liye = re.search(
            r"\b([a-zA-Z0-9\s]+?)\s+ke liye\s+(?:ek\s+)?(?:cab|taxi|sedan|suv)\b",
            text,
            re.IGNORECASE,
        )
        to_only = re.search(
            r"\bto\s+([a-zA-Z0-9\s]+?)(?=\s+(?:for|at|by|around|and|aur)\b|[,.]|$)",
            text,
            re.IGNORECASE,
        )
        if ke_liye:
            drop = _clean_place(ke_liye.group(1))
        elif to_only:
            drop = _clean_place(to_only.group(1))
        elif "airport" in lowered:
            drop = "BLR Airport"

    if drop and not pickup:
        pickup = default_pickup

    pickup_time = _extract_time(text)
    return CabRequestSpec(
        pickup=pickup,
        drop=drop,
        pickup_time=pickup_time,
        cab_type=cab_type,
    )


def _extract_headcount(text: str) -> Optional[int]:
    num_pat = (
        r"(\d+|zero|shunya|one|ek|two|do|three|teen|four|chaar|char|five|paanch|panch|"
        r"six|chhe|che|cheh|seven|saat|eight|aath|ath|nine|nau|ten|das|eleven|twelve|barah|fifteen|twenty)"
    )
    patterns = [
        rf"\bfor\s+{num_pat}\s+(?:people|persons|guests|pax|members|folks|log|logon)\b",
        rf"\b{num_pat}\s+(?:people|persons|guests|pax|members|folks|log|logon|veg|non-veg|veg\s+thalis?|thalis?|biryanis?|combos?|snacks?|snack\s+boxes?)\b",
        rf"\bfor\s+{num_pat}\b(?!\s*(?:pm|am|baje|rs|inr|rupees))",
        rf"\bmake\s+it\s+{num_pat}\b",
    ]
    for pat in patterns:
        match = re.search(pat, text, re.IGNORECASE)
        if match:
            val = _parse_number_token(match.group(1))
            if val is not None:
                return val
    return None


def _extract_food_spec(
    text: str, default_delivery: str, *, has_existing_food: bool = False
) -> Optional[FoodRequestSpec]:
    lowered = text.lower()
    food_keywords = (
        "lunch",
        "thali",
        "biryani",
        "feast",
        "snack",
        "combo",
        "meal",
        "dinner",
        "breakfast",
        "food",
        "khana",
        "guests",
        "people",
        "logon",
    )
    has_food = any(kw in lowered for kw in food_keywords)
    headcount = _extract_headcount(text)

    if not has_food and not (has_existing_food and headcount is not None):
        return None

    items_query: Optional[str] = None
    if "biryani" in lowered or "feast" in lowered or "premium" in lowered:
        items_query = "Premium Biryani Feast"
    elif "snack" in lowered or "chai" in lowered or "samosa" in lowered:
        items_query = "Veg Snack Box"
    elif "combo" in lowered:
        items_query = "Office Combo"
    elif any(w in lowered for w in ("thali", "lunch", "meal", "dinner", "khana", "food")):
        items_query = "Veg Executive Thali"

    dietary = (
        "non-veg"
        if re.search(r"\bnon[-\s]?veg\b|\bchicken\b|\bmutton\b", lowered)
        else "veg"
    )
    delivery = default_delivery if "office" in lowered or not has_existing_food else None

    return FoodRequestSpec(
        items_query=items_query,
        headcount=headcount,
        dietary=dietary,
        delivery_location=delivery,
    )


def _extract_budget(
    text: str, *, has_cab: bool, has_food: bool
) -> Optional[BudgetConstraint]:
    lowered = text.lower()
    budget_match = re.search(
        r"\b(budget|limit|under|below|within|up\s*to|upto|max)\b[^0-9₹]{0,20}(?:₹|rs\.?|inr)?\s*([\d,]+)",
        lowered,
    )
    if not budget_match:
        # Also match "₹2,400 budget" / "2400 ki limit"
        budget_match = re.search(
            r"(?:₹|rs\.?|inr)\s*([\d,]+)\s*(?:ka\s+|ki\s+)?(?:budget|limit|cap)\b",
            lowered,
        )
        if not budget_match:
            return None
        amount = int(budget_match.group(1).replace(",", ""))
        operator = "lt" if "under" in lowered or "below" in lowered else "lte"
    else:
        kw = budget_match.group(1)
        amount = int(budget_match.group(2).replace(",", ""))
        operator = "lt" if kw in {"under", "below"} else "lte"

    scope: Optional[str] = None
    if any(w in lowered for w in ("lunch", "food", "meal", "thali", "dinner", "khana")):
        if "both" in lowered or "dono" in lowered or "combined" in lowered or "total" in lowered:
            scope = "total"
        else:
            if re.search(
                r"\b(lunch|food|meal|khana)\s+(?:ka\s+|ki\s+)?(?:budget|limit|cap)\b",
                lowered,
            ) or re.search(
                r"\b(?:lunch|food|meal|khana)\b[^.]{0,45}\b(?:under|within|up\s*to|budget)\b",
                lowered,
            ):
                scope = "food"
            elif has_cab and has_food:
                scope = "unclear"
            else:
                scope = "food"
    elif any(w in lowered for w in ("both", "dono", "combined", "total", "overall")):
        scope = "total"
    elif any(w in lowered for w in ("cab", "ride", "taxi")):
        scope = "cab"
    elif has_cab and has_food:
        scope = "unclear"

    return BudgetConstraint(limit_inr=amount, scope=scope, operator=operator)  # type: ignore[arg-type]


def parse_user_utterance(
    text: str,
    settings: Settings,
    *,
    has_existing_cab: bool = False,
    has_existing_food: bool = False,
    has_pending_alternative: bool = False,
    has_pending_budget_clarification: bool = False,
    clarification_field: Optional[str] = None,
) -> Optional[QuoteRequestInput]:
    """Deterministically extract a QuoteRequestInput from English or Hinglish text."""
    stripped = (text or "").strip()
    if not stripped:
        return None

    lang = detect_language(stripped)
    norm = normalize_utterance(stripped)

    if clarification_field == "limit_inr":
        match = re.fullmatch(r"(?:₹|rs\.?|inr)?\s*([0-9,]+)", stripped, re.IGNORECASE)
        if match:
            return QuoteRequestInput(budget=BudgetConstraint(limit_inr=int(match[1].replace(",", ""))))
    if clarification_field == "headcount":
        count = _parse_number_token(norm)
        if count is not None:
            return QuoteRequestInput(food=FoodRequestSpec(headcount=count))
    if clarification_field == "pickup_time":
        pickup_time = _extract_time(stripped)
        if pickup_time and len(norm.split()) <= 8:
            return QuoteRequestInput(cab=CabRequestSpec(pickup_time=pickup_time))
    if clarification_field in {"drop", "pickup", "delivery_location"}:
        if (
            len(norm.split()) <= 6
            and not re.search(r"\b(book|order|cancel|and|aur)\b", norm)
            and not _is_off_topic_or_nonsense(stripped)
        ):
            if clarification_field == "delivery_location":
                return QuoteRequestInput(food=FoodRequestSpec(delivery_location=stripped))
            return QuoteRequestInput(cab=CabRequestSpec(**{clarification_field: stripped}))

    if has_pending_alternative and any(
        w in norm for w in ("combo", "alternative", "cheaper", "sasta", "use that", "haan combo")
    ):
        headcount = _extract_headcount(stripped)
        food_edit = (
            FoodRequestSpec(headcount=headcount) if headcount is not None else None
        )
        return QuoteRequestInput(
            accept_alternative=True,
            food=food_edit,
            language=lang,
        )

    if has_pending_budget_clarification:
        if any(w in norm for w in ("both", "dono", "combined", "total")):
            return QuoteRequestInput(
                budget=BudgetConstraint(scope="total"),
                language=lang,
            )
        if any(w in norm for w in ("lunch", "food", "meal", "khana")):
            return QuoteRequestInput(
                budget=BudgetConstraint(scope="food"),
                language=lang,
            )

    profile = settings.coordinator_profile
    cab_spec = _extract_cab_spec(stripped, profile.office_location)
    food_spec = _extract_food_spec(
        stripped,
        profile.default_delivery_location,
        has_existing_food=has_existing_food,
    )
    budget = _extract_budget(
        stripped,
        has_cab=(cab_spec is not None or has_existing_cab),
        has_food=(food_spec is not None or has_existing_food),
    )

    if cab_spec is None and food_spec is None and budget is None:
        return None

    return QuoteRequestInput(
        cab=cab_spec,
        food=food_spec,
        budget=budget,
        language=lang,
    )


def decode_pcm16_16k_wav(wav_bytes: bytes) -> bytes:
    """Validate and extract raw PCM16 mono 16 kHz frames from a WAV container."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
    except wave.Error as exc:
        raise ValueError(f"Invalid WAV audio container: {exc}") from exc

    if channels != 1:
        raise ValueError(f"Expected mono WAV (1 channel), got {channels}.")
    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM WAV (2 bytes/sample), got {sample_width}.")
    if sample_rate != 16000:
        raise ValueError(f"Expected 16000 Hz sample rate, got {sample_rate}.")
    if not frames:
        raise ValueError("WAV audio payload contains zero frames.")
    return frames


class LiveInputClock:
    """Correlate Vertex transcript offsets or a delimited mic capture with PCM arrival."""

    def __init__(self) -> None:
        self.frames: list[tuple[int, float]] = []
        self.samples = 0
        self.first_frame: Optional[float] = None
        self.closed_captures: deque[float] = deque()
        self.finalized = False

    def receive_pcm(self, pcm: bytes) -> None:
        arrived = time.monotonic()
        self.frames.append((self.samples, arrived))
        self.samples += len(pcm) // 2
        if self.first_frame is None:
            self.first_frame = arrived
        self.finalized = False

    def transcript_start(self, offset: Optional[str]) -> Optional[float]:
        # Progressive ASR offsets are relative to the 16 kHz input stream.
        if offset and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?s", offset):
            sample = int(float(offset[:-1]) * 16000)
            if 0 <= sample < self.samples:
                index = bisect_right(self.frames, sample, key=lambda frame: frame[0]) - 1
                return self.frames[index][1]
        # With no offsets, retain the oldest possible frame until both the mic
        # and recognizer finish. Queued speech can only become less eligible.
        return self.closed_captures[0] if self.closed_captures else self.first_frame

    def end_capture(self) -> None:
        if self.first_frame is not None and not self.finalized:
            self.closed_captures.append(self.first_frame)
        self.first_frame = None
        self.finalized = False

    def end_transcript(self) -> None:
        if self.closed_captures:
            self.closed_captures.popleft()
        else:
            self.finalized = True


_GREETING_WORDS = frozenset(
    {
        "hi",
        "hii",
        "hiii",
        "hello",
        "helo",
        "hey",
        "hiya",
        "yo",
        "namaste",
        "namaskar",
    }
)
_GREETING_EXACT = _GREETING_WORDS | frozenset(
    {
        "hi silky",
        "hello silky",
        "hey silky",
        "namaste silky",
        "good morning",
        "good morning silky",
        "morning",
        "good afternoon",
        "good afternoon silky",
        "afternoon",
        "good evening",
        "good evening silky",
        "evening",
    }
)
_HOW_ARE_YOU_PHRASES = (
    "how are you",
    "how are u",
    "how r u",
    "hows it going",
    "how is it going",
    "hows your day",
    "how is your day",
    "whats up",
    "what is up",
    "wassup",
    "kaise ho",
    "kaisi ho",
    "kya haal",
    "aap kaise",
)
_PRESENCE_CHECK_PHRASES = (
    "can you hear me",
    "are you there",
    "you there",
    "good day",
    "nice to meet",
)
_CAPABILITY_PHRASES = (
    "who are you",
    "what are you",
    "what can you do",
    "what do you do",
    "how do you work",
    "how does this work",
    "can you help",
    "help me",
    "aap kaun",
    "tum kaun",
    "kya kar sakte",
)
_THANKS_WORDS = frozenset({"thanks", "thank", "thx", "ty", "shukriya", "dhanyavaad"})
_FAREWELL_PHRASES = ("bye", "goodbye", "good bye", "see you", "take care", "good night", "cya")
_FRIENDLY_ACKS = frozenset({"alright", "alrighty", "sure", "cool", "great", "awesome", "nice", "fine"})


def _is_friendly_greeting_or_chat(norm: str) -> bool:
    if not norm or _OFF_TOPIC_HINT_RE.search(norm) or _BOOKING_DOMAIN_RE.search(norm):
        return False
    words = norm.split()
    word_set = set(words)
    if norm in _GREETING_EXACT or norm in _FRIENDLY_ACKS or norm in _NOTHING_ELSE_EXACT:
        return True
    if any(p in norm for p in (*_HOW_ARE_YOU_PHRASES, *_PRESENCE_CHECK_PHRASES, *_CAPABILITY_PHRASES)):
        return True
    if len(words) <= 8 and (
        bool(word_set & _GREETING_WORDS)
        or bool(word_set & _THANKS_WORDS)
        or any(p in norm for p in ("good morning", "good afternoon", "good evening", *_FAREWELL_PHRASES))
    ):
        return True
    return False


_BOOKING_DOMAIN_RE = re.compile(
    r"\b(booking|cabs?|rides?|taxis?|meals?|lunch|dinner|breakfast|"
    r"snacks?|food|khana|mangwa|bhej|thalis?|biryanis?|office\s+(?:cab|ride|meal|lunch|policy|budget)|"
    r"spend\s+(?:cap|limit|policy)|policy|budget|both|dono|airport|sedan|suv|mini)\b"
    r"|\b(?:book|order|quote)\s+(?:a|an|the|me|us|some|my|our)?\s*(?:cab|ride|taxi|meal|lunch|dinner|food|order|it|both)\b",
    re.IGNORECASE,
)
_OFF_TOPIC_HINT_RE = re.compile(
    r"\b(joke|jokes|weather|temperature|forecast|rain|python|javascript|java|code|program|"
    r"script|html|css|sql|song|music|sing|rap|poem|story|movie|film|cricket|football|"
    r"score|match|news|stock|crypto|bitcoin|recipe|bake|cook|game|puzzle|riddle|math|"
    r"president|prime\s+minister|capital|translate|homework|essay|email|letter|roast|flirt)\b",
    re.IGNORECASE,
)
_OFF_TOPIC_QUESTION_RE = re.compile(
    r"^(who|what|why|when|where|how|tell me|write|explain|calculate|solve|generate|recommend)\b"
)


def _is_off_topic_or_nonsense(text: str) -> bool:
    """Detect unmistakable off-topic chatter or gibberish lacking any booking domain context."""
    norm = normalize_utterance(text)
    if not norm:
        return True
    if _is_friendly_greeting_or_chat(norm):
        return False
    if _OFF_TOPIC_HINT_RE.search(norm) or _OFF_TOPIC_QUESTION_RE.search(norm):
        return not bool(_BOOKING_DOMAIN_RE.search(norm))
    if _BOOKING_DOMAIN_RE.search(norm):
        return False
    tokens = [tok for tok in norm.split() if tok.isalpha()]
    if tokens and all(
        re.search(r"(.)\1{3,}", tok)
        or (len(tok) >= 4 and not re.search(r"[aeiouy]", tok))
        for tok in tokens
    ):
        return True
    return False


_NOTHING_ELSE_EXACT = frozenset(
    {
        "nothing else",
        "no nothing else",
        "no changes",
        "no thanks nothing else",
        "nope nothing else",
        "im good",
        "i am good",
        "all good",
        "thats all",
        "that is all",
        "thats it",
        "that is it",
        "nothing more",
        "kuch nahi",
        "aur kuch nahi",
        "bas itna hi",
        "bas yahi",
    }
)
_HINDI_CHAT_WORDS = frozenset(
    {
        "namaste",
        "namaskar",
        "kaise",
        "kaisi",
        "kya",
        "haal",
        "kaun",
        "aap",
        "tum",
        "kar",
        "sakte",
        "shukriya",
        "dhanyavaad",
        "ji",
        "kuch",
        "nahi",
        "bas",
        "aur",
        "itna",
        "yahi",
    }
)


def _conversational_reply(
    text: str, snap: Snapshot
) -> Optional[tuple[str, LanguageChoice]]:
    """Return a warm natural reply for greetings or small talk, else None."""
    norm = normalize_utterance(text)
    if not norm or _OFF_TOPIC_HINT_RE.search(norm) or _BOOKING_DOMAIN_RE.search(norm):
        return None
    words_list = norm.split()
    words = set(words_list)
    lang: LanguageChoice = "hinglish" if (words & _HINDI_CHAT_WORDS) else "en"

    if norm in _NOTHING_ELSE_EXACT:
        if snap.state == "AWAITING_CONFIRMATION" and snap.total_inr:
            msg = (
                f"Theek hai! Aapka ₹{snap.total_inr:,} ka quote ready hai — book karne ke liye Confirm bolein."
                if lang == "hinglish"
                else f"Got it! Your ₹{snap.total_inr:,} quote is ready — say Confirm or tap the mic whenever you'd like me to place it."
            )
            return msg, lang
        return "Alright! Tell me whenever you want a ride or team meal quoted.", lang

    if any(p in norm for p in _CAPABILITY_PHRASES) or norm == "help":
        if lang == "hinglish":
            return "Main Silky hoon. Main company spend limits check karke cabs aur team meals quote karti hoon, aur aapki voice confirmation par booking complete karti hoon.", "hinglish"
        return "I'm Silky, your corporate coordinator. I check office spend policy, quote team cabs and meals, and complete bookings once you confirm aloud.", lang

    if any(p in norm for p in _HOW_ARE_YOU_PHRASES):
        if lang == "hinglish":
            return "Main bilkul badhiya hoon, shukriya! Batayein aaj kaunsi cab ya team meal book karni hai?", "hinglish"
        return "Doing great, thanks for asking! What ride or team meal can I help you set up today?", lang

    if len(words_list) <= 8 and (words & _THANKS_WORDS or "much appreciated" in norm):
        if snap.state == "AWAITING_CONFIRMATION" and snap.total_inr:
            return f"You're welcome! Your ₹{snap.total_inr:,} quote is ready — just say confirm to book, or let me know if you want changes.", lang
        if lang == "hinglish":
            return "Aapka swagat hai! Jab bhi cab ya team meal chahiye ho, bas bol dein.", "hinglish"
        return "You're very welcome! Let me know whenever you need a ride, a team meal, or any updates.", lang

    if len(words_list) <= 6 and any(p in norm for p in _FAREWELL_PHRASES):
        return (
            "Alvida! Jab bhi cab ya team meal arrange karni ho tab wapas aayein."
            if lang == "hinglish"
            else "Goodbye! Come back anytime you need a corporate ride or team meal."
        ), lang

    is_greeting = (
        norm in _GREETING_EXACT
        or (
            len(words_list) <= 8
            and (
                bool(words & _GREETING_WORDS)
                or any(p in norm for p in ("good morning", "good afternoon", "good evening", *_PRESENCE_CHECK_PHRASES))
            )
        )
    )
    if is_greeting:
        if snap.state == "AWAITING_CONFIRMATION" and snap.total_inr:
            msg = (
                f"Namaste! Main Silky hoon. Aapka ₹{snap.total_inr:,} ka quote ready hai — confirm kehkar book karein ya badlaav batayein."
                if lang == "hinglish"
                else f"Hi there! Your ₹{snap.total_inr:,} quote is ready whenever you are — say confirm to book it, or tell me what to adjust."
            )
            return msg, lang
        if snap.clarification_field:
            field_hints = {
                "cab_route": "your cab pickup and destination",
                "pickup_time": "your cab pickup time",
                "headcount": "how many people the meal is for",
                "budget_scope": "whether that budget is for the cab, the meal, or both",
            }
            hint = field_hints.get(snap.clarification_field, "the remaining trip or meal details")
            return f"Hey! Whenever you're ready, just share {hint}.", lang

        if lang == "hinglish":
            primary = "Namaste! Main Silky hoon. Batayein kaunsi cab ya team meal arrange karni hai?"
            alt = "Namaste ji! Main sun rahi hoon — bas cab route ya meal details bata dein."
            return (alt if snap.message == primary else primary), "hinglish"
        elif "morning" in words:
            primary = "Good morning! I'm Silky. What ride or team meal can I arrange today?"
            alt = "Good morning again! Share your cab route or meal count whenever you're ready."
        elif "afternoon" in words:
            primary = "Good afternoon! I'm Silky. What ride or team meal can I quote for you?"
            alt = "Still here! Tell me your cab or team meal details whenever you'd like."
        elif "evening" in words:
            primary = "Good evening! I'm Silky. What ride or dinner order can I set up?"
            alt = "Right here whenever you're ready — just tell me the cab or meal details."
        elif any(p in norm for p in _PRESENCE_CHECK_PHRASES):
            primary = "Yes, I can hear you clearly! Tell me the cab route or team meal you'd like to set up."
            alt = "Loud and clear! What ride or team meal can I arrange for you today?"
        else:
            primary = "Hi! I'm Silky. What ride or team meal can I arrange for you today?"
            alt = "Hey again! Tell me the cab route or team meal you need whenever you're ready."
        return (alt if snap.message == primary else primary), lang

    if norm in _FRIENDLY_ACKS and snap.state != "AWAITING_CONFIRMATION":
        return "Ready whenever you are — tell me the cab ride or team meal you need.", lang

    return None


class VoiceOrchestrator:
    """Routes HTTP commands and live WebSocket audio through Gemini Live or local fallback."""

    def __init__(
        self,
        settings: Settings,
        sessions: SessionManager,
        speech: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.sessions = sessions
        self.speech = speech

    def live_available(self) -> bool:
        return self.settings.cloud_ready_reason is None

    async def handle_text_command(
        self,
        *,
        text: str,
        session_id: Optional[str] = None,
    ) -> Snapshot:
        """Process a typed/preset command. Text NEVER commits bookings."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Command text must not be empty.")

        if session_id is None:
            record = await self.sessions.create_session(mode="fallback")
            sid = record.session_id
        else:
            await self.sessions.get_snapshot(session_id)
            sid = session_id

        snap = await self.sessions.get_snapshot(sid)
        if await self.sessions.is_off_topic_closed(sid):
            return snap

        intent = classify_approval_utterance(clean_text)

        if intent == "decline" and snap.state in {
            "AWAITING_CONFIRMATION",
            "POLICY_WARNING",
            "NEEDS_CLARIFICATION",
            "PARTIAL",
        }:
            return await self.sessions.cancel_session(sid)

        # Typed "Confirm" / "Yes" must NOT book or log expenses (audio-only approval).
        if intent == "approve":
            if snap.state in {"AWAITING_CONFIRMATION", "PARTIAL"}:
                return snap.model_copy(
                    update={
                        "message": (
                            f"{snap.message} (Spoken audio confirmation is required after readback to book.)"
                        )
                    }
                )
            return snap

        parsed = parse_user_utterance(
            clean_text,
            self.settings,
            has_existing_cab=any(t.category == "cab" for t in snap.tasks),
            has_existing_food=any(t.category == "food" for t in snap.tasks),
            has_pending_alternative=(snap.alternative is not None),
            has_pending_budget_clarification=snap.clarification_field == "budget_scope",
            clarification_field=snap.clarification_field,
        )
        if parsed is None:
            conv = _conversational_reply(clean_text, snap)
            if conv is not None:
                reply_msg, reply_lang = conv
                keep_rb = (
                    snap.state == "AWAITING_CONFIRMATION"
                    and normalize_utterance(clean_text) in _NOTHING_ELSE_EXACT
                )
                return await self.sessions.reply_conversationally(
                    sid,
                    message=reply_msg,
                    language=reply_lang,
                    preserve_readback=keep_rb,
                )
            if not _OFF_TOPIC_HINT_RE.search(clean_text) and _BOOKING_DOMAIN_RE.search(clean_text):
                return await self.sessions.process_quote_request(
                    sid, QuoteRequestInput(language=detect_language(clean_text))
                )
            return await self.sessions.handle_off_topic(
                sid, language=detect_language(clean_text)
            )
        return await self.sessions.process_quote_request(sid, parsed)

    async def handle_wav_upload(
        self,
        *,
        wav_bytes: bytes,
        session_id: Optional[str] = None,
        transcript_hint: Optional[str] = None,
        capture_id: Optional[str] = None,
    ) -> Snapshot:
        """Decode a 16 kHz mono PCM WAV upload and route it through Live or fallback."""
        pcm_frames = decode_pcm16_16k_wav(wav_bytes)

        if session_id is None:
            record = await self.sessions.create_session(
                mode="live" if self.live_available() else "fallback"
            )
            sid = record.session_id
        else:
            await self.sessions.get_snapshot(session_id)
            sid = session_id

        started_at = await self.sessions.consume_wav_capture(sid, capture_id) if capture_id else None
        if self.live_available():
            try:
                async with asyncio.timeout(30):
                    return await self._run_live_wav_turn(sid, pcm_frames, started_at)
            except ApprovalConflictError:
                raise
            except Exception as exc:
                logger.warning("Live WAV turn failed (%s); falling back locally.", exc)
                await self.sessions.set_mode(sid, "fallback")

        if transcript_hint and transcript_hint.strip():
            return await self.handle_text_command(text=transcript_hint, session_id=sid)

        snap = await self.sessions.get_snapshot(sid)
        return snap.model_copy(
            update={
                "message": (
                    "Voice transcription is unavailable. Retry the recording or enter the request as text to get a quote."
                )
            }
        )

    async def _run_live_wav_turn(
        self, session_id: str, pcm_frames: bytes, started_at: Optional[float]
    ) -> Snapshot:
        """Send one WAV utterance through a Vertex/Gemini Live session with tool calling."""
        sync_client = build_genai_client(self.settings)
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
            ),
            system_instruction=build_system_instruction(self.settings),
            tools=[build_quote_tool()],
            input_audio_transcription=office_audio_transcription(self.settings),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.settings.live_voice_name
                    )
                )
            ),
        )
        quote_handled = False
        transcript_parts: list[str] = []
        input_finished = False
        try:
            async with sync_client.aio as client:
                async with client.live.connect(
                    model=self.settings.live_model, config=config
                ) as live_session:
                    await live_session.send_realtime_input(activity_start=types.ActivityStart())
                    chunk_size = 3200  # 100ms at 16kHz 16-bit mono
                    for offset in range(0, len(pcm_frames), chunk_size):
                        await live_session.send_realtime_input(
                            audio=types.Blob(
                                data=pcm_frames[offset : offset + chunk_size],
                                mime_type="audio/pcm;rate=16000",
                            )
                        )
                    await live_session.send_realtime_input(activity_end=types.ActivityEnd())

                    async for event in live_session.receive():
                        # Vertex native audio may finalize ASR at turn_complete
                        # without setting the optional transcription.finished flag.
                        if event.server_content and event.server_content.turn_complete:
                            input_finished = True
                        if (
                            event.server_content
                            and event.server_content.input_transcription
                        ):
                            transcription = event.server_content.input_transcription
                            input_finished = input_finished or bool(transcription.finished)
                            txt = transcription.text
                            if txt:
                                transcript_parts.append(txt)
                        if event.tool_call and event.tool_call.function_calls:
                            for call in event.tool_call.function_calls:
                                if call.name == "quote_request":
                                    req = QuoteRequestInput.model_validate(
                                        call.args or {}
                                    )
                                    snap = await self.sessions.process_quote_request(
                                        session_id, req
                                    )
                                    quote_handled = True
                                    await live_session.send_tool_response(
                                        function_responses=types.FunctionResponse(
                                            id=call.id,
                                            name=call.name,
                                            response=snap.model_dump(mode="json"),
                                        )
                                    )
        finally:
            sync_client.close()

        final_transcript = re.sub(
            r"\s+", " ", "".join(transcript_parts)
        ).strip()
        if final_transcript:
            turn = await self.sessions.register_audio_turn(
                session_id, final_transcript, started_at=started_at if input_finished else None
            )
            if (
                classify_approval_utterance(final_transcript) == "approve"
                and turn.arrived_after_readback
            ):
                snap = await self.sessions.confirm_session(
                    session_id,
                    quote_version=turn.quote_version,
                    approval_turn_id=turn.turn_id,
                )
            elif input_finished and not quote_handled:
                snap = await self.handle_text_command(text=final_transcript, session_id=session_id)
            else:
                snap = await self.sessions.get_snapshot(session_id)
            return snap.model_copy(update={"input_transcript": final_transcript})
        return await self.sessions.get_snapshot(session_id)

    async def run_ws_session(
        self,
        *,
        session_id: str,
        send_json: Callable[[dict[str, Any]], Coroutine[Any, Any, None]],
        send_bytes: Callable[[bytes], Coroutine[Any, Any, None]],
        receive_ws: Callable[[], Coroutine[Any, Any, dict[str, Any]]],
        push_to_talk: bool = False,
        client_readback: bool = False,
        async_confirm: bool = False,
    ) -> None:
        """Manage one persistent coordinator WebSocket session with Live + fallback support."""
        sync_client = None
        live_ctx = None
        live_session = None
        receiver_task: Optional[asyncio.Task[None]] = None
        ws_closed = False
        mode = "fallback"

        if self.live_available():
            try:
                sync_client = build_genai_client(self.settings)
                config = types.LiveConnectConfig(
                    response_modalities=["AUDIO"],
                    realtime_input_config=types.RealtimeInputConfig(
                        automatic_activity_detection=types.AutomaticActivityDetection(disabled=push_to_talk)
                    ),
                    system_instruction=build_system_instruction(self.settings),
                    tools=[build_quote_tool()],
                    input_audio_transcription=office_audio_transcription(self.settings),
                    output_audio_transcription=types.AudioTranscriptionConfig(),
                    context_window_compression=types.ContextWindowCompressionConfig(
                        sliding_window=types.SlidingWindow()
                    ),
                    session_resumption=types.SessionResumptionConfig(),
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=self.settings.live_voice_name
                            )
                        )
                    ),
                )
                await sync_client.aio.__aenter__()
                live_ctx = sync_client.aio.live.connect(
                    model=self.settings.live_model, config=config
                )
                live_session = await live_ctx.__aenter__()
                mode = "live"
            except Exception as exc:
                logger.warning("Vertex Live connect unavailable (%s); using fallback.", exc)
                mode = "fallback"
                if live_ctx is not None:
                    with contextlib.suppress(Exception):
                        await live_ctx.__aexit__(None, None, None)
                    live_ctx = None
                    live_session = None
                if sync_client is not None:
                    with contextlib.suppress(Exception):
                        await sync_client.aio.__aexit__(None, None, None)
                        sync_client.close()
                    sync_client = None

        await self.sessions.set_mode(session_id, mode)  # type: ignore[arg-type]
        await send_json(
            {
                "type": "session",
                "payload": {
                    "session_id": session_id,
                    "mode": mode,
                    "profile": self.settings.coordinator_profile.model_dump(),
                },
            }
        )
        initial_snap = await self.sessions.get_snapshot(session_id)
        await send_json({"type": "snapshot", "payload": initial_snap.model_dump(mode="json")})

        input_clock = LiveInputClock()

        async def _emit_snapshot(snap: Snapshot) -> None:
            if self.speech is not None and snap.message and snap.state != "IDLE":
                self.speech.prefetch(snap.message, language=snap.language)
            if not ws_closed:
                with contextlib.suppress(Exception):
                    await send_json({"type": "snapshot", "payload": snap.model_dump(mode="json")})

        async def _pump_live_events() -> None:
            assert live_session is not None
            in_buf: list[str] = []
            started_at: Optional[float] = None
            out_buf: list[str] = []
            turn_had_tool = False
            pending_text: Optional[str] = None
            while True:
                yielded_any = False
                async for event in live_session.receive():
                    yielded_any = True
                    if event.tool_call and event.tool_call.function_calls:
                        for call in event.tool_call.function_calls:
                            if call.name != "quote_request":
                                continue
                            turn_had_tool = True
                            pending_text = None
                            try:
                                req = QuoteRequestInput.model_validate(call.args or {})
                                snap = await self.sessions.process_quote_request(
                                    session_id, req
                                )
                                await _emit_snapshot(snap)
                                resp_payload = snap.model_dump(mode="json")
                            except Exception as tool_err:  # noqa: BLE001
                                resp_payload = {"error": str(tool_err)}
                            await live_session.send_tool_response(
                                function_responses=types.FunctionResponse(
                                    id=call.id,
                                    name=call.name,
                                    response=resp_payload,
                                )
                            )

                    sc = event.server_content
                    if not sc:
                        continue
                    if sc.interrupted:
                        pending_text = None
                        turn_had_tool = False
                        await self.sessions.disarm_readback(session_id)
                        await send_json({"type": "interrupted", "payload": {}})

                    if sc.input_transcription and sc.input_transcription.text:
                        if not in_buf:
                            started_at = input_clock.transcript_start(sc.input_transcription.start_offset)
                        in_buf.append(sc.input_transcription.text)

                    transcript_done = sc.input_transcription and sc.input_transcription.finished
                    if in_buf and (transcript_done or (sc.turn_complete and input_clock.closed_captures)):
                        transcript = re.sub(r"\s+", " ", "".join(in_buf)).strip()
                        in_buf.clear()
                        input_clock.end_transcript()
                        if transcript:
                            turn = await self.sessions.register_audio_turn(
                                session_id, transcript, started_at=started_at
                            )
                            await send_json(
                                {
                                    "type": "transcript",
                                    "payload": {
                                        "speaker": "coordinator",
                                        "text": transcript,
                                        "turn_id": turn.turn_id,
                                    },
                                }
                            )
                            intent = classify_approval_utterance(transcript)
                            try:
                                if intent == "approve" and turn.arrived_after_readback:
                                    if async_confirm:
                                        updated = await self.sessions.start_confirm_session(
                                            session_id,
                                            quote_version=turn.quote_version,
                                            approval_turn_id=turn.turn_id,
                                            on_complete=_emit_snapshot,
                                        )
                                    else:
                                        updated = await self.sessions.confirm_session(
                                            session_id, quote_version=turn.quote_version,
                                            approval_turn_id=turn.turn_id,
                                        )
                                elif intent == "decline":
                                    updated = await self.sessions.cancel_session(session_id)
                                else:
                                    updated = None
                            except ApprovalConflictError as exc:
                                # A concurrent edit can invalidate an otherwise eligible turn.
                                await send_json({"type": "error", "payload": {"detail": str(exc)}})
                            else:
                                if updated is not None:
                                    await _emit_snapshot(updated)
                                elif client_readback and not turn_had_tool and intent not in ("approve", "decline"):
                                    current_snap = await self.sessions.get_snapshot(session_id)
                                    if (
                                        _conversational_reply(transcript, current_snap) is not None
                                        or _is_off_topic_or_nonsense(transcript)
                                    ):
                                        updated = await self.handle_text_command(
                                            text=transcript, session_id=session_id
                                        )
                                        turn_had_tool = True
                                        pending_text = None
                                        await _emit_snapshot(updated)
                                    else:
                                        pending_text = transcript

                    if sc.output_transcription and sc.output_transcription.text:
                        out_buf.append(sc.output_transcription.text)

                    if out_buf and (
                        (sc.output_transcription and sc.output_transcription.finished)
                        or sc.turn_complete
                    ):
                        agent_txt = re.sub(r"\s+", " ", "".join(out_buf)).strip()
                        out_buf.clear()
                        if agent_txt:
                            await send_json(
                                {
                                    "type": "transcript",
                                    "payload": {
                                        "speaker": "agent",
                                        "text": agent_txt,
                                    },
                                }
                            )

                    if not client_readback and sc.model_turn and sc.model_turn.parts:
                        for part in sc.model_turn.parts:
                            blob = part.inline_data
                            if (
                                blob
                                and (blob.mime_type or "").startswith("audio/")
                                and blob.data
                            ):
                                await send_bytes(blob.data)
                    if client_readback and sc.turn_complete:
                        if pending_text and not turn_had_tool:
                            with contextlib.suppress(ApprovalConflictError):
                                updated = await self.handle_text_command(
                                    text=pending_text, session_id=session_id
                                )
                                await _emit_snapshot(updated)
                        pending_text = None
                        turn_had_tool = False
                        await send_json({"type": "turn_complete", "payload": {}})
                    elif sc.turn_complete:
                        pending_text = None
                        turn_had_tool = False
                if not yielded_any:
                    break

        async def _receive_live_events() -> None:
            try:
                await _pump_live_events()
            except Exception as exc:
                logger.warning("Live voice stream ended (%s)", type(exc).__name__)
                with contextlib.suppress(Exception):
                    await send_json({
                        "type": "error",
                        "payload": {"detail": "The voice connection dropped. Tap the mic or type to continue."},
                    })

        try:
            if live_session is not None:
                receiver_task = asyncio.create_task(_receive_live_events())

            while True:
                msg = await receive_ws()
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    break

                raw_bytes = msg.get("bytes")
                if raw_bytes is not None:
                    if live_session is not None and raw_bytes:
                        first_frame = input_clock.first_frame is None
                        input_clock.receive_pcm(raw_bytes)
                        if push_to_talk and first_frame:
                            await live_session.send_realtime_input(activity_start=types.ActivityStart())
                        await live_session.send_realtime_input(
                            audio=types.Blob(
                                data=raw_bytes, mime_type="audio/pcm;rate=16000"
                            )
                        )
                    continue

                raw_text = msg.get("text")
                if not raw_text:
                    continue
                try:
                    frame = json.loads(raw_text)
                except json.JSONDecodeError:
                    await send_json(
                        {"type": "error", "payload": {"detail": "Invalid JSON frame."}}
                    )
                    continue

                frame_type = frame.get("type")
                payload = frame.get("payload") or {}

                if frame_type == "audio_end" and live_session is not None:
                    if input_clock.first_frame is not None:
                        input_clock.end_capture()
                        if push_to_talk:
                            await live_session.send_realtime_input(activity_end=types.ActivityEnd())
                        else:
                            await live_session.send_realtime_input(audio_stream_end=True)
                    elif client_readback:
                        await send_json({"type": "empty_audio", "payload": {}})
                elif frame_type == "readback_interrupted":
                    await self.sessions.disarm_readback(session_id)
                elif frame_type == "readback_finished":
                    qv = payload.get("quote_version")
                    if isinstance(qv, int):
                        try:
                            snap = await self.sessions.mark_readback_finished(
                                session_id, qv
                            )
                            await send_json(
                                {
                                    "type": "snapshot",
                                    "payload": snap.model_dump(mode="json"),
                                }
                            )
                        except ApprovalConflictError as exc:
                            await send_json(
                                {"type": "error", "payload": {"detail": str(exc)}}
                            )
                elif frame_type == "text_command":
                    cmd_text = str(payload.get("text") or "").strip()
                    if cmd_text:
                        try:
                            snap = await self.handle_text_command(text=cmd_text, session_id=session_id)
                        except ApprovalConflictError as exc:
                            await send_json({"type": "error", "payload": {"detail": str(exc)}})
                            continue
                        await send_json(
                            {
                                "type": "transcript",
                                "payload": {"speaker": "coordinator", "text": cmd_text},
                            }
                        )
                        await send_json(
                            {
                                "type": "snapshot",
                                "payload": snap.model_dump(mode="json"),
                            }
                        )
                elif frame_type == "cancel":
                    with contextlib.suppress(ApprovalConflictError):
                        snap = await self.sessions.cancel_session(session_id)
                        await send_json(
                            {
                                "type": "snapshot",
                                "payload": snap.model_dump(mode="json"),
                            }
                        )
                elif frame_type == "ping":
                    await send_json({"type": "pong", "payload": {}})
        finally:
            ws_closed = True
            await self.sessions.disarm_readback(session_id)
            if receiver_task is not None:
                receiver_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await receiver_task
            if live_ctx is not None:
                with contextlib.suppress(Exception):
                    await live_ctx.__aexit__(None, None, None)
            if sync_client is not None:
                with contextlib.suppress(Exception):
                    await sync_client.aio.__aexit__(None, None, None)
                    sync_client.close()
