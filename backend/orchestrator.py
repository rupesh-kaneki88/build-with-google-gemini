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
from typing import Any, Callable, Coroutine, Literal, Optional
import wave

from google.genai import types
from pydantic import BaseModel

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
    "एक": 1,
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
        "dijiye",
        "deejiye",
    }
)


def office_audio_transcription(settings: Settings) -> types.AudioTranscriptionConfig:
    vocab = [
        v
        for v in (
            settings.coordinator_profile.office_name,
            settings.coordinator_profile.office_location,
            "Indiranagar",
            "thali",
            "biryani",
        )
        if v
    ]
    return types.AudioTranscriptionConfig(
        language_codes=["en-IN", "hi-IN"],
        custom_vocabulary=vocab,
    )


def _format_context_summary(
    session_context: Optional[dict[str, Any]],
    memories: Optional[list[dict[str, Any]]],
) -> tuple[str, str]:
    """Build compact prompt snippets for RL memories and active session chat context."""
    memory_parts: list[str] = []
    for item in (memories or [])[:6]:
        if float(item.get("reward_score", 0)) >= 0.5 and item.get("value"):
            memory_parts.append(f"{item['memory_key']}={item['value']}")
    memory_note = (
        f" Learned workspace memory cache: {'; '.join(memory_parts)}."
        if memory_parts
        else ""
    )

    if not session_context:
        return memory_note, ""

    draft_bits: list[str] = [f"state={session_context.get('state', 'IDLE')}"]
    if session_context.get("clarification_field"):
        draft_bits.append(f"awaiting_field={session_context['clarification_field']}")
    if session_context.get("draft_office_hint"):
        draft_bits.append(f"partial_office_area={session_context['draft_office_hint']}")
    for key in ("draft_cab", "draft_food", "draft_budget", "alternative"):
        val = session_context.get(key)
        if val:
            draft_bits.append(f"{key}={json.dumps(val, ensure_ascii=False)}")

    turns = session_context.get("turns") or []
    turn_lines = [
        f"{'Coordinator' if t.get('speaker') == 'user' else 'Silky'}: {str(t.get('text', ''))[:240]}"
        for t in turns[-8:]
        if t.get("text")
    ]
    turns_block = (
        " Recent conversation turns: " + " | ".join(turn_lines) + "."
        if turn_lines
        else ""
    )
    context_note = (
        f" Active session state ({', '.join(draft_bits)}).{turns_block}"
        if (turns_block or len(draft_bits) > 1 or session_context.get("state") != "IDLE")
        else ""
    )
    return memory_note, context_note


class _TextTurnPlan(BaseModel):
    action: Literal["quote_update", "cancel", "chat", "off_topic"]
    cab: Optional[CabRequestSpec] = None
    food: Optional[FoodRequestSpec] = None
    budget: Optional[BudgetConstraint] = None
    office_address: Optional[str] = None
    accept_alternative: bool = False
    language: Optional[LanguageChoice] = None
    reply: Optional[str] = None


class _WavTranscript(BaseModel):
    has_speech: bool
    transcript: str = ""


def build_system_instruction(
    settings: Settings,
    memories: Optional[list[dict[str, Any]]] = None,
    session_context: Optional[dict[str, Any]] = None,
) -> str:
    """System instruction grounding Gemini Live in Hinglish, readback, and tool rules."""
    profile = settings.coordinator_profile
    office_desc = (
        f"{profile.office_name} ({profile.office_location})"
        if profile.office_name
        else profile.office_location
    )
    if settings.use_database and not (profile.office_configured and profile.contact_phone):
        office_prompt = (
            "If a request needs the office pickup or delivery address, still send the requested items "
            "to quote_request. The tool will direct the user to the Coordinator Dashboard to save "
            "the office address and phone. Never ask for the shared office details in conversation."
        )
    else:
        office_prompt = (
            f"Office profile defaults: office={office_desc}, pickup={profile.office_location}, "
            f"delivery={profile.default_delivery_location}"
        )

    memory_note, context_note = _format_context_summary(session_context, memories)
    return (
        "You are Silky, a fast office operations coordinator assistant. "
        "Mirror the coordinator's English or Hinglish. "
        "Extract all requested purchases in one call to quote_request. "
        "Questions about an existing item's name, brand, or flavour are information requests. "
        "Do not call quote_request unless the user requests or changes a purchase. "
        "When the user says to book only one category, treat it as a quote edit; the server will narrow the request and require a new readback. "
        "The menu item Cold Drink has no specified brand or flavour. "
        "For a standalone request for a cold drink, use a headcount of one; ask only if the quantity is unclear. "
        "Apply any self-correction in the same utterance before calling the tool, and preserve unchanged quantities, times, and locations (for example, changing only 'non-veg' to 'veg' keeps the same headcount). "
        "Ignore background conversation. "
        "If the destination, time, or headcount is obscured by noise, leave it unspecified and ask for it. "
        "Ask for one missing detail at a time. "
        "Quote prices and limitations supplied by the tools only; never invent prices or bookings. "
        "Report booking success only from a receipt returned by the server. "
        "Never confirm or execute purchases inside tool calls—always wait for the coordinator's spoken approval after reading back the full total. "
        "Always pass pickup_time in 12-hour format like '6 PM' or '6:30 PM', never 24-hour format like '18:00'. "
        "Only assist with corporate cab bookings, team meals, and office spend policy. "
        "Available demo ONDC food menu: Veg/Non-Veg Executive Thali (₹270), Office Combo (₹270), Premium Biryani Feast (₹450), Veg Snack Box (₹90), Cold Drink / Beverage (₹40). "
        "When the coordinator already has a meal quoted and asks to add items (for example 'Cold drink bhi add karna hai' or 'also add snacks'), keep their existing meal and pass the new item in `food.addons` instead of overwriting `food.items_query`. "
        "If the coordinator sends off-topic or nonsensical requests, give a single warning to stay on topic; if they continue off-topic again, apologize, close the conversation, and invite them back when they need help with rides or team meals. "
        f"{office_prompt}, timezone={profile.timezone}, office hours={profile.office_hours}.{memory_note}{context_note} "
        "Use the active session state and recent conversation turns to understand follow-ups, pronouns, and clarifications seamlessly. "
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
                    "provider": {"type": "string", "description": "Optional ride app preference: Uber, Ola, or Rapido."},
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
                    "addons": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional extra items to add alongside the main meal (for example ['Cold Drink'], ['Veg Snack Box']).",
                    },
                    "remove_addons": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional previously added side items to remove.",
                    },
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
            "office_address": {
                "type": "string",
                "description": (
                    "Set this only for an explicit request to change the shared office address. "
                    "The tool will direct the user to the Coordinator Dashboard."
                ),
            },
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
    candidates: list[tuple[int, str]] = []

    for match in re.finditer(
        r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b",
        text,
        re.IGNORECASE,
    ):
        hour = int(match.group(1))
        mins = match.group(2)
        meridiem = match.group(3).replace(".", "").upper()
        formatted = f"{hour}:{mins} {meridiem}" if (mins and mins != "00") else f"{hour} {meridiem}"
        candidates.append((match.start(), f"{formatted} IST"))

    for match in re.finditer(
        r"\b(\d{1,2}|ek|do|teen|chaar|char|paanch|panch|chhe|che|saat|aath|ath|nau|das|barah)\s*baje\b",
        text,
        re.IGNORECASE,
    ):
        hour = _parse_number_token(match.group(1))
        if hour is not None and 1 <= hour <= 12:
            # Within office hours (12 PM-8 PM IST), 1..8 maps to PM.
            meridiem = "PM" if 1 <= hour <= 8 or hour == 12 else "AM"
            candidates.append((match.start(), f"{hour} {meridiem} IST"))

    for match in re.finditer(
        r"\b(?:at|for)\s+(\d{1,2})(?::(\d{2}))?\b(?!\s*(?:a\.?m\.?|p\.?m\.?|people|persons|guests|pax|members|thalis?|biryanis?|combos?|snacks?|rs|inr|rupees))",
        text,
        re.IGNORECASE,
    ):
        hour = int(match.group(1))
        mins = match.group(2)
        if 1 <= hour <= 12:
            meridiem = "PM" if 1 <= hour <= 8 or hour == 12 else "AM"
            formatted = f"{hour}:{mins} {meridiem}" if (mins and mins != "00") else f"{hour} {meridiem}"
            candidates.append((match.start(), f"{formatted} IST"))
        elif 13 <= hour <= 23:
            h12 = hour - 12
            formatted = f"{h12}:{mins} PM" if (mins and mins != "00") else f"{h12} PM"
            candidates.append((match.start(), f"{formatted} IST"))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        # Support trailing bare correction after an explicit time, e.g. "at 4 PM, actually 6".
        last_pos, last_time = candidates[-1]
        tail = text[last_pos:]
        bare_corr = list(
            re.finditer(
                r"\b(?:actually|sorry|wait|instead|nahi|make\s+it)\s+(\d{1,2})(?::(\d{2}))?\b(?!\s*(?:a\.?m\.?|p\.?m\.?|baje|people|persons|guests|pax|thalis?|biryanis?|combos?|snacks?|rs|inr|rupees))",
                tail,
                re.IGNORECASE,
            )
        )
        if bare_corr:
            m = bare_corr[-1]
            hour = int(m.group(1))
            mins = m.group(2)
            if 1 <= hour <= 12:
                mer = "PM" if 1 <= hour <= 8 or hour == 12 else "AM"
                fmt = f"{hour}:{mins} {mer}" if (mins and mins != "00") else f"{hour} {mer}"
                return f"{fmt} IST"
            if 13 <= hour <= 23:
                h12 = hour - 12
                fmt = f"{h12}:{mins} PM" if (mins and mins != "00") else f"{h12} PM"
                return f"{fmt} IST"
        return last_time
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
    if cleaned.lower() in {"office", "our office", "the office"}:
        return "Office"
    return " ".join(
        w.upper() if w.lower() == "blr" else w.capitalize() for w in cleaned.split()
    )


def _extract_cab_spec(
    text: str, default_pickup: Optional[str], *, has_existing_cab: bool = False
) -> Optional[CabRequestSpec]:
    lowered = text.lower()
    has_provider = re.search(r"\b(uber|ola|rapido)\b", lowered)
    has_ride_term = re.search(
        r"\b(cab|ride|taxi|sedan|suv|innova|mini|auto|bike|airport|bhej)\b",
        lowered,
    )
    if not has_ride_term and not has_provider:
        return None

    provider: Optional[str] = None
    provider_matches = list(re.finditer(r"\b(uber|ola|rapido)\b", lowered))
    if provider_matches:
        prov_tok = provider_matches[-1].group(1)
        provider = "Uber" if prov_tok == "uber" else ("Ola" if prov_tok == "ola" else "Rapido")

    cab_type = "Prime Sedan"
    tier_matches = list(
        re.finditer(r"\b(bike|moto|auto|xl|suv|innova|mini|go|premier|sedan)\b", lowered)
    )
    if tier_matches:
        tier_tok = tier_matches[-1].group(1)
        if tier_tok in {"bike", "moto"}:
            cab_type = "Rapido Bike"
            provider = provider or "Rapido"
        elif tier_tok == "auto":
            cab_type = f"{provider} Auto" if provider else "Auto"
        elif tier_tok in {"innova", "suv", "xl"}:
            cab_type = "Uber XL" if provider == "Uber" else "Prime SUV"
        elif tier_tok in {"mini", "go"}:
            cab_type = "Uber Go" if provider == "Uber" else ("Ola Mini" if provider == "Ola" else "Mini")
        elif tier_tok == "premier" and provider == "Uber":
            cab_type = "Uber Premier"
        elif tier_tok == "sedan":
            cab_type = "Prime Sedan"

    pickup: Optional[str] = None
    drop: Optional[str] = None

    from_to_matches = list(
        re.finditer(
            r"\bfrom\s+([a-zA-Z0-9\s]+?)\s+to\s+([a-zA-Z0-9\s]+?)(?=\s+(?:for|at|by|around|and|aur|via|on|actually|sorry|wait)\b|[,.]|$)",
            text,
            re.IGNORECASE,
        )
    )
    se_tak_matches = list(
        re.finditer(
            r"\b([a-zA-Z0-9\s]+?)\s+se\s+([a-zA-Z0-9\s]+?)\s+(?:ke liye|tak|ki cab|cab|uber|ola|rapido)\b",
            text,
            re.IGNORECASE,
        )
    )
    if from_to_matches:
        m = from_to_matches[-1]
        pickup = _clean_place(m.group(1))
        drop = _clean_place(m.group(2))
    elif se_tak_matches:
        m = se_tak_matches[-1]
        pickup = _clean_place(m.group(1))
        drop = _clean_place(m.group(2))
    else:
        ke_liye = list(
            re.finditer(
                r"\b([a-zA-Z0-9\s]+?)\s+ke liye\s+(?:ek\s+)?(?:cab|taxi|sedan|suv|uber|ola|rapido|auto|bike)\b",
                text,
                re.IGNORECASE,
            )
        )
        # Skip "switch to Uber / change to Ola / go with Rapido" when matching drop location.
        to_only_matches = [
            m
            for m in re.finditer(
                r"\bto\s+([a-zA-Z0-9\s]+?)(?=\s+(?:for|at|by|around|and|aur|via|on|actually|sorry|wait)\b|[,.]|$)",
                text,
                re.IGNORECASE,
            )
            if not re.fullmatch(
                r"(?:uber|ola|rapido|sedan|suv|xl|mini|auto|bike)(?:\s+\w+)?",
                m.group(1).strip(),
                re.IGNORECASE,
            )
        ]
        if ke_liye:
            drop = _clean_place(ke_liye[-1].group(1))
        elif to_only_matches:
            drop = _clean_place(to_only_matches[-1].group(1))
        elif "airport" in lowered:
            drop = "BLR Airport"

    # Handle mid-sentence drop corrections such as "to Indiranagar, actually Whitefield".
    if drop:
        drop_corr = list(
            re.finditer(
                r"\b(?:actually|sorry|wait|instead|make\s+it|nahi)\s+(?:to\s+)?([a-zA-Z][a-zA-Z0-9\s]{1,32}?)(?=\s+(?:for|at|by|around|and|aur|via|on)\b|[,.]|$)",
                text,
                re.IGNORECASE,
            )
        )
        for cm in drop_corr:
            candidate = _clean_place(cm.group(1))
            cand_low = candidate.lower()
            if (
                candidate
                and not re.search(
                    r"\b(uber|ola|rapido|cab|taxi|ride|sedan|suv|xl|mini|go|premier|auto|bike|thali|biryani|lunch|dinner|meal|combo|snack|veg|non|pm|am|baje)\b",
                    cand_low,
                )
                and _parse_number_token(cand_low) is None
                and not _is_off_topic_or_nonsense(candidate)
            ):
                drop = candidate

    if drop and not pickup and not has_existing_cab and default_pickup:
        pickup = default_pickup

    pickup_time = _extract_time(text)
    return CabRequestSpec(
        pickup=pickup,
        drop=drop,
        pickup_time=pickup_time,
        cab_type=cab_type,
        provider=provider,
    )


def _extract_headcount(text: str) -> Optional[int]:
    num_pat = (
        r"(\d+|zero|shunya|one|ek|एक|two|do|three|teen|four|chaar|char|five|paanch|panch|"
        r"six|chhe|che|cheh|seven|saat|eight|aath|ath|nine|nau|ten|das|eleven|twelve|barah|fifteen|twenty)"
    )
    patterns = [
        rf"\b{num_pat}\s+(?:people|persons?|guests|pax|members|folks|log|logon|व्यक्ति|पर्सन|लोगों?|veg|non-veg|veg\s+thalis?|thalis?|biryanis?|combos?|snacks?|snack\s+boxes?|lunches)(?=\W|$)",
        rf"\bfor\s+{num_pat}\b(?!\s*(?:pm|am|a\.m\.|p\.m\.|baje|:|rs|inr|rupees))",
        rf"\b(?:actually|sorry|wait|instead|i\s+mean|nahi)\s+(?:make\s+it\s+)?{num_pat}\b(?!\s*(?:pm|am|a\.m\.|p\.m\.|baje|:|rs|inr|rupees))",
        rf"\bmake\s+it\s+{num_pat}\b(?!\s*(?:pm|am|a\.m\.|p\.m\.|baje|:|rs|inr|rupees))",
    ]
    matches: list[tuple[int, int]] = []
    for pat in patterns:
        for match in re.finditer(pat, text, re.IGNORECASE):
            val = _parse_number_token(match.group(1))
            if val is not None:
                matches.append((match.start(1), val))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[-1][1]


def _extract_food_spec(
    text: str, default_delivery: Optional[str], *, has_existing_food: bool = False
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
        "cold drink",
        "soft drink",
        "beverage",
        "coke",
        "pepsi",
        "soda",
        "cola",
        "sprite",
        "juice",
        "lassi",
        "chaas",
        "buttermilk",
        "water",
        "drink",
    )
    has_food = any(kw in lowered for kw in food_keywords)
    headcount = _extract_headcount(text)

    if not has_food and not (has_existing_food and headcount is not None):
        return None

    specific_dishes: list[tuple[int, str]] = []
    for pat, label in (
        (r"\b(?:biryani|premium|feast)\b", "Premium Biryani Feast"),
        (r"\b(?:snacks?|samosas?|chai|coffee|tea|pakora)\b", "Veg Snack Box"),
        (
            r"\b(?:cold\s*drinks?|soft\s*drinks?|beverages?|coke|pepsi|soda|cola|sprite|juice|lassi|chaas|buttermilk|water|drinks?)\b",
            "Cold Drink",
        ),
        (r"\bcombos?\b", "Office Combo"),
        (r"\bthalis?\b", "Veg Executive Thali"),
    ):
        for m in re.finditer(pat, lowered):
            specific_dishes.append((m.start(), label))

    is_remove = bool(re.search(r"\b(remove|hata|hatado|hatao|without|no)\b", lowered))
    is_additive = bool(
        re.search(r"\b(add|bhi|also|plus|extra|along\s+with|ke\s+saath|with)\b", lowered)
    )
    ordered_labels = [lbl for _, lbl in sorted(specific_dishes, key=lambda item: item[0])]
    unique_labels = list(dict.fromkeys(ordered_labels))

    items_query: Optional[str] = None
    addons: list[str] = []
    remove_addons: list[str] = []

    if has_existing_food and is_remove and unique_labels:
        remove_addons = unique_labels
    elif has_existing_food and is_additive and unique_labels:
        addons = unique_labels
    elif unique_labels:
        main_candidates = [lbl for lbl in unique_labels if lbl != "Cold Drink"]
        if main_candidates:
            items_query = main_candidates[-1]
            addons = [lbl for lbl in unique_labels if lbl != items_query]
        elif any(w in lowered for w in ("lunch", "meal", "dinner", "khana", "food")):
            items_query = "Veg Executive Thali"
            addons = ["Cold Drink"]
        else:
            items_query = unique_labels[-1]
    elif any(w in lowered for w in ("lunch", "meal", "dinner", "khana", "food")):
        items_query = "Veg Executive Thali"

    if (
        headcount is None
        and items_query == "Cold Drink"
        and not is_additive
        and not is_remove
        and re.search(r"\b(?:a|one|ek)\s+(?:cold\s*drink|soft\s*drink|beverage)\b", lowered)
    ):
        headcount = 1

    diet_matches: list[tuple[int, str]] = []
    for m in re.finditer(r"\b(non[-\s]?veg|chicken|mutton|veg)\b", lowered):
        tok = m.group(1)
        diet_matches.append((m.start(), "veg" if tok == "veg" else "non-veg"))
    dietary = sorted(diet_matches, key=lambda x: x[0])[-1][1] if diet_matches else "veg"
    delivery: Optional[str] = None
    explicit_delivery = re.search(
        r"\b(?:deliver(?:\s+it)?\s+to|delivery\s+(?:to|at))\s+([a-zA-Z0-9\s,.-]{2,60}?)(?=\s+(?:for|at|by|around|and|aur|actually)\b|$)",
        text,
        re.IGNORECASE,
    )
    if explicit_delivery:
        delivery = _clean_place(explicit_delivery.group(1))
    elif "office" in lowered:
        delivery = default_delivery or "Office"
    elif not has_existing_food:
        delivery = default_delivery

    return FoodRequestSpec(
        items_query=items_query,
        headcount=headcount,
        dietary=dietary,
        delivery_location=delivery,
        addons=addons,
        remove_addons=remove_addons,
    )


def _extract_budget(
    text: str, *, has_cab: bool, has_food: bool
) -> Optional[BudgetConstraint]:
    lowered = text.lower()
    matches: list[tuple[int, int, str]] = []
    for m in re.finditer(
        r"\b(budget|limit|under|below|within|up\s*to|upto|max)\b[^0-9₹]{0,20}(?:₹|rs\.?|inr)?\s*([\d,]+)",
        lowered,
    ):
        kw = m.group(1)
        amt = int(m.group(2).replace(",", ""))
        matches.append((m.start(), amt, "lt" if kw in {"under", "below"} else "lte"))
    for m in re.finditer(
        r"(?:₹|rs\.?|inr)\s*([\d,]+)\s*(?:ka\s+|ki\s+)?(?:budget|limit|cap)\b",
        lowered,
    ):
        amt = int(m.group(1).replace(",", ""))
        matches.append((m.start(), amt, "lt" if "under" in lowered or "below" in lowered else "lte"))
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    _, amount, operator = matches[-1]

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


def _only_requested_category(text: str) -> Optional[Literal["cab", "food"]]:
    """Recognize explicit scope changes, separate from quantity edits."""
    norm = normalize_utterance(text)
    action = r"(?:book(?:ing)?|confirm|order|keep|arrange|बुक|कन्फर्म|कंफर्म|ऑर्डर)"
    only = r"(?:only|just|sirf|bas|keval|सिर्फ़?|बस|केवल)"
    if not re.search(rf"(?<!\S){action}(?!\S)", norm) or re.search(
        r"(?<!\S)(?:also|bhi|भी|not|dont|don t|nahi|nahin|mat|नहीं|मत)(?!\S)", norm
    ):
        return None

    cab = r"(?:cab|ride|taxi|कैब|टैक्सी)"
    food = r"(?:meal|lunch|dinner|food|khana|मील|लंच|डिनर|खाना)"
    asks_cab = bool(re.search(rf"(?<!\S){cab}(?!\S)", norm))
    asks_food = bool(re.search(rf"(?<!\S){food}(?!\S)", norm))
    if asks_cab == asks_food:
        return None
    item = cab if asks_cab else food
    qualifier = r"(?:(?:the|this) |(?:\S+ ){1,4}(?:ka|ki|ke|का|की|के) )?"
    if re.search(
        rf"(?<!\S)(?:{only} (?:{action} )?{qualifier}{item}(?!\S)"
        rf"|{item} (?:only|hi|ही)(?=$| {action}(?!\S)))",
        norm,
    ):
        return "cab" if asks_cab else "food"
    return None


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
    only_category = _only_requested_category(norm)
    if only_category == "food":
        return QuoteRequestInput(
            only_category=only_category,
            food=FoodRequestSpec(headcount=_extract_headcount(stripped)),
            language=lang,
        )
    if only_category == "cab":
        return QuoteRequestInput(
            only_category=only_category,
            cab=_extract_cab_spec(stripped, None, has_existing_cab=has_existing_cab) or CabRequestSpec(),
            language=lang,
        )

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
    if clarification_field == "office_address" and norm in {"resume request", "continue", "resume"}:
        return QuoteRequestInput(language=lang)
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

    explicit_office_address: Optional[str] = None
    office_set_match = re.search(
        r"\b(?:(?:my|our|the)?\s*office\s+address\s+(?:is|to|=)|(?:save|set)\s+(?:my|our)?\s*office\s+(?:address|location)\s+(?:to|as|is))\s+([^.!?\n]{3,140}?)(?=\s+(?:and|aur)\s+(?:book|order|get)\b|[.!?]|$)",
        stripped,
        re.IGNORECASE,
    )
    if office_set_match:
        explicit_office_address = office_set_match.group(1).strip(" ,.")

    profile = settings.coordinator_profile
    office_ready = not settings.use_database or bool(profile.office_configured and profile.contact_phone)
    default_pickup = profile.office_location if office_ready else None
    default_delivery = profile.default_delivery_location if office_ready else None

    cab_spec = _extract_cab_spec(
        stripped, default_pickup, has_existing_cab=has_existing_cab
    )
    food_spec = _extract_food_spec(
        stripped,
        default_delivery,
        has_existing_food=has_existing_food,
    )
    budget = _extract_budget(
        stripped,
        has_cab=(cab_spec is not None or has_existing_cab),
        has_food=(food_spec is not None or has_existing_food),
    )

    if cab_spec is None and food_spec is None and budget is None and not explicit_office_address:
        return None

    return QuoteRequestInput(
        cab=cab_spec,
        food=food_spec,
        budget=budget,
        office_address=explicit_office_address,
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
    r"\b(booking|cabs?|rides?|taxis?|ubers?|olas?|rapidos?|autos?|bikes?|meals?|lunch|dinner|breakfast|"
    r"snacks?|food|khana|mangwa|bhej|thalis?|biryanis?|cold\s*drinks?|soft\s*drinks?|drinks?|beverages?|"
    r"coke|pepsi|soda|juice|lassi|water|office\s+(?:cab|ride|meal|lunch|policy|budget|address)|"
    r"spend\s+(?:cap|limit|policy)|policy|budget|both|dono|airport|sedan|suv|mini)\b"
    r"|\b(?:book|order|quote|use|take|switch\s+to|add)\s+(?:a|an|the|me|us|some|my|our)?\s*(?:cab|ride|taxi|uber|ola|rapido|meal|lunch|dinner|food|order|it|both|cold\s*drink|drink|snacks?)\b",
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


def _has_quoted_drink(snapshot: Snapshot) -> bool:
    return any(task.category == "food" and "cold drink" in task.summary.lower() for task in snapshot.tasks)


def _wait_for_quote_transcript(snapshot: Snapshot) -> bool:
    return snapshot.state in {"AWAITING_CONFIRMATION", "PARTIAL", "POLICY_WARNING"} or (
        snapshot.state == "NEEDS_CLARIFICATION" and snapshot.quote_version > 0
    )


def _asks_which_drink(text: str, snapshot: Snapshot) -> bool:
    words = normalize_utterance(text)
    if re.search(r"\b(?:switch|replace|change|add|remove|instead|mangwa|hata)\b", words):
        return False
    asks_type = re.search(
        r"\b(?:which|what (?:kind|type|drink|cold drink)|brand|flavou?r|kaun ?s[aei])\b|कौन\s*स[ाीे]",
        words,
    )
    asks_named_drink = re.search(r"\b(?:is it|is that|is the drink) (?:a )?(?:coke|pepsi|sprite|cola)\b", words)
    names_drink = re.search(r"\b(?:drink|beverage|soda|cola|coke|pepsi|sprite)\b", words)
    refers_to_quoted_drink = _has_quoted_drink(snapshot) and re.search(
        r"\b(?:(?:which|what) (?:brand|flavou?r)|(?:which one|what kind|what type) is (?:it|that)|(?:brand|flavou?r) kaun ?s[aei])\b",
        words,
    )
    return bool(asks_named_drink or (asks_type and names_drink) or refers_to_quoted_drink)


def _use_local_transcript(text: str, snapshot: Snapshot) -> bool:
    return bool(_only_requested_category(text) or _asks_which_drink(text, snapshot))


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

    async def _load_prompt_context(
        self, session_id: str
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        memories = (
            await self.sessions._db.list_memories(limit=6)
            if self.sessions._db is not None
            else []
        )
        session_context = await self.sessions.get_llm_context(session_id)
        return memories, session_context

    async def _interpret_text_with_context(
        self, *, session_id: str, user_text: str
    ) -> Optional[_TextTurnPlan]:
        """Use Gemini Flash with recent chat turns and draft state for nuanced text follow-ups."""
        memories, session_context = await self._load_prompt_context(session_id)
        profile = self.settings.coordinator_profile
        caps = self.settings.budget_caps
        memory_note, context_note = _format_context_summary(session_context, memories)
        prompt = (
            "You interpret the coordinator's latest message for Silky (corporate cab bookings, team meals, office address setup, spend policy).\n"
            f"Workspace settings: office_configured={profile.office_configured}, office_location={profile.office_location!r}, "
            f"cab_cap_inr={caps.cab_inr}, meal_cap_inr={caps.meal_inr}, per_head_cap_inr={caps.per_head_inr}, "
            f"office_hours={profile.office_hours}, timezone={profile.timezone}.\n"
            f"{memory_note}\n"
            f"{context_note}\n"
            f"Latest coordinator message: {user_text!r}\n\n"
            "Instructions:\n"
            "- Return action='quote_update' if the message provides, updates, or clarifies cab details (pickup, drop, 12h pickup_time like '6 PM', cab_type, provider), "
            "food details (items_query, headcount, dietary 'veg'/'non-veg', delivery_location, addons=['Cold Drink'], remove_addons), budget limits, office_address, or accepts the combo (accept_alternative=true). "
            "Menu: Veg/Non-Veg Executive Thali (₹270), Office Combo (₹270), Premium Biryani Feast (₹450), Veg Snack Box (₹90), Cold Drink (₹40). When adding sides/drinks to an existing meal, set food.addons=['Cold Drink'] and leave food.items_query null. "
            "Only fill fields newly provided or updated by the latest message; leave unchanged fields null.\n"
            "- For shared office setup, direct the user to the Coordinator Dashboard. Do not ask for the office address or phone in chat.\n"
            "- Return action='cancel' only if they explicitly want to cancel/abort the current request.\n"
            "- Return action='chat' ONLY for on-topic questions/clarifications about spend limits, cab/meal flow, or confirmations; never invent prices or claim any order is booked.\n"
            "- Return action='off_topic' if the message is unrelated to corporate rides, team meals, office location, or spend policy.\n"
            "- Mirror 'en' or 'hinglish' in language."
        )
        sync_client = None
        try:
            sync_client = build_genai_client(
                self.settings, location=self.settings.text_location
            )
            async with asyncio.timeout(10):
                async with sync_client.aio as aclient:
                    response = await aclient.models.generate_content(
                        model=self.settings.text_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=_TextTurnPlan,
                            temperature=0.0,
                        ),
                    )
            raw = (response.text or "").strip()
            if not raw:
                return None
            return _TextTurnPlan.model_validate_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Text LLM context fallback skipped (%s)", type(exc).__name__)
            return None
        finally:
            if sync_client is not None:
                sync_client.close()

    async def _transcribe_wav_with_flash(self, wav_bytes: bytes) -> Optional[str]:
        """Transcribe spoken English/Hinglish WAV audio cleanly via Gemini Flash."""
        started = time.perf_counter()
        prompt = (
            "Determine if this audio contains clear human speech in English, Hindi, or Hinglish. "
            "If there is only silence, background noise, breathing, mic clicks, or non-speech tones, "
            "return has_speech=false and transcript=''. Otherwise transcribe verbatim."
        )
        sync_client = None
        try:
            sync_client = build_genai_client(
                self.settings, location=self.settings.text_location
            )
            async with asyncio.timeout(10):
                async with sync_client.aio as aclient:
                    response = await aclient.models.generate_content(
                        model=self.settings.text_model,
                        contents=[
                            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                            prompt,
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=_WavTranscript,
                            temperature=0.0,
                        ),
                    )
            raw = (response.text or "").strip()
            if not raw:
                return None
            parsed = _WavTranscript.model_validate_json(raw)
            clean = re.sub(r"\s+", " ", parsed.transcript).strip() if parsed.has_speech else ""
            logger.info(
                "Flash WAV transcribe in %dms (speech=%s, len=%d)",
                round((time.perf_counter() - started) * 1000),
                bool(clean),
                len(clean),
            )
            return clean or None
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Flash WAV transcribe failed in %dms (%s: %s)",
                round((time.perf_counter() - started) * 1000),
                type(exc).__name__,
                exc,
            )
            return None
        finally:
            if sync_client is not None:
                sync_client.close()

    async def handle_text_command(
        self,
        *,
        text: str,
        session_id: Optional[str] = None,
        record_user: bool = True,
        channel: Literal["voice", "text"] = "text",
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

        if record_user:
            await self.sessions.record_conversation_turn(
                sid,
                speaker="user",
                channel=channel,
                text=clean_text,
                state=snap.state,
                quote_version=snap.quote_version,
            )

        intent = classify_approval_utterance(clean_text)

        if intent == "decline" and snap.state in {
            "AWAITING_CONFIRMATION",
            "POLICY_WARNING",
            "NEEDS_CLARIFICATION",
            "PARTIAL",
        }:
            out = await self.sessions.cancel_session(sid)
        elif _asks_which_drink(clean_text, snap):
            language = detect_language(clean_text)
            reply = (
                "Menu mein sirf Cold Drink likha hai. Brand ya flavour diya nahi gaya hai."
                if language == "hinglish"
                else "The menu lists it as Cold Drink. The vendor hasn't specified a brand or flavour."
            )
            out = await self.sessions.reply_conversationally(
                sid, message=reply, language=language,
                preserve_readback=True,
            )
        elif intent == "approve":
            # Typed "Confirm" / "Yes" must NOT book or log expenses (audio-only approval).
            language = detect_language(clean_text)
            if snap.readback_armed:
                prompt = "Confirm bolkar approve karein." if language == "hinglish" else "Give your approval aloud."
            else:
                prompt = "Pehle main poora quote suna deti hoon." if language == "hinglish" else "I'll read the full quote first."
            out = (
                snap.model_copy(update={"message": prompt})
                if snap.state in {"AWAITING_CONFIRMATION", "PARTIAL"}
                else snap
            )
        else:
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
                    out = await self.sessions.reply_conversationally(
                        sid,
                        message=reply_msg,
                        language=reply_lang,
                        preserve_readback=keep_rb,
                    )
                elif _OFF_TOPIC_HINT_RE.search(clean_text) and not _BOOKING_DOMAIN_RE.search(clean_text):
                    out = await self.sessions.handle_off_topic(
                        sid, language=detect_language(clean_text)
                    )
                else:
                    plan = (
                        await self._interpret_text_with_context(
                            session_id=sid, user_text=clean_text
                        )
                        if self.live_available()
                        else None
                    )
                    if plan is not None and plan.action == "quote_update":
                        out = await self.sessions.process_quote_request(
                            sid,
                            QuoteRequestInput(
                                cab=plan.cab,
                                food=plan.food,
                                budget=plan.budget,
                                office_address=plan.office_address,
                                accept_alternative=plan.accept_alternative,
                                language=plan.language or detect_language(clean_text),
                            ),
                        )
                    elif (
                        plan is not None
                        and plan.action == "cancel"
                        and snap.state
                        in {
                            "AWAITING_CONFIRMATION",
                            "POLICY_WARNING",
                            "NEEDS_CLARIFICATION",
                            "PARTIAL",
                        }
                    ):
                        out = await self.sessions.cancel_session(sid)
                    elif plan is not None and plan.action == "chat" and plan.reply:
                        out = await self.sessions.reply_conversationally(
                            sid,
                            message=plan.reply,
                            language=plan.language or detect_language(clean_text),
                            preserve_readback=(snap.state == "AWAITING_CONFIRMATION"),
                        )
                    elif plan is not None and plan.action == "off_topic":
                        out = await self.sessions.handle_off_topic(
                            sid, language=plan.language or detect_language(clean_text)
                        )
                    elif _BOOKING_DOMAIN_RE.search(clean_text):
                        out = await self.sessions.process_quote_request(
                            sid, QuoteRequestInput(language=detect_language(clean_text))
                        )
                    else:
                        out = await self.sessions.handle_off_topic(
                            sid, language=detect_language(clean_text)
                        )
            else:
                out = await self.sessions.process_quote_request(sid, parsed)

        await self.sessions.record_conversation_turn(
            sid,
            speaker="agent",
            channel=channel,
            text=out.message,
            state=out.state,
            quote_version=out.quote_version,
            latency_ms=out.latency_ms,
        )
        final_snap = await self.sessions.get_snapshot(sid)
        return final_snap.model_copy(update={"message": out.message})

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
        live_failed = False
        if self.live_available():
            wav_started = time.perf_counter()
            try:
                async with asyncio.timeout(8):
                    return await self._run_live_wav_turn(sid, pcm_frames, started_at)
            except ApprovalConflictError:
                raise
            except Exception as exc:
                live_failed = True
                logger.warning(
                    "Live WAV turn failed in %dms (%s: %s); falling back locally.",
                    round((time.perf_counter() - wav_started) * 1000),
                    type(exc).__name__,
                    exc,
                )
                await self.sessions.set_mode(sid, "fallback")

        if transcript_hint and transcript_hint.strip():
            return await self.handle_text_command(
                text=transcript_hint, session_id=sid, record_user=True, channel="voice"
            )

        if live_failed and self.live_available():
            flash_transcript = await self._transcribe_wav_with_flash(wav_bytes)
            if flash_transcript:
                turn = await self.sessions.register_audio_turn(
                    sid, flash_transcript, started_at=started_at
                )
                if (
                    classify_approval_utterance(flash_transcript) == "approve"
                    and turn.arrived_after_readback
                ):
                    pre = await self.sessions.get_snapshot(sid)
                    await self.sessions.record_conversation_turn(
                        sid,
                        speaker="user",
                        channel="voice",
                        text=flash_transcript,
                        state=pre.state,
                        quote_version=pre.quote_version,
                    )
                    done_snap = await self.sessions.confirm_session(
                        sid,
                        quote_version=turn.quote_version,
                        approval_turn_id=turn.turn_id,
                    )
                    return done_snap.model_copy(update={"input_transcript": flash_transcript})
                handled = await self.handle_text_command(
                    text=flash_transcript,
                    session_id=sid,
                    record_user=True,
                    channel="voice",
                )
                return handled.model_copy(update={"input_transcript": flash_transcript})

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
        memories, session_context = await self._load_prompt_context(session_id)
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
            ),
            system_instruction=build_system_instruction(
                self.settings, memories=memories, session_context=session_context
            ),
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
        wait_for_transcript = _wait_for_quote_transcript(await self.sessions.get_snapshot(session_id))
        deferred_quote: Optional[QuoteRequestInput] = None
        quote_handled = False
        transcript_parts: list[str] = []
        input_finished = False
        turn_start = time.perf_counter()
        try:
            async with sync_client.aio as client:
                async with client.live.connect(
                    model=self.settings.live_model, config=config
                ) as live_session:
                    connect_ms = round((time.perf_counter() - turn_start) * 1000)
                    await live_session.send_realtime_input(activity_start=types.ActivityStart())
                    chunk_size = 3200  # 100ms at 16kHz 16-bit mono
                    for offset in range(0, len(pcm_frames), chunk_size):
                        await live_session.send_realtime_input(
                            audio=types.Blob(
                                data=pcm_frames[offset : offset + chunk_size],
                                mime_type="audio/pcm;rate=16000",
                            )
                        )
                    if pcm_frames:
                        await live_session.send_realtime_input(
                            audio=types.Blob(
                                data=b"\x00\x00" * 4800,
                                mime_type="audio/pcm;rate=16000",
                            )
                        )
                    await live_session.send_realtime_input(activity_end=types.ActivityEnd())
                    send_ms = round((time.perf_counter() - turn_start) * 1000) - connect_ms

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
                                    if wait_for_transcript:
                                        deferred_quote = req
                                        response = {"status": "awaiting_transcript"}
                                    else:
                                        snap = await self.sessions.process_quote_request(session_id, req)
                                        quote_handled = True
                                        response = snap.model_dump(mode="json")
                                    await live_session.send_tool_response(
                                        function_responses=types.FunctionResponse(
                                            id=call.id,
                                            name=call.name,
                                            response=response,
                                        )
                                    )
        finally:
            sync_client.close()

        final_transcript = re.sub(
            r"\s+", " ", "".join(transcript_parts)
        ).strip()
        logger.info(
            "Live WAV completed: connect=%dms send=%dms total=%dms transcript=%r quote_handled=%s",
            connect_ms,
            send_ms,
            round((time.perf_counter() - turn_start) * 1000),
            final_transcript[:80],
            quote_handled,
        )
        if final_transcript:
            turn = await self.sessions.register_audio_turn(
                session_id, final_transcript, started_at=started_at if input_finished else None
            )
            pre_snap = await self.sessions.get_snapshot(session_id)
            await self.sessions.record_conversation_turn(
                session_id,
                speaker="user",
                channel="voice",
                text=final_transcript,
                state=pre_snap.state,
                quote_version=pre_snap.quote_version,
            )
            intent = classify_approval_utterance(final_transcript)
            if intent == "approve" and turn.arrived_after_readback:
                snap = await self.sessions.confirm_session(
                    session_id,
                    quote_version=turn.quote_version,
                    approval_turn_id=turn.turn_id,
                )
            elif (
                deferred_quote is not None
                and input_finished
                and intent == "other"
                and not _use_local_transcript(final_transcript, pre_snap)
            ):
                snap = await self.sessions.process_quote_request(session_id, deferred_quote)
                await self.sessions.record_conversation_turn(
                    session_id, speaker="agent", channel="voice", text=snap.message,
                    state=snap.state, quote_version=snap.quote_version, latency_ms=snap.latency_ms,
                )
            elif input_finished and not quote_handled:
                snap = await self.handle_text_command(
                    text=final_transcript, session_id=session_id, record_user=False, channel="voice"
                )
            else:
                snap = await self.sessions.get_snapshot(session_id)
                if quote_handled:
                    await self.sessions.record_conversation_turn(
                        session_id,
                        speaker="agent",
                        channel="voice",
                        text=snap.message,
                        state=snap.state,
                        quote_version=snap.quote_version,
                        latency_ms=snap.latency_ms,
                    )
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
                memories, session_context = await self._load_prompt_context(session_id)
                config = types.LiveConnectConfig(
                    response_modalities=["AUDIO"],
                    realtime_input_config=types.RealtimeInputConfig(
                        automatic_activity_detection=types.AutomaticActivityDetection(disabled=push_to_talk)
                    ),
                    system_instruction=build_system_instruction(
                        self.settings, memories=memories, session_context=session_context
                    ),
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
                ws_connect_start = time.perf_counter()
                await sync_client.aio.__aenter__()
                live_ctx = sync_client.aio.live.connect(
                    model=self.settings.live_model, config=config
                )
                live_session = await live_ctx.__aenter__()
                mode = "live"
                logger.info(
                    "WS %s Live connect ready in %dms",
                    session_id,
                    round((time.perf_counter() - ws_connect_start) * 1000),
                )
            except Exception as exc:
                logger.warning("Vertex Live connect unavailable (%s: %s); using fallback.", type(exc).__name__, exc)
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
                },
            }
        )
        initial_snap = await self.sessions.get_snapshot(session_id)
        await send_json({"type": "snapshot", "payload": initial_snap.model_dump(mode="json")})

        input_clock = LiveInputClock()

        async def _emit_snapshot(snap: Snapshot) -> None:
            if self.speech is not None and snap.message and snap.state != "IDLE":
                self.speech.prefetch(snap.speech_to_prefetch, language=snap.language)
            if not ws_closed:
                with contextlib.suppress(Exception):
                    await send_json({"type": "snapshot", "payload": snap.model_dump(mode="json")})

        async def _pump_live_events() -> None:
            assert live_session is not None
            in_buf: list[str] = []
            started_at: Optional[float] = None
            out_buf: list[str] = []
            turn_had_tool = False
            tool_snap: Optional[Snapshot] = None
            pending_text: Optional[str] = None
            deferred_quote: Optional[QuoteRequestInput] = None
            server_handled_turn = False
            finalized_request = False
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
                                if server_handled_turn:
                                    resp_payload = {"status": "handled_by_server"}
                                elif client_readback and _wait_for_quote_transcript(
                                    await self.sessions.get_snapshot(session_id)
                                ):
                                    deferred_quote = req
                                    resp_payload = {"status": "awaiting_transcript"}
                                else:
                                    snap = await self.sessions.process_quote_request(session_id, req)
                                    tool_snap = snap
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
                        deferred_quote = None
                        server_handled_turn = False
                        finalized_request = False
                        pending_text = None
                        turn_had_tool = False
                        tool_snap = None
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
                            pre_snap = await self.sessions.get_snapshot(session_id)
                            await self.sessions.record_conversation_turn(
                                session_id,
                                speaker="user",
                                channel="voice",
                                text=transcript,
                                state=pre_snap.state,
                                quote_version=pre_snap.quote_version,
                            )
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
                            local_reply = client_readback and _use_local_transcript(transcript, pre_snap)
                            server_handled_turn = local_reply or intent != "other"
                            finalized_request = not server_handled_turn
                            if server_handled_turn:
                                deferred_quote = None
                                pending_text = None
                            try:
                                if local_reply or (
                                    client_readback and intent == "approve" and not turn.arrived_after_readback
                                ):
                                    updated = await self.handle_text_command(
                                        text=transcript, session_id=session_id, record_user=False, channel="voice"
                                    )
                                elif intent == "approve" and turn.arrived_after_readback:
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
                                    await self.sessions.record_conversation_turn(
                                        session_id,
                                        speaker="agent",
                                        channel="voice",
                                        text=updated.message,
                                        state=updated.state,
                                        quote_version=updated.quote_version,
                                        latency_ms=updated.latency_ms,
                                    )
                                    updated = await self.sessions.get_snapshot(session_id)
                                else:
                                    updated = None
                            except ApprovalConflictError as exc:
                                # A concurrent edit can invalidate an otherwise eligible turn.
                                await send_json({"type": "error", "payload": {"detail": str(exc)}})
                            else:
                                if updated is not None:
                                    tool_snap = None
                                    await _emit_snapshot(updated)
                                elif tool_snap is not None:
                                    await self.sessions.record_conversation_turn(
                                        session_id,
                                        speaker="agent",
                                        channel="voice",
                                        text=tool_snap.message,
                                        state=tool_snap.state,
                                        quote_version=tool_snap.quote_version,
                                        latency_ms=tool_snap.latency_ms,
                                    )
                                    tool_snap = None
                                elif client_readback and not turn_had_tool and intent not in ("approve", "decline"):
                                    current_snap = await self.sessions.get_snapshot(session_id)
                                    if (
                                        _conversational_reply(transcript, current_snap) is not None
                                        or _is_off_topic_or_nonsense(transcript)
                                    ):
                                        updated = await self.handle_text_command(
                                            text=transcript, session_id=session_id, record_user=False, channel="voice"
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
                            if not client_readback and not turn_had_tool:
                                cur = await self.sessions.get_snapshot(session_id)
                                await self.sessions.record_conversation_turn(
                                    session_id,
                                    speaker="agent",
                                    channel="voice",
                                    text=agent_txt,
                                    state=cur.state,
                                    quote_version=cur.quote_version,
                                )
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
                        if deferred_quote is not None and finalized_request:
                            try:
                                tool_snap = await self.sessions.process_quote_request(session_id, deferred_quote)
                                await _emit_snapshot(tool_snap)
                            except (ApprovalConflictError, ValueError) as exc:
                                await send_json({"type": "error", "payload": {"detail": str(exc)}})
                        if pending_text and not turn_had_tool:
                            with contextlib.suppress(ApprovalConflictError):
                                updated = await self.handle_text_command(
                                    text=pending_text, session_id=session_id, record_user=False, channel="voice"
                                )
                                await _emit_snapshot(updated)
                        elif tool_snap is not None:
                            await self.sessions.record_conversation_turn(
                                session_id,
                                speaker="agent",
                                channel="voice",
                                text=tool_snap.message,
                                state=tool_snap.state,
                                quote_version=tool_snap.quote_version,
                                latency_ms=tool_snap.latency_ms,
                            )
                        pending_text = None
                        turn_had_tool = False
                        tool_snap = None
                        deferred_quote = None
                        server_handled_turn = False
                        finalized_request = False
                        await send_json({"type": "turn_complete", "payload": {}})
                    elif sc.turn_complete:
                        if tool_snap is not None:
                            await self.sessions.record_conversation_turn(
                                session_id,
                                speaker="agent",
                                channel="voice",
                                text=tool_snap.message,
                                state=tool_snap.state,
                                quote_version=tool_snap.quote_version,
                                latency_ms=tool_snap.latency_ms,
                            )
                        pending_text = None
                        turn_had_tool = False
                        tool_snap = None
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
                            await live_session.send_realtime_input(
                                audio=types.Blob(
                                    data=b"\x00\x00" * 4800,
                                    mime_type="audio/pcm;rate=16000",
                                )
                            )
                            await live_session.send_realtime_input(activity_end=types.ActivityEnd())
                        else:
                            await live_session.send_realtime_input(audio_stream_end=True)
                        logger.info("WS %s audio_end sent", session_id)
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
                        await self.sessions.record_conversation_turn(
                            session_id,
                            speaker="agent",
                            channel="text",
                            text=snap.message,
                            state=snap.state,
                            quote_version=snap.quote_version,
                            latency_ms=snap.latency_ms,
                        )
                        snap = await self.sessions.get_snapshot(session_id)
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
