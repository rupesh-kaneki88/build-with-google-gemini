"""Office spend policy validation, approval guardrails, and atomic session journal."""

import asyncio
import contextlib
import hashlib
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from typing import Any, Callable, Coroutine, Literal, Optional
import unicodedata
import uuid
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from backend.config import BudgetCaps, Settings
from backend.tools.ledger_tool import (
    get_all_expenses,
    log_expense,
    mirror_expenses_to_sheet,
)
from backend.tools.mobility_tool import CabQuote, book_cab, format_spoken_time, get_cab_quote
from backend.tools.routing_tool import fetch_live_route
from backend.tools.ondc_food_tool import (
    MENU_ITEMS,
    FoodQuote,
    get_food_quote,
    place_food_order,
    resolve_menu_item,
)

SessionState = Literal[
    "IDLE",
    "NEEDS_CLARIFICATION",
    "POLICY_WARNING",
    "AWAITING_CONFIRMATION",
    "EXECUTING",
    "COMPLETED",
    "PARTIAL",
    "CANCELLED",
]
BudgetScope = Optional[Literal["cab", "food", "total", "unclear"]]
BudgetOperator = Literal["lt", "lte"]
LanguageChoice = Literal["en", "hinglish"]


class SessionNotFoundError(KeyError):
    """Raised when an unknown session ID is requested."""


class ApprovalConflictError(RuntimeError):
    """Raised when confirmation is stale, unarmed, or lacks fresh audio approval."""


class CabRequestSpec(BaseModel):
    pickup: Optional[str] = None
    drop: Optional[str] = None
    pickup_time: Optional[str] = None
    cab_type: str = "Prime Sedan"
    provider: Optional[str] = None
    passenger_name: str = "Guest"


class FoodRequestSpec(BaseModel):
    items_query: Optional[str] = None
    headcount: Optional[int] = None
    dietary: str = "veg"
    delivery_location: Optional[str] = None
    addons: list[str] = Field(default_factory=list)
    remove_addons: list[str] = Field(default_factory=list)


class BudgetConstraint(BaseModel):
    limit_inr: Optional[int] = None
    scope: BudgetScope = None
    operator: BudgetOperator = "lte"


class QuoteRequestInput(BaseModel):
    """Structured read-only quote request aligned with the single model tool."""

    cab: Optional[CabRequestSpec] = None
    food: Optional[FoodRequestSpec] = None
    budget: Optional[BudgetConstraint] = None
    office_address: Optional[str] = None
    language: Optional[LanguageChoice] = None
    accept_alternative: bool = False
    only_category: Optional[Literal["cab", "food"]] = None


class PolicyBreach(BaseModel):
    rule_id: str
    category: Literal["cab", "food", "total"]
    cap_inr: int
    actual_inr: int
    excess_inr: int
    per_head_cap_inr: Optional[int] = None
    per_head_actual_inr: Optional[int] = None
    detail: str


class AlternativeOffer(BaseModel):
    items_query: str = "Office Combo"
    headcount: int
    unit_price_inr: int
    total_inr: int
    summary: str


class ObservedAudioTurn(BaseModel):
    turn_id: str
    transcript: str
    quote_version: int
    arrived_after_readback: bool
    created_at: str


class ConversationTurn(BaseModel):
    turn_id: str
    session_id: str
    seq: int
    speaker: Literal["user", "agent"]
    channel: Literal["voice", "text", "system"] = "text"
    text: str
    state: SessionState
    quote_version: int = 0
    latency_ms: Optional[int] = None
    created_at: str


class SnapshotTask(BaseModel):
    category: Literal["cab", "food"]
    vendor: str
    summary: str
    amount_inr: int
    status: str
    receipt_id: Optional[str] = None
    action_url: Optional[str] = None
    action_label: Optional[str] = None
    options: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


class CoordinatorDecision(BaseModel):
    action: Literal["approve", "reject"]
    quote_version: int
    coordinator: str
    decided_at: str
    reason: Optional[str] = None


class Snapshot(BaseModel):
    """UI & API response snapshot matching dashboard-fixtures.json."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    quote_version: int
    state: SessionState
    message: str
    total_inr: int
    tasks: list[SnapshotTask] = Field(default_factory=list)
    expenses: list[dict[str, Any]] = Field(default_factory=list)
    latency_ms: Optional[int] = None
    input_transcript: Optional[str] = None
    readback_message: Optional[str] = None
    informational_reply: bool = False
    language: LanguageChoice = "en"
    # Non-breaking operational metadata for console / diagnostics:
    retry_approval_turn_id: Optional[str] = None
    coordinator_decision: Optional[CoordinatorDecision] = None
    readback_armed: bool = False
    clarification_field: Optional[str] = None
    alternative: Optional[AlternativeOffer] = None
    policy_breaches: list[PolicyBreach] = Field(default_factory=list)
    sheet_sync_error: Optional[str] = None
    mode: Literal["live", "fallback"] = "fallback"
    turns: list[ConversationTurn] = Field(default_factory=list)

    @property
    def speech_to_prefetch(self) -> str:
        if self.informational_reply or self.retry_approval_turn_id:
            return self.message
        return self.readback_message or self.message


class SessionRecord(BaseModel):
    # A playback acknowledgement is valid only in the process that observed it.
    _armed_at: Optional[float] = PrivateAttr(default=None)
    _wav_capture: Optional[tuple[str, float]] = PrivateAttr(default=None)
    session_id: str
    quote_version: int = 0
    state: SessionState = "IDLE"
    clarification_field: Optional[str] = None
    informational_reply: bool = False
    message: str = "Ready for your voice or text request."
    language: LanguageChoice = "en"
    draft_cab: Optional[CabRequestSpec] = None
    draft_food: Optional[FoodRequestSpec] = None
    draft_budget: Optional[BudgetConstraint] = None
    cab_quote: Optional[CabQuote] = None
    food_quote: Optional[FoodQuote] = None
    alternative: Optional[AlternativeOffer] = None
    policy_breaches: list[PolicyBreach] = Field(default_factory=list)
    readback_completed_version: Optional[int] = None
    observed_audio_turns: dict[str, ObservedAudioTurn] = Field(default_factory=dict)
    approved_turn_id: Optional[str] = None
    coordinator_decision: Optional[CoordinatorDecision] = None
    approved_version: Optional[int] = None
    off_topic_count: int = 0
    draft_office_hint: Optional[str] = None
    committed_expense_ids: list[str] = Field(default_factory=list)
    sheet_sync_error: Optional[str] = None
    latency_ms: Optional[int] = None
    mode: Literal["live", "fallback"] = "fallback"


_EXPLICIT_APPROVALS = frozenset(
    {
        "confirm",
        "yes",
        "yes confirm",
        "yes please",
        "confirm both",
        "approve",
        "approved",
        "book",
        "book it",
        "book both",
        "place it",
        "go ahead",
        "proceed",
        "ok",
        "okay",
        "ok confirm",
        "ok book it",
        "haan",
        "han",
        "haanji",
        "hanji",
        "haan kar do",
        "han kar do",
        "haan kardo",
        "haan book kar do",
        "haan book kardo",
        "kar do",
        "kardo",
        "book kar do",
        "book kardo",
        "theek hai",
        "thik hai",
        "हाँ",
        "हाँ जी",
        "हाँ कर दो",
        "हाँ बुक कर दो",
        "कर दो",
        "बुक कर दो",
        "ठीक है",
    }
)

_EXPLICIT_DECLINES = frozenset(
    {
        "no",
        "nope",
        "cancel",
        "cancel it",
        "cancel karo",
        "nahi",
        "nahin",
        "na",
        "nahi cancel karo",
        "mat karo",
        "dont",
        "don't",
        "stop",
        "reject",
        "abort",
        "नहीं",
        "नहीं कैंसल करो",
        "कैंसल",
        "कैंसल करो",
        "मत करो",
    }
)

_POLITE_HINGLISH_APPROVAL = re.compile(
    r"(?:(?:yes|haan|han|हाँ|हां|यस) )?(?:(?:please|kripya|प्लीज़?|कृपया) )?"
    r"(?:(?:confirm|book|कन्फर्म|कंफर्म|बुक) )?"
    r"(?:kar ?(?:dijiye|deejiye)|कर ?(?:दीजिए|दीजिये))"
)

_EXPLICIT_ENGLISH_APPROVAL = re.compile(
    r"(?:(?:yes|ok|okay) )?(?:please )?"
    r"(?:(?:go ahead and )?(?:confirm|approve|book|place)"
    r"(?: (?:it|this|that|them|both|(?:the|this|that) (?:booking|order|request)))?|do it)"
    r"(?: please)?"
)


def normalize_utterance(text: str) -> str:
    """Normalize case, Unicode form, punctuation, and whitespace for approval checks."""
    normalized = unicodedata.normalize("NFC", text or "").lower().strip()
    cleaned = re.sub(r"[.,!?;:\"'`~()\[\]{}<>।|/\\-]+", " ", normalized)
    return re.sub(r"\s+", " ", cleaned).strip()


_OFFICE_FILLER_PREFIX_RE = re.compile(
    r"^(?:(?:my|our|the)\s+office(?:\s+address)?\s+is(?:\s+at|\s+in|\s+near|\s+on)?|"
    r"office(?:\s+address)?\s+is(?:\s+at|\s+in|\s+near|\s+on)?|"
    r"(?:the\s+)?address\s+is(?:\s+at|\s+in|\s+near)?|"
    r"it(?:'?s|\s+is)(?:\s+at|\s+in|\s+near|\s+on)?|"
    r"located\s+(?:at|in|near)|"
    r"we(?:'?re|\s+are)\s+(?:at|in|near)|"
    r"humara\s+office(?:\s+address)?)\s+",
    re.IGNORECASE,
)
_PREMISE_OR_STREET_RE = re.compile(
    r"\b(tower|towers|tech\s+park|park|plaza|complex|campus|building|bldg|floor|flr|"
    r"suite|wing|plot|house|villa|enclave|chambers|arcade|centre|center|mall|colony|"
    r"wework|regus|awfis|indiqube|prestige|embassy|bagmane|manyata|salarpuria|"
    r"ecospace|ecoworld|divyasree|rmz|hq|headquarters|cross|main|lane|street|road|rd|st|"
    r"avenue|ave|sector|block|phase|stage|circle|signal|junction|opp|opposite|"
    r"behind|beside)\b",
    re.IGNORECASE,
)
_BARE_CITY_TOKENS = frozenset({"bengaluru", "bangalore", "blr", "karnataka", "india"})


def clean_office_address_reply(raw: str) -> str:
    """Strip conversational wrappers such as 'its in koramangala' -> 'koramangala'."""
    cleaned = _OFFICE_FILLER_PREFIX_RE.sub("", (raw or "").strip())
    cleaned = re.sub(r"^(?:at|in|near|on)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\s+(?:pe\s+hai|mein\s+hai|me\s+hai|par\s+hai)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip(" ,.")


def is_detailed_office_address(raw: str) -> bool:
    """Require at least a building/premise/number/street plus locality (reject bare area names)."""
    cleaned = clean_office_address_reply(raw)
    if not cleaned:
        return False
    parts = [
        p.strip()
        for p in cleaned.split(",")
        if p.strip() and p.strip().lower() not in _BARE_CITY_TOKENS
    ]
    core = ", ".join(parts) if parts else cleaned
    words = [
        tok
        for tok in re.findall(r"[a-z0-9]+", core.lower())
        if tok not in _BARE_CITY_TOKENS
    ]
    if len(words) < 3:
        return False
    has_number = bool(re.search(r"\d", core))
    has_premise = bool(_PREMISE_OR_STREET_RE.search(core))
    return has_number or has_premise


def office_setup_message(language: LanguageChoice) -> str:
    if language == "hinglish":
        return "Coordinator Dashboard mein office address aur contact number save karein, phir request resume karein."
    return "Save the office address and contact phone in the Coordinator Dashboard, then resume your request."


def classify_approval_utterance(
    transcript: str,
) -> Literal["approve", "decline", "other"]:
    """Classify an utterance as explicit approval, explicit decline, or edit/other."""
    norm = normalize_utterance(transcript)
    if not norm:
        return "other"
    if (
        norm in _EXPLICIT_APPROVALS
        or _EXPLICIT_ENGLISH_APPROVAL.fullmatch(norm)
        or _POLITE_HINGLISH_APPROVAL.fullmatch(norm)
    ):
        return "approve"
    if norm in _EXPLICIT_DECLINES:
        return "decline"
    return "other"


def _format_inr(amount_inr: int) -> str:
    return f"₹{amount_inr:,}"


def _now_ist(tz_name: str = "Asia/Kolkata") -> str:
    return datetime.now(ZoneInfo(tz_name)).replace(microsecond=0).isoformat()


def evaluate_policy(
    *,
    cab_quote: Optional[CabQuote],
    food_quote: Optional[FoodQuote],
    budget: Optional[BudgetConstraint],
    caps: BudgetCaps,
) -> tuple[list[PolicyBreach], Optional[AlternativeOffer]]:
    """Evaluate office policy caps and user limits using exact integer paise math."""
    breaches: list[PolicyBreach] = []
    alternative: Optional[AlternativeOffer] = None

    cab_paise = cab_quote.fare_inr * 100 if cab_quote else 0
    food_paise = food_quote.total_inr * 100 if food_quote else 0
    total_paise = cab_paise + food_paise

    if cab_quote is not None:
        cab_cap_paise = caps.cab_inr * 100
        if cab_paise > cab_cap_paise:
            breaches.append(
                PolicyBreach(
                    rule_id="C1",
                    category="cab",
                    cap_inr=caps.cab_inr,
                    actual_inr=cab_quote.fare_inr,
                    excess_inr=(cab_paise - cab_cap_paise) // 100,
                    detail=f"Cab ₹{cab_quote.fare_inr:,} exceeds ₹{caps.cab_inr:,} cap.",
                )
            )

    if food_quote is not None:
        meal_cap_paise = caps.meal_inr * 100
        if food_paise > meal_cap_paise:
            breaches.append(
                PolicyBreach(
                    rule_id="M1",
                    category="food",
                    cap_inr=caps.meal_inr,
                    actual_inr=food_quote.total_inr,
                    excess_inr=(food_paise - meal_cap_paise) // 100,
                    detail=(
                        f"Meal {_format_inr(food_quote.total_inr)} exceeds "
                        f"{_format_inr(caps.meal_inr)} cap by "
                        f"{_format_inr((food_paise - meal_cap_paise) // 100)}."
                    ),
                )
            )

        per_head_cap_paise = caps.per_head_inr * 100
        max_food_for_headcount_paise = per_head_cap_paise * food_quote.headcount
        if food_paise > max_food_for_headcount_paise:
            actual_per_head = food_quote.total_inr // food_quote.headcount
            breaches.append(
                PolicyBreach(
                    rule_id="M2",
                    category="food",
                    cap_inr=caps.per_head_inr * food_quote.headcount,
                    actual_inr=food_quote.total_inr,
                    excess_inr=(food_paise - max_food_for_headcount_paise) // 100,
                    per_head_cap_inr=caps.per_head_inr,
                    per_head_actual_inr=actual_per_head,
                    detail=(
                        f"Per-person spend {_format_inr(actual_per_head)} exceeds "
                        f"{_format_inr(caps.per_head_inr)} cap by "
                        f"{_format_inr(actual_per_head - caps.per_head_inr)}."
                    ),
                )
            )

    if budget is not None and budget.limit_inr is not None:
        limit_paise = budget.limit_inr * 100
        scope = budget.scope
        if scope is None:
            if cab_quote is not None and food_quote is None:
                scope = "cab"
            elif food_quote is not None and cab_quote is None:
                scope = "food"
            elif cab_quote is not None and food_quote is not None:
                scope = "total"

        if scope in {"cab", "food", "total"}:
            target_paise = (
                cab_paise
                if scope == "cab"
                else (food_paise if scope == "food" else total_paise)
            )
            passes = (
                target_paise < limit_paise
                if budget.operator == "lt"
                else target_paise <= limit_paise
            )
            if not passes:
                target_inr = target_paise // 100
                op_word = "under" if budget.operator == "lt" else "within"
                breaches.append(
                    PolicyBreach(
                        rule_id="U1",
                        category=scope,
                        cap_inr=budget.limit_inr,
                        actual_inr=target_inr,
                        excess_inr=max(0, target_inr - budget.limit_inr),
                        detail=(
                            f"{scope.capitalize()} total {_format_inr(target_inr)} is not "
                            f"{op_word} your {_format_inr(budget.limit_inr)} limit."
                        ),
                    )
                )

    food_breached = any(b.category in {"food", "total"} for b in breaches)
    if food_quote is not None and food_breached:
        combo = MENU_ITEMS["office_combo"]
        alt_food_paise = combo.unit_price_inr * food_quote.headcount * 100
        alt_total_paise = cab_paise + alt_food_paise
        fits_m1 = alt_food_paise <= caps.meal_inr * 100
        fits_m2 = alt_food_paise <= caps.per_head_inr * 100 * food_quote.headcount
        fits_user = True
        if budget is not None and budget.limit_inr is not None:
            limit_paise = budget.limit_inr * 100
            if budget.scope == "food" or (budget.scope is None and cab_quote is None):
                fits_user = (
                    alt_food_paise < limit_paise
                    if budget.operator == "lt"
                    else alt_food_paise <= limit_paise
                )
            elif budget.scope == "total" or (budget.scope is None and cab_quote is not None):
                fits_user = (
                    alt_total_paise < limit_paise
                    if budget.operator == "lt"
                    else alt_total_paise <= limit_paise
                )
        already_combo = food_quote.item_key == combo.item_key
        if fits_m1 and fits_m2 and fits_user and not already_combo:
            alt_total_inr = combo.unit_price_inr * food_quote.headcount
            alternative = AlternativeOffer(
                items_query=combo.display_name,
                headcount=food_quote.headcount,
                unit_price_inr=combo.unit_price_inr,
                total_inr=alt_total_inr,
                summary=f"{food_quote.headcount} × {combo.display_name}",
            )

    return breaches, alternative


logger = logging.getLogger(__name__)


def _compose_quote_summary(
    *,
    cab_quote: Optional[CabQuote],
    food_quote: Optional[FoodQuote],
    budget: Optional[BudgetConstraint],
    language: LanguageChoice,
) -> str:
    total_inr = (cab_quote.fare_inr if cab_quote else 0) + (
        food_quote.total_inr if food_quote else 0
    )

    if language == "hinglish":
        parts: list[str] = []
        if cab_quote is not None:
            route_hint = (
                f" ({cab_quote.distance_km:.1f} km, about {cab_quote.travel_mins} minutes at quote time)"
                if cab_quote.distance_km and cab_quote.travel_mins
                else ""
            )
            label = cab_quote.cab_type if cab_quote.provider in {"Uber", "Ola", "Rapido"} else "cab"
            parts.append(
                f"{cab_quote.pickup} se {cab_quote.drop} ki {label}{route_hint} {cab_quote.pickup_time} par {_format_inr(cab_quote.fare_inr)}"
            )
        if food_quote is not None:
            parts.append(f"{food_quote.summary} {_format_inr(food_quote.total_inr)}")
        body = ", aur ".join(parts)
        return f"{body}. Total {_format_inr(total_inr)}."

    parts = []
    if cab_quote is not None:
        route_hint = (
            f" ({cab_quote.distance_km:.1f} km, about {cab_quote.travel_mins} minutes at quote time)"
            if cab_quote.distance_km and cab_quote.travel_mins
            else ""
        )
        prefix = f"{cab_quote.cab_type} from" if cab_quote.provider in {"Uber", "Ola", "Rapido"} else "Cab"
        parts.append(
            f"{prefix} {cab_quote.pickup} to {cab_quote.drop}{route_hint} at {cab_quote.pickup_time} is {_format_inr(cab_quote.fare_inr)}"
        )
    if food_quote is not None:
        food_clause = (
            f"{food_quote.summary} ({_format_inr(food_quote.unit_price_inr)} per person) is "
            f"{_format_inr(food_quote.total_inr)}"
        )
        if budget and budget.limit_inr is not None and budget.scope == "food":
            op_label = "under" if budget.operator == "lt" else "within"
            food_clause += f" ({op_label} your {_format_inr(budget.limit_inr)} lunch budget)"
        parts.append(food_clause)
    if budget and budget.limit_inr is not None and budget.scope == "total":
        op_label = "under" if budget.operator == "lt" else "within"
        parts.append(f"combined budget {op_label} {_format_inr(budget.limit_inr)}")
    joined = " and ".join(parts)
    return f"{joined}. Total {_format_inr(total_inr)}."


def _compose_warning_message(
    *,
    food_quote: Optional[FoodQuote],
    breaches: list[PolicyBreach],
    alternative: Optional[AlternativeOffer],
    language: LanguageChoice,
) -> str:
    details = " ".join(b.detail for b in breaches)
    if alternative is not None:
        if language == "hinglish":
            return (
                f"{details} Iski jagah {_format_inr(alternative.total_inr)} ka "
                f"{alternative.summary} ({_format_inr(alternative.unit_price_inr)} per person) "
                "available hai. Kya main combo quote karun?"
            )
        return (
            f"{details} Would you like a quote for the {_format_inr(alternative.total_inr)} "
            f"{alternative.summary} ({_format_inr(alternative.unit_price_inr)} per person)?"
        )
    if language == "hinglish":
        return f"{details} Policy limit ke bahar hai, isliye main ise book nahi kar sakti."
    return f"{details} This quote exceeds policy limits and cannot be booked."


class SessionManager:
    """Thread-safe, async-locked coordinator session & policy state manager."""

    def __init__(self, settings: Settings, *, db: Optional[Any] = None) -> None:
        self.settings = settings
        self._db = db
        self._sessions_path: Path = Path(settings.sessions_path)
        self._ledger_path: Path = Path(settings.ledger_path)
        self._journal_lock = asyncio.Lock()
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._booking_workers: set[asyncio.Task[None]] = set()
        self._sessions: dict[str, SessionRecord] = self._load_sessions()
        self._conversations: dict[str, list[ConversationTurn]] = self._load_conversations()

    def _load_conversations(self) -> dict[str, list[ConversationTurn]]:
        if self._db is None:
            return {}
        raw_map = self._db.list_conversations_map_sync()
        return {
            sid: [ConversationTurn.model_validate(item) for item in rows]
            for sid, rows in raw_map.items()
        }

    async def record_conversation_turn(
        self,
        session_id: str,
        *,
        speaker: Literal["user", "agent"],
        channel: Literal["voice", "text", "system"] = "text",
        text: str,
        state: SessionState,
        quote_version: int = 0,
        latency_ms: Optional[int] = None,
    ) -> Optional[ConversationTurn]:
        """Persist one conversational turn to SQLite/Firestore and local snapshot history."""
        clean_text = (text or "").strip()
        if not session_id or not clean_text:
            return None
        if self._db is not None:
            row = await self._db.append_conversation_turn(
                session_id,
                speaker=speaker,
                channel=channel,
                text=clean_text,
                state=state,
                quote_version=quote_version,
                latency_ms=latency_ms,
            )
            if row is None:
                return None
            turn = ConversationTurn.model_validate(row)
        else:
            existing = self._conversations.get(session_id, [])
            now = datetime.now(
                ZoneInfo(self.settings.coordinator_profile.timezone)
            ).replace(microsecond=0).isoformat()
            turn = ConversationTurn(
                turn_id=f"turn-{uuid.uuid4().hex[:12]}",
                session_id=session_id,
                seq=len(existing) + 1,
                speaker=speaker,
                channel=channel,
                text=clean_text,
                state=state,
                quote_version=quote_version,
                latency_ms=latency_ms,
                created_at=now,
            )
        self._conversations.setdefault(session_id, []).append(turn)
        return turn

    async def _all_expenses(self) -> list[dict[str, Any]]:
        if self._db is not None:
            return await self._db.list_expenses()
        return await get_all_expenses(self._ledger_path)

    async def _log_expense_row(
        self,
        *,
        order_id: str,
        category: Literal["cab", "food"],
        vendor: str,
        amount_inr: int,
        gst_status: str,
        approved_by: str,
        timestamp: str,
    ) -> dict[str, Any]:
        if self._db is not None:
            row = {
                "timestamp": timestamp,
                "order_id": order_id.strip(),
                "category": category,
                "vendor": vendor.strip(),
                "amount_inr": amount_inr,
                "gst_status": gst_status.strip() or "GST Verified",
                "approved_by": approved_by.strip() or "Demo coordinator",
            }
            return await self._db.upsert_expense(row)
        return await log_expense(
            order_id=order_id,
            category=category,
            vendor=vendor,
            amount_inr=amount_inr,
            gst_status=gst_status,
            approved_by=approved_by,
            timestamp=timestamp,
            ledger_path=self._ledger_path,
        )

    async def close(self) -> None:
        """Await any active background booking workers before server shutdown."""
        workers = [task for task in self._booking_workers if not task.done()]
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        self._booking_workers.clear()

    def _load_sessions(self) -> dict[str, SessionRecord]:
        if self._db is not None:
            data = self._db.load_sessions_sync()
        else:
            path = self._sessions_path
            if not path.exists() and path.name == ".silky_sessions.json":
                path = path.with_name(".speakonce_sessions.json")
            if not path.exists():
                return {}
            raw = path.read_text(encoding="utf-8").strip()
            if not raw:
                return {}
            data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        records = {sid: SessionRecord.model_validate(payload) for sid, payload in data.items()}
        for record in records.values():
            record.readback_completed_version = None
            record.observed_audio_turns.clear()
        return records

    async def resume_interrupted(self) -> None:
        """Resume durable approvals and reconcile receipts from older demo journals."""
        for record in self._sessions.values():
            pending_ledger = self._has_unlogged_receipt(record)
            if record.state == "EXECUTING" and not record.approved_turn_id:
                await self._recover_legacy_checkout(record)
            elif record.approved_turn_id and (
                record.state == "EXECUTING" or (record.state == "PARTIAL" and pending_ledger)
            ):
                await self.confirm_session(
                    record.session_id, quote_version=record.quote_version,
                    approval_turn_id=record.approved_turn_id,
                )

    async def _recover_legacy_checkout(self, record: SessionRecord) -> None:
        # Old EXECUTING journals predate durable approval IDs. Restore attributable
        # ledger entries and request fresh consent before any further dispatch.
        rows = {row["order_id"]: row for row in await self._all_expenses()}
        other_ids = {
            rid for other in self._sessions.values() if other is not record
            for rid in other.committed_expense_ids
        }
        for category, quote, prefix in (("cab", record.cab_quote, "CAB"), ("food", record.food_quote, "FOD")):
            if quote is None:
                continue
            seed = f"{record.session_id}:v{record.quote_version}:{category}"
            short = int(hashlib.sha256(seed.encode()).hexdigest()[:6], 16) % 900 + 100
            receipt = f"{prefix}-{short}"
            row = rows.get(receipt)
            if row is None or receipt in other_ids or row["category"] != category:
                continue
            if isinstance(quote, CabQuote) and (quote.fare_inr, quote.provider) == (row["amount_inr"], row["vendor"]):
                quote.booking_id, quote.status = receipt, "BOOKED"
            elif isinstance(quote, FoodQuote) and (quote.total_inr, quote.seller) == (row["amount_inr"], row["vendor"]):
                quote.order_id, quote.status = receipt, "PLACED"
            else:
                continue
            if receipt not in record.committed_expense_ids:
                record.committed_expense_ids.append(receipt)

        cab = record.cab_quote
        food = record.food_quote
        pending_cab = cab if cab and not cab.booking_id else None
        pending_food = food if food and not food.order_id else None
        if pending_cab or pending_food:
            record.state = "PARTIAL" if record.committed_expense_ids else "AWAITING_CONFIRMATION"
            record.message = _compose_quote_summary(
                cab_quote=pending_cab, food_quote=pending_food,
                budget=record.draft_budget, language=record.language,
            )
        else:
            record.state = "COMPLETED"
            record.message = "Recovered the recorded sandbox receipts."
        await self._persist_sessions()

    @staticmethod
    def _has_unlogged_receipt(record: SessionRecord) -> bool:
        cab_id = record.cab_quote and record.cab_quote.booking_id
        food_id = record.food_quote and record.food_quote.order_id
        return any(rid and rid not in record.committed_expense_ids for rid in (cab_id, food_id))

    def _write_journal(self, payload: str) -> None:
        self._sessions_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._sessions_path.parent),
            prefix=f".{self._sessions_path.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, self._sessions_path)
        finally:
            Path(tmp_name).unlink(missing_ok=True)

    async def _persist_sessions(self) -> None:
        async with self._journal_lock:
            records = {sid: rec.model_dump(mode="json") for sid, rec in self._sessions.items()}
            if self._db is not None:
                save_db = asyncio.create_task(self._db.save_sessions(records))
                try:
                    await asyncio.shield(save_db)
                except asyncio.CancelledError:
                    await save_db
                    raise
                return
            payload = json.dumps(records, indent=2, ensure_ascii=False) + "\n"
            write = asyncio.create_task(asyncio.to_thread(self._write_journal, payload))
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                # Finish this replacement before releasing the journal lock to a newer write.
                await write
                raise

    def _lock_for(self, session_id: str) -> asyncio.Lock:
        if session_id not in self._session_locks:
            self._session_locks[session_id] = asyncio.Lock()
        return self._session_locks[session_id]

    def _get_record(self, session_id: str) -> SessionRecord:
        record = self._sessions.get(session_id)
        if record is None:
            raise SessionNotFoundError(f"Unknown session: {session_id}")
        return record

    async def create_session(
        self,
        *,
        session_id: Optional[str] = None,
        mode: Literal["live", "fallback"] = "fallback",
    ) -> SessionRecord:
        sid = session_id or f"sess-{uuid.uuid4().hex}"
        async with self._lock_for(sid):
            existing = self._sessions.get(sid)
            if existing is not None:
                existing.mode = mode
                await self._persist_sessions()
                return existing
            record = SessionRecord(session_id=sid, mode=mode)
            self._sessions[sid] = record
            await self._persist_sessions()
            return record

    async def set_mode(
        self, session_id: str, mode: Literal["live", "fallback"]
    ) -> None:
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            record.mode = mode
            await self._persist_sessions()

    def _tasks(self, record: SessionRecord) -> list[SnapshotTask]:
        tasks: list[SnapshotTask] = []
        caps = self.settings.budget_caps

        if record.cab_quote is not None:
            cab = record.cab_quote
            route_note = (
                f" · {cab.distance_km:.1f} km (~{cab.travel_mins} min drive at quote time)"
                if cab.distance_km and cab.travel_mins
                else ""
            )
            cab_metrics: dict[str, Any] = {
                "cap_inr": caps.cab_inr,
                "cap_pct": round((cab.fare_inr / caps.cab_inr) * 100),
                "within_policy": cab.fare_inr <= caps.cab_inr,
                "eta_mins": cab.eta_mins,
            }
            if cab.distance_km:
                cab_metrics["distance_km"] = cab.distance_km
                cab_metrics["cost_per_km_inr"] = round(cab.fare_inr / cab.distance_km, 1)
            if record.latency_ms is not None:
                cab_metrics["latency_ms"] = record.latency_ms
            if self.settings.coordinator_profile.office_name:
                cab_metrics["office_name"] = self.settings.coordinator_profile.office_name
            tasks.append(
                SnapshotTask(
                    category="cab",
                    vendor=cab.provider,
                    summary=(
                        f"{cab.cab_type} · {cab.pickup} "
                        f"to {cab.drop} · {cab.pickup_time}{route_note}"
                    ),
                    amount_inr=cab.fare_inr,
                    status=cab.status,
                    receipt_id=cab.booking_id,
                    action_url=cab.booking_url,
                    action_label=(
                        "Book in Uber"
                        if cab.booking_url and cab.provider == "Uber"
                        else ("Open in Uber" if cab.booking_url else None)
                    ),
                    options=cab.fare_options,
                    metrics=cab_metrics,
                )
            )

        if record.food_quote is not None:
            food = record.food_quote
            food_metrics: dict[str, Any] = {
                "unit_price_inr": food.unit_price_inr,
                "headcount": food.headcount,
                "gst_inr": food.gst_inr,
                "cap_inr": caps.meal_inr,
                "cap_pct": round((food.total_inr / caps.meal_inr) * 100),
                "per_head_cap_inr": caps.per_head_inr,
                "per_head_pct": round((food.unit_price_inr / caps.per_head_inr) * 100),
                "within_policy": (
                    food.total_inr <= caps.meal_inr
                    and food.unit_price_inr <= caps.per_head_inr
                ),
            }
            if record.latency_ms is not None:
                food_metrics["latency_ms"] = record.latency_ms
            if self.settings.coordinator_profile.office_name:
                food_metrics["office_name"] = self.settings.coordinator_profile.office_name
            tasks.append(
                SnapshotTask(
                    category="food",
                    vendor=food.seller,
                    summary=food.summary,
                    amount_inr=food.total_inr,
                    status=food.status,
                    receipt_id=food.order_id,
                    metrics=food_metrics,
                )
            )

        return tasks

    async def dashboard_orders(self) -> dict:
        """Join the shared receipt ledger to the journal for the coordinator dashboard."""
        ledger = await self._all_expenses()
        caps = self.settings.budget_caps
        orders: dict[str, dict[str, Any]] = {}
        for row in ledger:
            cap_inr = caps.cab_inr if row["category"] == "cab" else caps.meal_inr
            amt = int(row.get("amount_inr") or 0)
            orders[row["order_id"]] = {
                **row,
                "summary": "",
                "ledger_status": "Recorded",
                "metrics": {
                    "cap_inr": cap_inr,
                    "cap_pct": round((amt / cap_inr) * 100) if cap_inr else 0,
                    "within_policy": amt <= cap_inr,
                },
            }
        pending = []
        for record in self._sessions.values():
            tasks = self._tasks(record)
            conv_turns = [t.model_dump() for t in self._conversations.get(record.session_id, [])]
            for task in tasks:
                if task.receipt_id:
                    row = orders.setdefault(task.receipt_id, {
                        "order_id": task.receipt_id, "category": task.category,
                        "vendor": task.vendor, "amount_inr": task.amount_inr,
                        "timestamp": None, "gst_status": None, "approved_by": None,
                        "ledger_status": "Awaiting ledger",
                    })
                    row["session_id"] = record.session_id
                    row["turns"] = conv_turns
                    row["summary"] = task.summary
                    if task.metrics:
                        row["metrics"] = task.metrics
            if record.state not in {"IDLE", "COMPLETED", "CANCELLED"}:
                pending.append({
                    "session_id": record.session_id,
                    "state": record.state, "message": record.message,
                    "tasks": [task.model_dump() for task in tasks],
                    "quote_version": record.quote_version,
                    "turns": conv_turns,
                })
        return {
            "orders": sorted(orders.values(), key=lambda row: row["timestamp"] or "", reverse=True),
            "open_requests": list(reversed(pending)),
        }

    @staticmethod
    def _pending_quotes(record: SessionRecord) -> tuple[Optional[CabQuote], Optional[FoodQuote]]:
        cab = record.cab_quote
        food = record.food_quote
        return (cab if cab and not cab.booking_id else None, food if food and not food.order_id else None)

    def _readback_message(self, record: SessionRecord) -> Optional[str]:
        if record.state not in {"AWAITING_CONFIRMATION", "PARTIAL"}:
            return None
        cab, food = self._pending_quotes(record)
        if cab is None and food is None:
            return None
        summary = _compose_quote_summary(
            cab_quote=cab, food_quote=food, budget=record.draft_budget, language=record.language,
        )
        prompt = (
            "Book karne ke liye Confirm boliye."
            if record.language == "hinglish"
            else "Say Confirm to book."
        )
        return f"{summary} {prompt}"

    async def build_snapshot(self, session_id: str) -> Snapshot:
        record = self._get_record(session_id)
        tasks = self._tasks(record)
        total_inr = sum(task.amount_inr for task in tasks)

        all_expenses = await self._all_expenses()
        committed_set = set(record.committed_expense_ids)
        session_expenses = [
            row for row in all_expenses if row["order_id"] in committed_set
        ]

        return Snapshot(
            session_id=record.session_id,
            quote_version=record.quote_version,
            state=record.state,
            message=record.message,
            readback_message=self._readback_message(record),
            informational_reply=record.informational_reply,
            total_inr=total_inr,
            tasks=tasks,
            expenses=session_expenses,
            latency_ms=record.latency_ms,
            language=record.language,
            readback_armed=(
                record.state in {"AWAITING_CONFIRMATION", "PARTIAL"}
                and record.readback_completed_version == record.quote_version
            ),
            retry_approval_turn_id=record.approved_turn_id if record.state == "PARTIAL" else None,
            coordinator_decision=record.coordinator_decision,
            clarification_field=record.clarification_field,
            alternative=record.alternative,
            policy_breaches=record.policy_breaches,
            sheet_sync_error=record.sheet_sync_error,
            mode=record.mode,
            turns=list(self._conversations.get(session_id, [])),
        )

    async def get_snapshot(self, session_id: str) -> Snapshot:
        async with self._lock_for(session_id):
            self._get_record(session_id)
            return await self.build_snapshot(session_id)

    async def get_llm_context(
        self, session_id: str, *, max_turns: int = 10
    ) -> dict[str, Any]:
        """Return recent conversation turns and active draft state for LLM prompts."""
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            turns = [
                {
                    "speaker": t.speaker,
                    "channel": t.channel,
                    "text": t.text,
                    "state": t.state,
                }
                for t in self._conversations.get(session_id, [])[-max_turns:]
            ]
            return {
                "state": record.state,
                "language": record.language,
                "clarification_field": record.clarification_field,
                "draft_office_hint": record.draft_office_hint,
                "draft_cab": (
                    record.draft_cab.model_dump(mode="json", exclude_none=True)
                    if record.draft_cab
                    else None
                ),
                "draft_food": (
                    record.draft_food.model_dump(mode="json", exclude_none=True)
                    if record.draft_food
                    else None
                ),
                "draft_budget": (
                    record.draft_budget.model_dump(mode="json", exclude_none=True)
                    if record.draft_budget
                    else None
                ),
                "alternative": (
                    record.alternative.model_dump(mode="json")
                    if record.alternative
                    else None
                ),
                "turns": turns,
            }

    async def mark_readback_finished(
        self, session_id: str, quote_version: int
    ) -> Snapshot:
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            if record.quote_version != quote_version or record.state not in {
                "AWAITING_CONFIRMATION",
                "PARTIAL",
            }:
                raise ApprovalConflictError(
                    f"Cannot arm readback for version {quote_version} in state {record.state}."
                )
            if not self._readback_message(record):
                raise ApprovalConflictError("There are no pending prices to read back.")
            if record.readback_completed_version != quote_version:
                record._armed_at = time.monotonic()
            record.readback_completed_version = quote_version
            await self._persist_sessions()
            return await self.build_snapshot(session_id)

    async def disarm_readback(self, session_id: str, *, quote_version: Optional[int] = None) -> Snapshot:
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            if quote_version is not None and (
                record.quote_version != quote_version or record.state not in {"AWAITING_CONFIRMATION", "PARTIAL"}
            ):
                raise ApprovalConflictError("The quote changed before playback could start.")
            record.readback_completed_version = None
            record.observed_audio_turns.clear()
            await self._persist_sessions()
            return await self.build_snapshot(session_id)

    async def reply_conversationally(
        self,
        session_id: str,
        *,
        message: str,
        language: LanguageChoice = "en",
        preserve_readback: bool = False,
    ) -> Snapshot:
        """Update session prompt for greetings or small talk without dropping draft state."""
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            if record.state in {"COMPLETED", "EXECUTING"}:
                return await self.build_snapshot(session_id)
            if record.coordinator_decision and record.coordinator_decision.action == "reject":
                return await self.build_snapshot(session_id)
            if record.state == "CANCELLED" and record.off_topic_count >= 2:
                return await self.build_snapshot(session_id)
            record.language = language
            if record.cab_quote is None and record.food_quote is None:
                if record.state == "IDLE":
                    record.state = "NEEDS_CLARIFICATION"
                    record.clarification_field = None
            elif not preserve_readback:
                record._armed_at = None
                record.readback_completed_version = None
            record.message = message
            record.informational_reply = True
            await self._persist_sessions()
            return await self.build_snapshot(session_id)

    async def is_off_topic_closed(self, session_id: str) -> bool:
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            return record.state == "CANCELLED" and record.off_topic_count >= 2

    async def handle_off_topic(
        self, session_id: str, *, language: LanguageChoice = "en"
    ) -> Snapshot:
        """Give a single warning on off-topic/nonsense input, then close the conversation."""
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            if record.coordinator_decision and record.coordinator_decision.action == "reject":
                return await self.build_snapshot(session_id)
            if record.state in {"COMPLETED", "EXECUTING"}:
                return await self.build_snapshot(session_id)
            if record.state == "CANCELLED" and record.off_topic_count >= 2:
                return await self.build_snapshot(session_id)

            record.language = language
            record.off_topic_count += 1
            record.informational_reply = True
            if record.off_topic_count == 1:
                if record.cab_quote is None and record.food_quote is None:
                    record.state = "NEEDS_CLARIFICATION"
                    record.clarification_field = None
                else:
                    record._armed_at = None
                    record.readback_completed_version = None
                record.message = (
                    "Main sirf corporate cab rides, team meals aur office spend policy mein madad kar sakti hoon. Kripya topic par rahein — bataiye kaunsi cab ya team meal arrange karni hai?"
                    if language == "hinglish"
                    else "I can only help with corporate rides, team meals, and office spend policy. Please stick to a cab or meal request so I can assist you."
                )
            else:
                record.readback_completed_version = None
                record._armed_at = None
                record.observed_audio_turns.clear()
                record.approved_turn_id = None
                record.approved_version = None
                record.state = "CANCELLED"
                record.message = (
                    "Maaf kijiye, main yeh conversation continue nahi kar sakti. Jab aapko corporate rides ya team meals mein madad chahiye ho tab wapas aayein."
                    if language == "hinglish"
                    else "Sorry, I can't continue this conversation. Come back when you need help with corporate rides, team meals, or spend policy."
                )
            await self._persist_sessions()
            return await self.build_snapshot(session_id)

    async def cancel_session(
        self, session_id: str, *, message: Optional[str] = None,
        coordinator_decision: Optional[CoordinatorDecision] = None,
    ) -> Snapshot:
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            if coordinator_decision is not None:
                self._require_pending_review(record, coordinator_decision.quote_version)
            elif record.coordinator_decision and record.coordinator_decision.action == "reject":
                return await self.build_snapshot(session_id)
            if record.state == "CANCELLED" and record.off_topic_count >= 2:
                return await self.build_snapshot(session_id)
            if record.state in {"COMPLETED", "EXECUTING"}:
                raise ApprovalConflictError("A completed or executing checkout cannot be cancelled.")
            if self._has_unlogged_receipt(record):
                raise ApprovalConflictError("Finish recording the approved receipts before cancelling.")
            record.readback_completed_version = None
            record.approved_turn_id = None
            record.approved_version = None
            record.state = "CANCELLED"
            if coordinator_decision is not None:
                record.coordinator_decision = coordinator_decision
                record._armed_at = None
                record.observed_audio_turns.clear()
            record.message = message or (
                "Booking cancel kar di gayi hai. Koi kharch record nahi hua."
                if record.language == "hinglish"
                else "Request cancelled. No booking or expense was recorded."
            )
            if record.committed_expense_ids:
                record.message = "Pending purchases cancelled. Previously confirmed receipts are saved."
            await self._persist_sessions()
            return await self.build_snapshot(session_id)

    @staticmethod
    def _require_pending_review(record: SessionRecord, quote_version: int) -> None:
        if record.state != "AWAITING_CONFIRMATION" or record.quote_version != quote_version:
            raise ApprovalConflictError("The request has changed or already been decided. Refresh the dashboard.")

    async def review_request(
        self, session_id: str, *, quote_version: int,
        action: Literal["approve", "reject"], reason: Optional[str] = None,
    ) -> Snapshot:
        """Apply an authenticated coordinator's decision to the displayed quote version."""
        profile = self.settings.coordinator_profile
        decision = CoordinatorDecision(
            action=action, quote_version=quote_version, coordinator=profile.approver_name,
            decided_at=_now_ist(profile.timezone), reason=reason,
        )
        if action == "approve":
            return await self.start_confirm_session(
                session_id, quote_version=quote_version,
                approval_turn_id=f"dashboard-{uuid.uuid4().hex}",
                coordinator_decision=decision,
            )
        message = "The coordinator rejected this request."
        if reason:
            message += " Reason: " + reason
        return await self.cancel_session(
            session_id, message=message, coordinator_decision=decision,
        )

    async def begin_wav_capture(self, session_id: str) -> str:
        """Issue a single-use capture ID when the client starts recording a WAV."""
        started_at = time.monotonic()
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            capture_id = uuid.uuid4().hex
            record._wav_capture = (capture_id, started_at)
            return capture_id

    async def consume_wav_capture(self, session_id: str, capture_id: str) -> float:
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            capture = record._wav_capture
            if capture is None or capture[0] != capture_id:
                raise ApprovalConflictError("Unknown or expired audio capture.")
            record._wav_capture = None
            return capture[1]

    async def register_audio_turn(
        self, session_id: str, transcript: str, *, started_at: Optional[float], turn_id: Optional[str] = None
    ) -> ObservedAudioTurn:
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            tid = turn_id or f"turn-{uuid.uuid4().hex[:10]}"
            armed_at_start = (
                started_at is not None
                and record._armed_at is not None
                and started_at >= record._armed_at
                and record.state in {"AWAITING_CONFIRMATION", "PARTIAL"}
                and record.readback_completed_version == record.quote_version
            )
            turn = ObservedAudioTurn(
                turn_id=tid,
                transcript=transcript,
                quote_version=record.quote_version,
                arrived_after_readback=armed_at_start,
                created_at=_now_ist(self.settings.coordinator_profile.timezone),
            )
            record.observed_audio_turns[tid] = turn
            await self._persist_sessions()
            return turn

    async def process_quote_request(
        self,
        session_id: str,
        request: QuoteRequestInput,
        *,
        quote_delay_seconds: float = 0.3,
    ) -> Snapshot:
        """Apply new details or edits, validate missing fields, quote in parallel, and check policy."""
        started = time.perf_counter()
        async with self._lock_for(session_id):
            record = self._get_record(session_id)

            cab_booked = bool(record.cab_quote and record.cab_quote.booking_id)
            food_placed = bool(record.food_quote and record.food_quote.order_id)
            if record.coordinator_decision and record.coordinator_decision.action == "reject":
                raise ApprovalConflictError("The coordinator rejected this request. Start a new request.")
            if record.state == "CANCELLED" and record.off_topic_count >= 2:
                return await self.build_snapshot(session_id)
            if record.state in {"COMPLETED", "EXECUTING"}:
                raise ApprovalConflictError(f"Cannot edit a {record.state.lower()} checkout.")
            if self._has_unlogged_receipt(record):
                raise ApprovalConflictError("Finish recording the approved receipts before editing.")
            if (request.only_category == "cab" and cab_booked) or (
                request.only_category == "food" and food_placed
            ):
                raise ApprovalConflictError("This item is already booked.")
            for completed, proposed, original in (
                (cab_booked, request.cab, record.draft_cab),
                (food_placed, request.food, record.draft_food),
            ):
                if completed and proposed:
                    fields = proposed.model_dump(exclude_unset=True, exclude_none=True)
                    if any(getattr(original, key, None) != val for key, val in fields.items()):
                        raise ApprovalConflictError("A completed purchase cannot be edited.")

            # Every new quote/edit disarms any prior consent and starts a new quote version.
            record._armed_at = None
            record.readback_completed_version = None
            record.approved_turn_id = None
            record.approved_version = None
            record.coordinator_decision = None
            record.informational_reply = False
            record.quote_version += 1
            record.clarification_field = None

            if request.language:
                record.language = request.language

            if any(
                x is not None
                for x in (request.cab, request.food, request.budget, request.office_address)
            ) or request.accept_alternative or request.only_category:
                record.off_topic_count = 0

            if request.only_category == "food" and not cab_booked:
                record.draft_cab = None
                record.cab_quote = None
                if record.draft_budget and record.draft_budget.scope == "cab":
                    record.draft_budget = None
            if request.only_category == "cab" and not food_placed:
                record.draft_food = None
                record.food_quote = None
                if record.draft_budget and record.draft_budget.scope == "food":
                    record.draft_budget = None

            if request.office_address and not any((request.cab, request.food, request.budget)):
                if not cab_booked:
                    record.cab_quote = None
                if not food_placed:
                    record.food_quote = None
                record.alternative = None
                record.policy_breaches = []
                record.state = "NEEDS_CLARIFICATION"
                record.clarification_field = "office_address"
                record.message = office_setup_message(record.language)
                await self._persist_sessions()
                return await self.build_snapshot(session_id)

            if request.accept_alternative and record.alternative is not None:
                if record.draft_food is None:
                    record.draft_food = FoodRequestSpec(
                        items_query=record.alternative.items_query,
                        headcount=record.alternative.headcount,
                    )
                else:
                    record.draft_food.items_query = record.alternative.items_query
                    record.draft_food.headcount = record.alternative.headcount
                    record.draft_food.addons = []

            if request.cab is not None and not cab_booked:
                if record.draft_cab is None:
                    record.draft_cab = request.cab.model_copy()
                else:
                    for field_name in (
                        "pickup",
                        "drop",
                        "pickup_time",
                        "cab_type",
                        "provider",
                        "passenger_name",
                    ):
                        val = getattr(request.cab, field_name)
                        if val is not None and (
                            field_name not in {"cab_type", "passenger_name"}
                            or val != CabRequestSpec.model_fields[field_name].default
                        ):
                            setattr(record.draft_cab, field_name, val)

            if request.food is not None and not food_placed:
                if record.draft_food is None:
                    record.draft_food = request.food.model_copy()
                else:
                    for field_name in (
                        "items_query",
                        "headcount",
                        "dietary",
                        "delivery_location",
                    ):
                        val = getattr(request.food, field_name)
                        if val is not None and (
                            field_name != "dietary"
                            or val != FoodRequestSpec.model_fields["dietary"].default
                        ):
                            setattr(record.draft_food, field_name, val)
                    if request.food.addons or request.food.remove_addons:
                        remove_keys = {
                            resolve_menu_item(rem, record.draft_food.dietary)[0].item_key
                            for rem in request.food.remove_addons
                            if rem and rem.strip()
                        }
                        merged: list[str] = []
                        seen_addon_keys: set[str] = set()
                        main_key = resolve_menu_item(
                            record.draft_food.items_query or "Veg Executive Thali",
                            record.draft_food.dietary,
                        )[0].item_key
                        for raw_a in [*record.draft_food.addons, *request.food.addons]:
                            if not raw_a or not raw_a.strip():
                                continue
                            item_obj, label = resolve_menu_item(raw_a, record.draft_food.dietary)
                            if (
                                item_obj.item_key in remove_keys
                                or item_obj.item_key == main_key
                                or item_obj.item_key in seen_addon_keys
                            ):
                                continue
                            seen_addon_keys.add(item_obj.item_key)
                            merged.append(label)
                        record.draft_food.addons = merged

            if request.budget is not None and request.budget.limit_inr is not None:
                record.draft_budget = request.budget.model_copy()
            elif request.budget is not None and request.budget.scope is not None:
                if record.draft_budget is None:
                    record.draft_budget = request.budget.model_copy()
                else:
                    record.draft_budget.scope = request.budget.scope

            profile = self.settings.coordinator_profile
            cab_spec = record.draft_cab
            food_spec = record.draft_food
            budget_spec = record.draft_budget

            if cab_spec is None and food_spec is None:
                record.cab_quote = None
                record.food_quote = None
                record.alternative = None
                record.policy_breaches = []
                record.state = "NEEDS_CLARIFICATION"
                record.message = (
                    "Zaroor! Batayein aapko cab chahiye, team meal, ya dono?"
                    if record.language == "hinglish"
                    else "I'd be happy to help — would you like to arrange a cab, a team meal, or both?"
                )
                record.latency_ms = round((time.perf_counter() - started) * 1000)
                await self._persist_sessions()
                return await self.build_snapshot(session_id)

            # Check invalid / missing fields one question at a time without side effects.
            clarification = self._check_missing_or_invalid(
                cab_spec=cab_spec,
                food_spec=food_spec,
                budget_spec=budget_spec,
                default_pickup=profile.office_location,
                default_delivery=profile.default_delivery_location,
                need_office_address=(
                    self.settings.use_database and not (profile.office_configured and profile.contact_phone)
                ),
                language=record.language,
            )
            if clarification is not None:
                if not cab_booked:
                    record.cab_quote = None
                if not food_placed:
                    record.food_quote = None
                record.alternative = None
                record.policy_breaches = []
                record.state = "NEEDS_CLARIFICATION"
                record.clarification_field, record.message = clarification
                record.latency_ms = round((time.perf_counter() - started) * 1000)
                await self._persist_sessions()
                return await self.build_snapshot(session_id)

            # Fill visible office profile defaults before quoting.
            coros: list[Any] = []
            kinds: list[str] = []
            if cab_spec is not None and not cab_booked:
                if not cab_spec.pickup or cab_spec.pickup.strip().lower() in {
                    "office",
                    "our office",
                    "the office",
                }:
                    cab_spec.pickup = profile.office_location
                if cab_spec.drop and cab_spec.drop.strip().lower() in {
                    "office",
                    "our office",
                    "the office",
                }:
                    cab_spec.drop = profile.office_location
                if cab_spec.pickup_time:
                    cab_spec.pickup_time = format_spoken_time(cab_spec.pickup_time)

                async def _quote_cab() -> dict[str, Any]:
                    route = None
                    if self.settings.live_routes_enabled:
                        route = await fetch_live_route(
                            cab_spec.pickup or profile.office_location,
                            cab_spec.drop or "",
                            self.settings,
                        )
                    preferred_provider = cab_spec.provider
                    if not preferred_provider and self._db is not None:
                        mem = await asyncio.to_thread(
                            self._db.get_memory_sync, "preferred_cab_provider"
                        )
                        if mem and float(mem.get("reward_score", 0)) >= 0.75:
                            preferred_provider = str(mem["value"])
                    return await get_cab_quote(
                        pickup=cab_spec.pickup,
                        drop=cab_spec.drop or "",
                        pickup_time=cab_spec.pickup_time or "",
                        cab_type=cab_spec.cab_type,
                        passenger_name=cab_spec.passenger_name,
                        provider=preferred_provider,
                        quote_id=f"CAB-Q{record.quote_version:02d}",
                        delay_seconds=0 if route is not None else quote_delay_seconds,
                        route=route,
                    )

                coros.append(_quote_cab())
                kinds.append("cab")
            elif cab_spec is None:
                record.cab_quote = None

            if food_spec is not None and not food_placed:
                if not food_spec.delivery_location or food_spec.delivery_location.strip().lower() in {
                    "office",
                    "our office",
                    "the office",
                }:
                    food_spec.delivery_location = profile.default_delivery_location
                coros.append(
                    get_food_quote(
                        items_query=food_spec.items_query or "Veg Executive Thali",
                        headcount=int(food_spec.headcount or 0),
                        dietary=food_spec.dietary,
                        delivery_location=food_spec.delivery_location,
                        addons=food_spec.addons,
                        quote_id=f"ONDC-Q{record.quote_version:02d}",
                        delay_seconds=quote_delay_seconds,
                    )
                )
                kinds.append("food")
            elif food_spec is None:
                record.food_quote = None

            results = await asyncio.gather(*coros)
            for kind, res in zip(kinds, results):
                if kind == "cab":
                    record.cab_quote = CabQuote.model_validate(res)
                else:
                    record.food_quote = FoodQuote.model_validate(res)

            breaches, alternative = evaluate_policy(
                cab_quote=record.cab_quote,
                food_quote=record.food_quote,
                budget=budget_spec,
                caps=self.settings.budget_caps,
            )
            record.policy_breaches = breaches
            record.alternative = alternative

            if breaches:
                record.state = "POLICY_WARNING"
                record.message = _compose_warning_message(
                    food_quote=record.food_quote,
                    breaches=breaches,
                    alternative=alternative,
                    language=record.language,
                )
            else:
                record.state = "AWAITING_CONFIRMATION"
                record.message = _compose_quote_summary(
                    cab_quote=None if cab_booked else record.cab_quote,
                    food_quote=None if food_placed else record.food_quote,
                    budget=budget_spec,
                    language=record.language,
                )

            if cab_booked or food_placed:
                settled = "Cab already booked" if cab_booked else "Meal already placed"
                paid = record.cab_quote.fare_inr if cab_booked else record.food_quote.total_inr
                record.message = f"{settled} at {_format_inr(paid)}. {record.message}"

            record.latency_ms = round((time.perf_counter() - started) * 1000)
            await self._persist_sessions()
            return await self.build_snapshot(session_id)

    def _check_missing_or_invalid(
        self,
        *,
        cab_spec: Optional[CabRequestSpec],
        food_spec: Optional[FoodRequestSpec],
        budget_spec: Optional[BudgetConstraint],
        default_pickup: str,
        default_delivery: str,
        need_office_address: bool = False,
        language: LanguageChoice,
    ) -> Optional[tuple[str, str]]:
        if need_office_address:
            office_tokens = {"office", "our office", "the office"}
            cab_uses_office = cab_spec is not None and (
                not cab_spec.pickup
                or cab_spec.pickup.strip().lower() in office_tokens
                or (cab_spec.drop is not None and cab_spec.drop.strip().lower() in office_tokens)
            )
            food_uses_office = food_spec is not None and (
                not food_spec.delivery_location
                or food_spec.delivery_location.strip().lower() in office_tokens
            )
            if cab_uses_office or food_uses_office:
                return "office_address", office_setup_message(language)

        if cab_spec is not None:
            if not (cab_spec.drop and cab_spec.drop.strip()):
                return "drop", (
                    "Cab kis destination ke liye book karni hai?"
                    if language == "hinglish"
                    else "Where should the cab drop off?"
                )
            if not (cab_spec.pickup_time and cab_spec.pickup_time.strip()):
                return "pickup_time", (
                    "Cab kis time ke liye chahiye?"
                    if language == "hinglish"
                    else "What pickup time do you need for the cab?"
                )
            if not (cab_spec.pickup or default_pickup):
                return "pickup", "Where should the cab pick up from?"

        if food_spec is not None:
            if food_spec.headcount is None:
                return "headcount", (
                    "Khana kitne logon ke liye order karna hai?"
                    if language == "hinglish"
                    else "How many people is the food order for?"
                )
            if food_spec.headcount <= 0:
                return "headcount", (
                    "Headcount zero se zyada hona chahiye. Kitne logon ke liye order karun?"
                    if language == "hinglish"
                    else "Headcount must be a positive number. How many people is the meal for?"
                )
            if not (food_spec.delivery_location or default_delivery):
                return "delivery_location", "Where should the meal be delivered?"

        if budget_spec is not None and budget_spec.limit_inr is not None:
            if budget_spec.limit_inr <= 0:
                return "limit_inr", "Budget limit must be a positive amount in rupees."
            if budget_spec.scope == "unclear" and cab_spec is not None and food_spec is not None:
                return "budget_scope", (
                    f"Kya {_format_inr(budget_spec.limit_inr)} ki limit sirf lunch ke liye hai ya cab aur lunch dono ke liye?"
                    if language == "hinglish"
                    else f"Does the {_format_inr(budget_spec.limit_inr)} limit apply to lunch only, or to both the cab and lunch?"
                )
        return None

    async def _authorize_confirmation_locked(
        self,
        record: SessionRecord,
        *,
        quote_version: int,
        approval_turn_id: str,
        coordinator_decision: Optional[CoordinatorDecision] = None,
    ) -> bool:
        """Validate spoken approval and current policy. Return True if no dispatch is needed."""
        if (
            record.state == "COMPLETED"
            and record.approved_version == quote_version
            and record.approved_turn_id == approval_turn_id
        ):
            return True

        if record.quote_version != quote_version:
            raise ApprovalConflictError(
                f"Stale quote_version {quote_version}; current version is {record.quote_version}."
            )
        retrying_approved = (
            record.state in {"EXECUTING", "PARTIAL"}
            and record.approved_version == quote_version
            and record.approved_turn_id == approval_turn_id
        )
        if coordinator_decision is not None:
            self._require_pending_review(record, quote_version)
        elif not retrying_approved:
            if record.state not in {"AWAITING_CONFIRMATION", "PARTIAL"}:
                raise ApprovalConflictError(
                    f"Session cannot be confirmed from state {record.state}."
                )
            if record.readback_completed_version != quote_version:
                raise ApprovalConflictError(
                    "Readback playback has not finished for the current quote version."
                )

            turn = record.observed_audio_turns.get(approval_turn_id)
            if turn is None:
                raise ApprovalConflictError(
                    "approval_turn_id does not match any server-observed user audio turn."
                )
            if not turn.arrived_after_readback or turn.quote_version != quote_version:
                raise ApprovalConflictError(
                    "Audio turn did not arrive after completed readback for this quote version."
                )
            if classify_approval_utterance(turn.transcript) != "approve":
                raise ApprovalConflictError(
                    f"Audio turn '{turn.transcript}' is not an explicit approval."
                )
        if record.cab_quote is None and record.food_quote is None:
            raise ApprovalConflictError("No quotes exist to confirm.")

        cab, food = self._pending_quotes(record)
        breaches, alternative = evaluate_policy(
            cab_quote=cab, food_quote=food, budget=None, caps=self.settings.budget_caps,
        )
        if breaches and not self._has_unlogged_receipt(record):
            record.quote_version += 1
            record.readback_completed_version = None
            record._armed_at = None
            record.observed_audio_turns.clear()
            record.approved_turn_id = None
            record.approved_version = None
            record.policy_breaches = breaches
            record.alternative = alternative
            record.state = "POLICY_WARNING"
            record.message = _compose_warning_message(
                food_quote=food, breaches=breaches, alternative=alternative, language=record.language,
            )
            await self._persist_sessions()
            return True

        if coordinator_decision is not None:
            record.coordinator_decision = coordinator_decision
        record.approved_turn_id = approval_turn_id
        record.approved_version = quote_version
        record.state = "EXECUTING"
        record.message = (
            "Approved! Aapka order place kar rahi hoon."
            if record.language == "hinglish"
            else "Approved! Placing your order now."
        )
        if coordinator_decision is not None:
            record.message = "The coordinator approved this request. Silky is placing the order."
        await self._persist_sessions()
        return False

    async def _execute_booking_locked(
        self,
        record: SessionRecord,
        session_id: str,
        *,
        quote_version: int,
        started: float,
        commit_delay_seconds: float = 0.4,
        simulate_food_failure: bool = False,
    ) -> Snapshot:
        """Dispatch idempotent vendor orders, write local ledger, mirror to Sheet, and persist."""
        # Vendor keys survive a crash between dispatch and journaling the receipt.
        cab, food = self._pending_quotes(record)
        breaches, alternative = evaluate_policy(
            cab_quote=cab, food_quote=food, budget=None, caps=self.settings.budget_caps,
        )
        calls = {}
        if cab and not breaches:
            calls["cab"] = book_cab(
                record.cab_quote, f"{session_id}:v{quote_version}:cab",
                delay_seconds=commit_delay_seconds,
            )
        if food and not breaches:
            calls["food"] = place_food_order(
                record.food_quote, f"{session_id}:v{quote_version}:food",
                delay_seconds=commit_delay_seconds, simulate_failure=simulate_food_failure,
            )
        errors = []
        outcomes = await asyncio.gather(*calls.values(), return_exceptions=True)
        for kind, outcome in zip(calls, outcomes):
            if isinstance(outcome, asyncio.CancelledError):
                raise outcome
            if isinstance(outcome, Exception):
                errors.append(f"{kind}: {outcome}")
            elif kind == "cab":
                record.cab_quote = CabQuote.model_validate(outcome)
            else:
                record.food_quote = FoodQuote.model_validate(outcome)
        await self._persist_sessions()

        receipts = []
        if record.cab_quote and record.cab_quote.booking_id:
            cab = record.cab_quote
            receipts.append((cab.booking_id, "cab", cab.provider, cab.fare_inr))
        if record.food_quote and record.food_quote.order_id:
            food = record.food_quote
            receipts.append((food.order_id, "food", food.seller, food.total_inr))

        newly_logged_rows = []
        for receipt_id, category, vendor, amount in receipts:
            if receipt_id in record.committed_expense_ids:
                continue
            try:
                row = await self._log_expense_row(
                    order_id=receipt_id, category=category, vendor=vendor, amount_inr=amount,
                    gst_status="GST Verified", approved_by=(
                        record.coordinator_decision.coordinator
                        if record.coordinator_decision else self.settings.coordinator_profile.approver_name
                    ),
                    timestamp=_now_ist(self.settings.coordinator_profile.timezone),
                )
            except (OSError, ValueError, sqlite3.Error) as exc:
                errors.append(f"{category} ledger: {exc}")
                continue
            record.committed_expense_ids.append(receipt_id)
            newly_logged_rows.append(row)
            await self._persist_sessions()

        if self.settings.sheet_id and newly_logged_rows:
            record.sheet_sync_error = await mirror_expenses_to_sheet(
                newly_logged_rows,
                self.settings.sheet_id,
                self.settings.google_application_credentials,
                service_account_email=self.settings.sheets_service_account_email,
            )
        else:
            record.sheet_sync_error = None

        if breaches and not errors:
            record.quote_version += 1
            record.approved_version = None
            record.approved_turn_id = None
            record.readback_completed_version = None
            record.policy_breaches = breaches
            record.alternative = alternative
            record.state = "POLICY_WARNING"
            record.message = _compose_warning_message(
                food_quote=food, breaches=breaches, alternative=alternative, language=record.language,
            )
        elif errors:
            record.state = "PARTIAL"
            record.message = (
                "Partial completion: "
                + "; ".join(errors)
                + ". Succeeded receipts are saved; retry to finish the remaining item."
            )
        else:
            record.state = "COMPLETED"
            if record.cab_quote and record.food_quote:
                record.message = (
                    "Cab book aur khane ka order place ho gaya. Dono expenses record ho gaye."
                    if record.language == "hinglish"
                    else "Cab booked and meal placed. Two expenses recorded."
                )
            elif record.cab_quote:
                short_id = record.cab_quote.booking_id[:12]
                record.message = (
                    f"Cab book ho gayi hai ({short_id}). Ek expense record ho gaya."
                    if record.language == "hinglish"
                    else f"Cab booked ({short_id}). One expense recorded."
                )
            else:
                assert record.food_quote is not None
                short_id = record.food_quote.order_id[:12]
                record.message = (
                    f"Khane ka order place ho gaya hai ({short_id}). Ek expense record ho gaya."
                    if record.language == "hinglish"
                    else f"Meal placed ({short_id}). One expense recorded."
                )

        record.latency_ms = round((time.perf_counter() - started) * 1000)
        await self._persist_sessions()

        if not errors and self._db is not None:
            prof = self.settings.coordinator_profile
            if prof.office_configured:
                used_office = (
                    (record.cab_quote and record.cab_quote.pickup == prof.office_location)
                    or (record.cab_quote and record.cab_quote.drop == prof.office_location)
                    or (
                        record.food_quote
                        and record.food_quote.delivery_location == prof.default_delivery_location
                    )
                )
                if used_office:
                    await self._db.reinforce_memory(
                        "office_address",
                        "office",
                        prof.office_location,
                        reward_delta=0.25,
                        source="confirmed_booking",
                    )
            if record.cab_quote and record.cab_quote.provider in {"Uber", "Ola", "Rapido"}:
                await self._db.reinforce_memory(
                    "preferred_cab_provider",
                    "preference",
                    record.cab_quote.provider,
                    reward_delta=0.3,
                    source="confirmed_booking",
                )
            if record.food_quote:
                await self._db.reinforce_memory(
                    "preferred_meal_dietary",
                    "preference",
                    record.food_quote.dietary,
                    reward_delta=0.25,
                    source="confirmed_booking",
                )
                await self._db.reinforce_memory(
                    "preferred_meal_item",
                    "preference",
                    record.food_quote.item_key,
                    reward_delta=0.25,
                    source="confirmed_booking",
                )

        existing_turns = self._conversations.get(session_id, [])
        if (
            not existing_turns
            or existing_turns[-1].speaker != "agent"
            or existing_turns[-1].text != record.message
            or existing_turns[-1].quote_version != record.quote_version
        ):
            await self.record_conversation_turn(
                session_id,
                speaker="agent",
                channel="voice",
                text=record.message,
                state=record.state,
                quote_version=record.quote_version,
                latency_ms=record.latency_ms,
            )

        return await self.build_snapshot(session_id)

    async def start_confirm_session(
        self,
        session_id: str,
        *,
        quote_version: int,
        approval_turn_id: str,
        on_complete: Optional[Callable[[Snapshot], Coroutine[Any, Any, None]]] = None,
        coordinator_decision: Optional[CoordinatorDecision] = None,
        commit_delay_seconds: float = 0.4,
    ) -> Snapshot:
        """Authorize the quote and place orders in a background worker."""
        started = time.perf_counter()
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            already_completed = await self._authorize_confirmation_locked(
                record, quote_version=quote_version, approval_turn_id=approval_turn_id,
                coordinator_decision=coordinator_decision,
            )
            snapshot = await self.build_snapshot(session_id)
            if already_completed:
                return snapshot

        async def _worker() -> None:
            try:
                async with self._lock_for(session_id):
                    rec = self._get_record(session_id)
                    if (
                        rec.state != "EXECUTING" or rec.approved_version != quote_version
                        or rec.approved_turn_id != approval_turn_id
                    ):
                        return
                    final_snap = await self._execute_booking_locked(
                        rec,
                        session_id,
                        quote_version=quote_version,
                        started=started,
                        commit_delay_seconds=commit_delay_seconds,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning("Background booking worker failed (%s)", type(exc).__name__)
                async with self._lock_for(session_id):
                    rec = self._get_record(session_id)
                    if rec.state != "EXECUTING" or rec.quote_version != quote_version:
                        return
                    rec.state = "PARTIAL"
                    rec.message = "The booking was interrupted. Review the receipts and retry the approved items."
                    try:
                        await self._persist_sessions()
                    except (OSError, sqlite3.Error):
                        logger.exception("Could not save retry state")
                    final_snap = await self.build_snapshot(session_id)
            if on_complete is not None:
                with contextlib.suppress(Exception):
                    await on_complete(final_snap)

        task = asyncio.create_task(_worker())
        self._booking_workers.add(task)
        task.add_done_callback(self._booking_workers.discard)
        return snapshot

    async def confirm_session(
        self,
        session_id: str,
        *,
        quote_version: int,
        approval_turn_id: str,
        commit_delay_seconds: float = 0.4,
        simulate_food_failure: bool = False,
    ) -> Snapshot:
        """Validate armed readback + fresh audio approval turn, then commit idempotently."""
        started = time.perf_counter()
        async with self._lock_for(session_id):
            record = self._get_record(session_id)
            already_completed = await self._authorize_confirmation_locked(
                record, quote_version=quote_version, approval_turn_id=approval_turn_id
            )
            if already_completed:
                return await self.build_snapshot(session_id)
            return await self._execute_booking_locked(
                record,
                session_id,
                quote_version=quote_version,
                started=started,
                commit_delay_seconds=commit_delay_seconds,
                simulate_food_failure=simulate_food_failure,
            )
