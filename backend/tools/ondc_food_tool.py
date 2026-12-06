"""Deterministic sandbox ONDC food & pantry tool functions."""

import asyncio
import hashlib
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

DEFAULT_FOOD_SELLER = "Demo Office Kitchen"
DEFAULT_FOOD_ETA_MINS = 28


@dataclass(frozen=True)
class MenuItem:
    item_key: str
    display_name: str
    unit_price_inr: int


MENU_ITEMS: dict[str, MenuItem] = {
    "veg_thali": MenuItem("veg_thali", "Veg Executive Thali", 270),
    "office_combo": MenuItem("office_combo", "Office Combo", 270),
    "premium_biryani": MenuItem("premium_biryani", "Premium Biryani Feast", 450),
    "veg_snack_box": MenuItem("veg_snack_box", "Veg Snack Box", 90),
    "cold_drink": MenuItem("cold_drink", "Cold Drink", 40),
}


class FoodAddon(BaseModel):
    item_key: str
    display_name: str
    quantity: int = Field(gt=0)
    unit_price_inr: int = Field(gt=0)
    total_inr: int = Field(gt=0)


class FoodQuote(BaseModel):
    """Structured ONDC food quote / order payload matching the build contract."""

    quote_id: str
    seller: str = DEFAULT_FOOD_SELLER
    summary: str
    total_inr: int = Field(gt=0)
    gst_inr: int = Field(ge=0)
    eta_mins: int = DEFAULT_FOOD_ETA_MINS
    status: Literal["QUOTED", "PLACED"] = "QUOTED"
    order_id: Optional[str] = None
    headcount: int = Field(gt=0)
    unit_price_inr: int = Field(gt=0)
    item_key: str
    dietary: str = "veg"
    delivery_location: str = "Office"
    addons: list[FoodAddon] = Field(default_factory=list)


def _deterministic_code(prefix: str, seed: str) -> str:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return f"{prefix}-{digest}"


def resolve_menu_item(items_query: str, dietary: str = "veg") -> tuple[MenuItem, str]:
    """Map a free-text meal query to a deterministic sandbox menu item."""
    query = (items_query or "").strip().lower()
    dietary_clean = (dietary or "veg").strip().lower()

    if any(word in query for word in ("biryani", "premium", "feast")):
        item = MENU_ITEMS["premium_biryani"]
        label = item.display_name
    elif any(
        word in query
        for word in (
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
    ):
        item = MENU_ITEMS["cold_drink"]
        label = item.display_name
    elif any(word in query for word in ("snack", "samosa", "chai", "coffee", "tea", "pakora")):
        item = MENU_ITEMS["veg_snack_box"]
        label = "Non-Veg Snack Box" if "non" in dietary_clean else item.display_name
    elif "combo" in query:
        item = MENU_ITEMS["office_combo"]
        label = item.display_name
    else:
        item = MENU_ITEMS["veg_thali"]
        label = "Non-Veg Executive Thali" if "non" in dietary_clean else item.display_name

    return item, label


async def get_food_quote(
    items_query: str,
    headcount: int,
    dietary: str = "veg",
    delivery_location: str = "Office",
    *,
    addons: Optional[list[str]] = None,
    quote_id: Optional[str] = None,
    delay_seconds: float = 0.3,
) -> dict[str, Any]:
    """Fetch a deterministic sandbox ONDC food quote for the requested items and headcount."""
    if not isinstance(headcount, int) or isinstance(headcount, bool) or headcount <= 0:
        raise ValueError("headcount must be a positive whole number.")

    query_clean = (items_query or "").strip()
    if not query_clean:
        raise ValueError("items_query is required for a food quote.")

    delivery_clean = (delivery_location or "Office").strip() or "Office"
    dietary_clean = (dietary or "veg").strip() or "veg"

    if delay_seconds > 0:
        await asyncio.sleep(delay_seconds)

    item, label = resolve_menu_item(query_clean, dietary_clean)
    addon_objs: list[FoodAddon] = []
    seen_keys = {item.item_key}
    for raw_addon in addons or []:
        addon_clean = (raw_addon or "").strip()
        if not addon_clean:
            continue
        addon_item, addon_label = resolve_menu_item(addon_clean, dietary_clean)
        if addon_item.item_key in seen_keys:
            continue
        seen_keys.add(addon_item.item_key)
        addon_objs.append(
            FoodAddon(
                item_key=addon_item.item_key,
                display_name=addon_label,
                quantity=headcount,
                unit_price_inr=addon_item.unit_price_inr,
                total_inr=addon_item.unit_price_inr * headcount,
            )
        )

    base_total = item.unit_price_inr * headcount
    addons_total = sum(a.total_inr for a in addon_objs)
    total_inr = base_total + addons_total
    # Fixtures carry a 5% inclusive GST breakdown (e.g., 2160 total -> 108 gst).
    gst_inr = round(total_inr * 0.05)

    items_desc = f"{headcount} × {label}"
    if addon_objs:
        items_desc += " + " + " + ".join(f"{a.quantity} × {a.display_name}" for a in addon_objs)
    summary = (
        items_desc
        if item.item_key in {"premium_biryani", "office_combo"} and not addon_objs
        else f"{items_desc} · {delivery_clean}"
    )
    addon_seed = ",".join(a.item_key for a in addon_objs)
    resolved_quote_id = quote_id or _deterministic_code(
        "ONDC-Q", f"{item.item_key}|{headcount}|{dietary_clean}|{delivery_clean}|{addon_seed}"
    )

    quote = FoodQuote(
        quote_id=resolved_quote_id,
        seller=DEFAULT_FOOD_SELLER,
        summary=summary,
        total_inr=total_inr,
        gst_inr=gst_inr,
        eta_mins=DEFAULT_FOOD_ETA_MINS,
        status="QUOTED",
        order_id=None,
        headcount=headcount,
        unit_price_inr=total_inr // headcount,
        item_key=item.item_key,
        dietary=dietary_clean,
        delivery_location=delivery_clean,
        addons=addon_objs,
    )
    return quote.model_dump()


async def place_food_order(
    quote: dict[str, Any] | FoodQuote,
    idempotency_key: str,
    *,
    delay_seconds: float = 0.4,
    simulate_failure: bool = False,
) -> dict[str, Any]:
    """Place a previously quoted sandbox ONDC food order idempotently."""
    if not idempotency_key or not idempotency_key.strip():
        raise ValueError("idempotency_key is required to place a food order.")

    parsed = quote if isinstance(quote, FoodQuote) else FoodQuote.model_validate(quote)
    expected_order_id = _deterministic_code("FOD", idempotency_key.strip())

    if parsed.status == "PLACED" and parsed.order_id == expected_order_id:
        return parsed.model_dump()

    if delay_seconds > 0:
        await asyncio.sleep(delay_seconds)

    if simulate_failure:
        raise RuntimeError("Sandbox ONDC food vendor timed out before confirming order.")

    placed = parsed.model_copy(
        update={
            "status": "PLACED",
            "order_id": expected_order_id,
        }
    )
    return placed.model_dump()
