"""Live route distance, ETA, and traffic lookup using Google Routes API or OpenStreetMap/OSRM."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import json
import logging
import threading
import time
from typing import Literal, Optional
import urllib.error
import urllib.parse
import urllib.request

from pydantic import BaseModel, Field

from backend.config import Settings

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_GEO_CACHE: OrderedDict[str, Optional[tuple[float, float]]] = OrderedDict()
_ROUTE_CACHE: OrderedDict[tuple[str, str], tuple[float, RouteEstimate]] = OrderedDict()
_ROUTE_CACHE_TTL_SECONDS = 300
_GOOGLE_ROUTES_DISABLED = False
_CACHE_MAX = 128

_PLACE_ALIASES = {
    "office": "Koramangala, Bengaluru",
    "our office": "Koramangala, Bengaluru",
    "work": "Koramangala, Bengaluru",
    "hq": "Koramangala, Bengaluru",
    "blr airport": "Kempegowda International Airport, Bengaluru",
    "airport": "Kempegowda International Airport, Bengaluru",
    "bangalore airport": "Kempegowda International Airport, Bengaluru",
    "bengaluru airport": "Kempegowda International Airport, Bengaluru",
    "kempegowda": "Kempegowda International Airport, Bengaluru",
    "kempegowda airport": "Kempegowda International Airport, Bengaluru",
    "hsr": "HSR Layout, Bengaluru",
    "silk board": "Silk Board Junction, Bengaluru",
}

_KNOWN_OTHER_CITIES = (
    "mumbai",
    "delhi",
    "new delhi",
    "pune",
    "hyderabad",
    "chennai",
    "kolkata",
    "mysuru",
    "mysore",
    "ahmedabad",
    "jaipur",
    "goa",
    "kochi",
    "chandigarh",
)


class RouteEstimate(BaseModel):
    """Real driving distance and travel time between pickup and dropoff."""

    origin_query: str
    destination_query: str
    distance_km: float = Field(gt=0)
    duration_mins: int = Field(ge=1)
    source: Literal["google_routes", "osrm"]
    origin_lat: Optional[float] = None
    origin_lon: Optional[float] = None
    destination_lat: Optional[float] = None
    destination_lon: Optional[float] = None


def build_uber_deep_link(
    pickup: str,
    drop: str,
    route: Optional[RouteEstimate] = None,
) -> str:
    """Build an Uber Universal Deep Link pre-populated with pickup and dropoff coordinates."""
    params: list[tuple[str, str]] = [("action", "setPickup")]
    if route and route.origin_lat is not None and route.origin_lon is not None:
        params.extend(
            [
                ("pickup[latitude]", f"{route.origin_lat:.6f}"),
                ("pickup[longitude]", f"{route.origin_lon:.6f}"),
                ("pickup[nickname]", pickup),
                ("pickup[formatted_address]", route.origin_query or pickup),
            ]
        )
    else:
        params.extend([("pickup", "my_location"), ("pickup[nickname]", pickup)])

    if route and route.destination_lat is not None and route.destination_lon is not None:
        params.extend(
            [
                ("dropoff[latitude]", f"{route.destination_lat:.6f}"),
                ("dropoff[longitude]", f"{route.destination_lon:.6f}"),
                ("dropoff[nickname]", drop),
                ("dropoff[formatted_address]", route.destination_query or drop),
            ]
        )
    else:
        params.extend(
            [
                ("dropoff[nickname]", drop),
                ("dropoff[formatted_address]", route.destination_query if route else drop),
            ]
        )
    return "https://m.uber.com/ul/?" + urllib.parse.urlencode(params)


def _cache_put(cache: OrderedDict, key: object, value: object) -> None:
    with _CACHE_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > _CACHE_MAX:
            cache.popitem(last=False)


def _normalize_place_query(place: str, settings: Settings) -> str:
    cleaned = " ".join((place or "").strip().split())
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if lowered in {"office", "our office", "work", "hq"}:
        office = settings.coordinator_profile.office_location.strip() or "Koramangala"
        return office if "," in office else f"{office}, {settings.default_city}, India"
    if lowered in _PLACE_ALIASES:
        return f"{_PLACE_ALIASES[lowered]}, India"
    if "," in cleaned:
        return cleaned if "india" in lowered else f"{cleaned}, India"
    if any(city in lowered for city in _KNOWN_OTHER_CITIES):
        return f"{cleaned}, India"
    return f"{cleaned}, {settings.default_city}, India"


def _google_routes_sync(
    origin_q: str, dest_q: str, settings: Settings, *, timeout: float = 4.0
) -> Optional[RouteEstimate]:
    global _GOOGLE_ROUTES_DISABLED
    if not settings.google_maps_api_key and (_GOOGLE_ROUTES_DISABLED or not settings.gcp_project_id):
        return None

    headers = {
        "Content-Type": "application/json",
        "X-Goog-FieldMask": "routes.distanceMeters,routes.duration,routes.legs.startLocation,routes.legs.endLocation",
    }
    if settings.google_maps_api_key:
        headers["X-Goog-Api-Key"] = settings.google_maps_api_key
    else:
        try:
            import google.auth
            from google.auth.transport.requests import Request as AuthRequest

            creds, default_proj = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            creds.refresh(AuthRequest())
            headers["Authorization"] = f"Bearer {creds.token}"
            headers["X-Goog-User-Project"] = settings.gcp_project_id or default_proj
        except Exception:  # noqa: BLE001
            return None

    payload = json.dumps(
        {
            "origin": {"address": origin_q},
            "destination": {"address": dest_q},
            "travelMode": "DRIVE",
            "routingPreference": "TRAFFIC_AWARE",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://routes.googleapis.com/directions/v2:computeRoutes",
        data=payload,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        routes = data.get("routes") or []
        if not routes:
            return None
        meters = int(routes[0]["distanceMeters"])
        raw_dur = str(routes[0].get("duration") or "0s")
        seconds = int(raw_dur.rstrip("s")) if raw_dur.endswith("s") else 0
        distance_km = max(1.2, round(meters / 1000, 1))
        duration_mins = max(5, round(seconds / 60))
        legs = routes[0].get("legs") or []
        start_ll = (legs[0].get("startLocation") or {}).get("latLng") or {} if legs else {}
        end_ll = (legs[-1].get("endLocation") or {}).get("latLng") or {} if legs else {}
        return RouteEstimate(
            origin_query=origin_q,
            destination_query=dest_q,
            distance_km=distance_km,
            duration_mins=duration_mins,
            source="google_routes",
            origin_lat=start_ll.get("latitude"),
            origin_lon=start_ll.get("longitude"),
            destination_lat=end_ll.get("latitude"),
            destination_lon=end_ll.get("longitude"),
        )
    except urllib.error.HTTPError as exc:
        if exc.code in {401, 403} and not settings.google_maps_api_key:
            _GOOGLE_ROUTES_DISABLED = True
        logger.debug("Google Routes API unavailable (%s); trying OSRM.", exc.code)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.debug("Google Routes API error (%s); trying OSRM.", type(exc).__name__)
        return None


def _nominatim_geocode_sync(query: str, *, timeout: float = 3.5) -> Optional[tuple[float, float]]:
    with _CACHE_LOCK:
        if query in _GEO_CACHE:
            _GEO_CACHE.move_to_end(query)
            return _GEO_CACHE[query]

    params = urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 1, "countrycodes": "in"}
    )
    req = urllib.request.Request(
        f"https://nominatim.openstreetmap.org/search?{params}",
        headers={"User-Agent": "SilkyCorporateCoordinator/1.0 (+https://localhost)"},
    )
    coords: Optional[tuple[float, float]] = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        if items:
            coords = (float(items[0]["lon"]), float(items[0]["lat"]))
    except Exception as exc:  # noqa: BLE001
        logger.debug("Nominatim geocode failed for %r (%s)", query, type(exc).__name__)
        return None

    _cache_put(_GEO_CACHE, query, coords)
    return coords


def _osrm_route_sync(
    origin_coords: tuple[float, float],
    dest_coords: tuple[float, float],
    origin_q: str,
    dest_q: str,
    *,
    timeout: float = 3.5,
) -> Optional[RouteEstimate]:
    url = (
        "https://router.project-osrm.org/route/v1/driving/"
        f"{origin_coords[0]},{origin_coords[1]};{dest_coords[0]},{dest_coords[1]}"
        "?overview=false"
    )
    req = urllib.request.Request(
        url, headers={"User-Agent": "SilkyCorporateCoordinator/1.0"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        routes = data.get("routes") or []
        if not routes:
            return None
        meters = float(routes[0]["distance"])
        seconds = float(routes[0]["duration"])
        # Same-neighborhood trip minimum when pickup and drop resolve to the same hub.
        if meters < 400:
            distance_km, duration_mins = 1.5, 6
        else:
            distance_km = max(1.0, round(meters / 1000, 1))
            duration_mins = max(4, round(seconds / 60))
        return RouteEstimate(
            origin_query=origin_q,
            destination_query=dest_q,
            distance_km=distance_km,
            duration_mins=duration_mins,
            source="osrm",
            origin_lat=origin_coords[1],
            origin_lon=origin_coords[0],
            destination_lat=dest_coords[1],
            destination_lon=dest_coords[0],
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("OSRM route lookup failed (%s)", type(exc).__name__)
        return None


async def fetch_live_route(
    origin: str,
    destination: str,
    settings: Settings,
) -> Optional[RouteEstimate]:
    """Fetch live driving distance and duration; return None safely if offline/unavailable."""
    origin_q = _normalize_place_query(origin, settings)
    dest_q = _normalize_place_query(destination, settings)
    if not origin_q or not dest_q:
        return None

    cache_key = (origin_q.lower(), dest_q.lower())
    with _CACHE_LOCK:
        cached = _ROUTE_CACHE.get(cache_key)
        if cached is not None:
            expiry, estimate = cached
            if expiry > time.monotonic():
                _ROUTE_CACHE.move_to_end(cache_key)
                return estimate
            del _ROUTE_CACHE[cache_key]

    estimate = await asyncio.to_thread(_google_routes_sync, origin_q, dest_q, settings)
    if estimate is None:
        o_coords, d_coords = await asyncio.gather(
            asyncio.to_thread(_nominatim_geocode_sync, origin_q),
            asyncio.to_thread(_nominatim_geocode_sync, dest_q),
        )
        # Retry broadly in India if Bengaluru-biased query missed an outstation city.
        if o_coords is None and origin.strip() and "," in origin_q:
            o_coords = await asyncio.to_thread(_nominatim_geocode_sync, f"{origin.strip()}, India")
        if d_coords is None and destination.strip() and "," in dest_q:
            d_coords = await asyncio.to_thread(_nominatim_geocode_sync, f"{destination.strip()}, India")
        if o_coords is not None and d_coords is not None:
            estimate = await asyncio.to_thread(
                _osrm_route_sync, o_coords, d_coords, origin_q, dest_q
            )

    if estimate is not None:
        _cache_put(_ROUTE_CACHE, cache_key, (time.monotonic() + _ROUTE_CACHE_TTL_SECONDS, estimate))
    return estimate
