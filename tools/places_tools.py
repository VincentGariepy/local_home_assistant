from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass

import httpx

from core.config import AddressesConfig
from tools._web_utils import (
    as_finite_float,
    dig,
    fetch_json,
    require_positive_float,
    require_positive_int,
    resolve_api_key,
)
from tools.registry import JsonMap, ToolParam, ToolSchema, ToolSpec, require_str

_GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
_ROUTES_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"
_ROUTES_FIELD_MASK = (
    "routes.duration,routes.staticDuration,routes.distanceMeters,routes.description"
)
_PLACE_SUFFIXES = (" place", " house")
_POSSESSIVE_SUFFIXES = ("'s", "\u2019s", "'", "\u2019")

GET_ROUTE_TOOL_SCHEMA = ToolSchema(
    name="get_route",
    description="Estimate driving time and distance with live traffic.",
    params=(
        ToolParam("destination", "string", required=True),
        ToolParam("origin", "string", default="home_address"),
    ),
)


@dataclass(frozen=True, slots=True)
class GeoLocation:
    place_id: str
    latitude: float
    longitude: float
    formatted_address: str


def _fold_key(text: str) -> str:
    nfd = unicodedata.normalize("NFD", text)
    ascii_ish = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return "_".join(ascii_ish.lower().split())


def _resolve_saved_address(addresses: AddressesConfig, query: str) -> str:
    cleaned = unicodedata.normalize("NFC", query).strip()
    if not cleaned:
        return ""
    resolved = addresses.resolve(cleaned)
    if resolved != cleaned:
        return resolved

    candidate = cleaned
    lower = candidate.casefold()
    for suffix in _PLACE_SUFFIXES:
        if lower.endswith(suffix):
            candidate = candidate[: -len(suffix)].strip()
            lower = candidate.casefold()
            break
    for suffix in _POSSESSIVE_SUFFIXES:
        if lower.endswith(suffix):
            candidate = candidate[: -len(suffix)].strip()
            break

    folded = _fold_key(candidate)
    if not folded:
        return resolved
    base = folded.removesuffix("_address")
    for name, address in addresses.locations.items():
        key_folded = _fold_key(name)
        if key_folded == folded or (base and key_folded.removesuffix("_address") == base):
            return unicodedata.normalize("NFC", address).strip()
    return resolved


def _valid_coords(lat: float | None, lon: float | None) -> tuple[float, float] | None:
    if lat is None or lon is None:
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return (lat, lon)


def _extract_coords(result: object) -> tuple[float, float] | None:
    nav_points = dig(result, "navigation_points")
    if isinstance(nav_points, list) and nav_points:
        nav_coords = _valid_coords(
            as_finite_float(dig(nav_points[0], "location", "latitude")),
            as_finite_float(dig(nav_points[0], "location", "longitude")),
        )
        if nav_coords is not None:
            return nav_coords
    return _valid_coords(
        as_finite_float(dig(result, "geometry", "location", "lat")),
        as_finite_float(dig(result, "geometry", "location", "lng")),
    )


def _parse_duration_seconds(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw.endswith("s"):
        return None
    try:
        seconds = float(raw[:-1])
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0.0 else None


def _format_minutes(seconds: float) -> str:
    if seconds == 0.0:
        return "0 min"
    minutes = max(1, round(seconds / 60.0))
    if minutes < 60:
        return f"{minutes} min"
    hours, rem = divmod(minutes, 60)
    return f"{hours} hr {rem} min" if rem else f"{hours} hr"


def _format_route(dest_label: str, route: JsonMap) -> str:
    duration_s = _parse_duration_seconds(route.get("duration"))
    if duration_s is None:
        raise ValueError("Routing service returned incomplete route data.")
    static_s = _parse_duration_seconds(route.get("staticDuration"))
    # Proto3 omits zero-valued distanceMeters; reject only when present and malformed
    if "distanceMeters" in route:
        distance_m = as_finite_float(route["distanceMeters"])
        if distance_m is None or distance_m < 0.0:
            raise ValueError("Routing service returned incomplete route data.")
    else:
        distance_m = 0.0

    raw_desc = route.get("description")
    description = raw_desc.strip() if isinstance(raw_desc, str) else ""
    via = f" via {description}" if description else ""
    timing = f"{_format_minutes(duration_s)} with traffic"
    if static_s is not None:
        timing = f"{timing} ({_format_minutes(static_s)} without traffic)"
    return f"Route to {dest_label}{via}: {timing}, {distance_m / 1000.0:.1f} km."


class PlacesClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        addresses: AddressesConfig,
        *,
        api_key: str | None = None,
        timeout_s: float = 6.0,
        max_geocode_cache: int = 64,
    ) -> None:
        self._client = client
        self._addresses = addresses
        self._api_key = resolve_api_key(api_key, "GOOGLE_MAPS_KEY")
        self._timeout_s = require_positive_float(timeout_s, "timeout_s")
        self._max_geocode_cache = require_positive_int(max_geocode_cache, "max_geocode_cache")
        self._geocode_cache: dict[str, GeoLocation] = {}

    async def geocode(self, query: str) -> GeoLocation:
        resolved = _resolve_saved_address(self._addresses, query)
        if not resolved:
            raise ValueError("Location must be non-empty.")
        if not self._api_key:
            raise ValueError("Location service is not configured.")

        cache_key = resolved.casefold()
        if (cached := self._geocode_cache.get(cache_key)) is not None:
            del self._geocode_cache[cache_key]
            self._geocode_cache[cache_key] = cached
            return cached

        data = await fetch_json(
            self._client,
            "GET",
            _GEOCODE_URL,
            params={"address": resolved, "key": self._api_key},
            timeout_s=self._timeout_s,
            error_message="Location service unavailable. Try again shortly.",
        )

        not_found = (
            f"Could not find location '{query}'. "
            "Ask the user for a more specific address or city."
        )
        status = data.get("status")
        if status == "REQUEST_DENIED":
            raise ValueError("Location service is not configured or authorized.")
        if status == "ZERO_RESULTS":
            raise ValueError(not_found)
        if status != "OK":
            raise ValueError("Location service unavailable. Try again shortly.")

        raw_results = data.get("results")
        if not isinstance(raw_results, list) or not raw_results:
            raise ValueError(not_found)

        first: object = raw_results[0]
        place_id = dig(first, "place_id")
        coords = _extract_coords(first)
        if not isinstance(place_id, str) or not place_id.strip() or coords is None:
            raise ValueError(not_found)

        raw_addr = dig(first, "formatted_address")
        formatted = raw_addr.strip() if isinstance(raw_addr, str) and raw_addr.strip() else resolved
        location = GeoLocation(place_id.strip(), coords[0], coords[1], formatted)
        if (
            cache_key not in self._geocode_cache
            and len(self._geocode_cache) >= self._max_geocode_cache
        ):
            del self._geocode_cache[next(iter(self._geocode_cache))]
        self._geocode_cache[cache_key] = location
        return location

    async def get_route(self, destination: str, origin: str = "home_address") -> str:
        origin_geo = await self.geocode(origin)
        dest_geo = await self.geocode(destination)
        if origin_geo.place_id == dest_geo.place_id:
            return (
                f"Route to {dest_geo.formatted_address}: "
                "0 min with traffic (0 min without traffic), 0.0 km."
            )

        body: JsonMap = {
            "origin": {"placeId": origin_geo.place_id},
            "destination": {"placeId": dest_geo.place_id},
            "travelMode": "DRIVE",
            "routingPreference": "TRAFFIC_AWARE",
            "computeAlternativeRoutes": False,
            "languageCode": "en-CA",
            "units": "METRIC",
        }
        data = await fetch_json(
            self._client,
            "POST",
            _ROUTES_URL,
            headers={
                "X-Goog-Api-Key": self._api_key,
                "X-Goog-FieldMask": _ROUTES_FIELD_MASK,
            },
            json_body=body,
            timeout_s=self._timeout_s,
            error_message="Routing service unavailable. Try again shortly.",
        )

        raw_routes = data.get("routes")
        if (
            not isinstance(raw_routes, list)
            or not raw_routes
            or not isinstance(raw_routes[0], dict)
        ):
            raise ValueError(f"No driving route found to '{destination}'.")
        route: JsonMap = {k: v for k, v in raw_routes[0].items() if isinstance(k, str)}
        return _format_route(dest_geo.formatted_address, route)

    async def _handle_get_route(self, args: dict[str, object]) -> str:
        return await self.get_route(
            destination=require_str(args, "destination"),
            origin=require_str(args, "origin", default="home_address"),
        )

    def tool_spec(self) -> ToolSpec:
        return GET_ROUTE_TOOL_SCHEMA.bind(self._handle_get_route)
