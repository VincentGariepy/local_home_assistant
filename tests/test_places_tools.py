from __future__ import annotations

import json

import httpx
import pytest

from core.config import AddressesConfig, AddressesSettingsConfig, load_addresses
from tools._web_utils import (
    as_finite_float,
    as_int,
    dig,
    fetch_json,
    require_positive_float,
    require_positive_int,
)
from tools.places_tools import PlacesClient

_MAPS_SECRET = "SUPER_SECRET_MAPS_KEY_999"


def _addresses() -> AddressesConfig:
    settings = AddressesSettingsConfig(
        env_prefix="GOOGLE_API_",
        env_suffix="_ADDRESS",
        shared_aliases={"gilles_address": "chantal_address"},
    )
    return load_addresses(
        settings,
        environ={
            "GOOGLE_API_HOME_ADDRESS": "100 Rue Principale, Montreal, QC",
            "GOOGLE_API_CHANTAL_ADDRESS": "200 Ave du Parc, Laval, QC",
            "GOOGLE_API_DÉCARIE_ADDRESS": "300 Boul Decarie, Saint-Laurent, QC",
        },
    )


def _geo_json(
    place_id: str,
    addr: str,
    lat: float,
    lon: float,
    *,
    nav_coords: tuple[float, float] | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "place_id": place_id,
        "formatted_address": addr,
        "geometry": {"location": {"lat": lat, "lng": lon}},
    }
    if nav_coords is not None:
        entry["navigation_points"] = [
            {"location": {"latitude": nav_coords[0], "longitude": nav_coords[1]}}
        ]
    return {"status": "OK", "results": [entry]}


async def test_web_utils_edge_cases() -> None:
    assert dig({"a": {"b": 3}}, "a", "b") == 3
    assert dig({"a": 1}, "a", "b") is None
    assert as_int(True) is None
    assert as_int(4) == 4
    assert as_finite_float(True) is None
    assert as_finite_float(10**400) is None
    assert as_finite_float(float("nan")) is None
    assert as_finite_float(2.5) == 2.5

    with pytest.raises(ValueError, match="positive integer"):
        require_positive_int(True, "n")
    with pytest.raises(ValueError, match="positive finite number"):
        require_positive_float(0.0, "t")

    def list_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "a", "dict"])

    async with httpx.AsyncClient(transport=httpx.MockTransport(list_handler)) as client:
        with pytest.raises(ValueError, match="upstream failed"):
            await fetch_json(client, "GET", "https://example.test", error_message="upstream failed")


async def test_places_saved_addresses_possessives_accents_and_lru_cache() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        addr = request.url.params.get("address", "")
        seen.append(addr)
        if "100 Rue" in addr:
            body = _geo_json(
                "pid-home", "100 Rue Principale, Montreal, QC", 45.501, -73.567,
                nav_coords=(45.509, -73.561),
            )
            return httpx.Response(200, json=body)
        if "200 Ave" in addr:
            return httpx.Response(200, json=_geo_json("pid-ch", "200 Ave du Parc", 45.606, -73.712))
        if "300 Boul" in addr:
            return httpx.Response(200, json=_geo_json("pid-dec", "300 Boul Decarie", 45.51, -73.67))
        return httpx.Response(200, json=_geo_json("pid-hd", "Home Depot, Montreal", 45.49, -73.62))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        places = PlacesClient(client, _addresses(), api_key=_MAPS_SECRET, max_geocode_cache=2)
        home = await places.geocode("home_address")
        assert home.place_id == "pid-home"
        assert (home.latitude, home.longitude) == (45.509, -73.561)

        chantal = await places.geocode("Chantal's place")
        assert (chantal.latitude, chantal.longitude) == (45.606, -73.712)
        assert await places.geocode("Gilles'") == chantal
        assert len(seen) == 2

        # Touch home so it becomes most-recently-used; Decarie evicts chantal, not home
        assert await places.geocode("home") == home
        decarie = await places.geocode("Decarie")
        assert decarie.place_id == "pid-dec"
        assert len(seen) == 3

        assert await places.geocode("home_address") == home
        assert len(seen) == 3
        assert await places.geocode("chantal_address") == chantal
        assert len(seen) == 4

        # "Home Depot" must NOT false-match saved key "home_address"
        hd = await places.geocode("Home Depot")
        assert hd.place_id == "pid-hd"
        assert seen[-1] == "Home Depot"


async def test_places_geocode_statuses_oob_coords_and_redaction() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        addr = request.url.params.get("address", "")
        if addr == "Zero":
            return httpx.Response(200, json={"status": "ZERO_RESULTS", "results": []})
        if addr == "Denied":
            return httpx.Response(200, json={"status": "REQUEST_DENIED", "error_message": "raw"})
        if addr == "Quota":
            return httpx.Response(200, json={"status": "OVER_QUERY_LIMIT", "results": []})
        if addr == "OOB":
            return httpx.Response(200, json=_geo_json("pid-oob", "Mars", 95.0, -73.5))
        return httpx.Response(500, text="upstream error")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        places = PlacesClient(client, _addresses(), api_key=_MAPS_SECRET)
        with pytest.raises(ValueError, match="Could not find location"):
            await places.geocode("Zero")
        with pytest.raises(ValueError, match="not configured or authorized") as denied_exc:
            await places.geocode("Denied")
        assert "raw" not in str(denied_exc.value)
        with pytest.raises(ValueError, match="Location service unavailable"):
            await places.geocode("Quota")
        with pytest.raises(ValueError, match="Could not find location"):
            await places.geocode("OOB")
        with pytest.raises(ValueError, match="Location service unavailable") as http_exc:
            await places.geocode("Boom")
        assert _MAPS_SECRET not in str(http_exc.value)
        assert http_exc.value.__cause__ is None

        with pytest.raises(ValueError, match="not configured"):
            await PlacesClient(client, _addresses(), api_key="").geocode("home_address")


async def test_places_get_route_formats_short_circuit_and_redaction() -> None:
    routes_calls: list[dict[str, object]] = []
    captured_headers: dict[str, str] = {}
    geo_map = {
        "100 Rue": ("pid-o", "Montreal, QC"),
        "200 Ave": ("pid-d", "Laval, QC"),
        "Quebec": ("pid-qc", "Quebec City, QC"),
        "Corner": ("pid-short", "Corner Store"),
        "FailRoute": ("pid-fail", "Error Town"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocode/json" in str(request.url):
            addr = request.url.params.get("address", "")
            for token, (pid, label) in geo_map.items():
                if token in addr:
                    return httpx.Response(200, json=_geo_json(pid, label, 45.5, -73.5))
            return httpx.Response(200, json=_geo_json("pid-empty", "Island", 46.0, -70.0))

        captured_headers.update(dict(request.headers))
        body: dict[str, object] = json.loads(request.content.decode("utf-8"))
        routes_calls.append(body)
        dest = body["destination"]
        assert isinstance(dest, dict)
        dest_pid = dest.get("placeId")
        if dest_pid == "pid-fail":
            return httpx.Response(503, text="route backend down")
        if dest_pid == "pid-empty":
            return httpx.Response(200, json={"routes": []})
        if dest_pid == "pid-qc":
            route = {"duration": "4500s", "staticDuration": "3600s", "distanceMeters": 120500}
            return httpx.Response(200, json={"routes": [route]})
        if dest_pid == "pid-short":
            return httpx.Response(200, json={"routes": [{"duration": "25s"}]})
        route = {
            "duration": "2340.4s",
            "staticDuration": "1860s",
            "distanceMeters": 34210,
            "description": "A-15 N",
        }
        return httpx.Response(200, json={"routes": [route]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        places = PlacesClient(client, _addresses(), api_key=_MAPS_SECRET)

        summary = await places.get_route("chantal_address")
        assert summary == (
            "Route to Laval, QC via A-15 N: 39 min with traffic (31 min without traffic), 34.2 km."
        )
        assert captured_headers["x-goog-api-key"] == _MAPS_SECRET
        assert "routes.staticDuration" in captured_headers["x-goog-fieldmask"]

        long_route = await places.get_route("Quebec")
        assert long_route == (
            "Route to Quebec City, QC: 1 hr 15 min with traffic (1 hr without traffic), 120.5 km."
        )

        # Sub-30 s drive reads "1 min" and proto3-omitted distanceMeters reads "0.0 km"
        short = await places.get_route("Corner")
        assert short == "Route to Corner Store: 1 min with traffic, 0.0 km."

        calls_before = len(routes_calls)
        same_place = await places.get_route("home_address", origin="home")
        assert same_place == (
            "Route to Montreal, QC: 0 min with traffic (0 min without traffic), 0.0 km."
        )
        assert len(routes_calls) == calls_before

        with pytest.raises(ValueError, match="No driving route found"):
            await places.get_route("Island")
        with pytest.raises(ValueError, match="Routing service unavailable") as route_exc:
            await places.get_route("FailRoute")
        assert _MAPS_SECRET not in str(route_exc.value)
        assert route_exc.value.__cause__ is None
