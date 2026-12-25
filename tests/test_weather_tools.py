from __future__ import annotations

import httpx
import pytest

from core.config import AddressesConfig
from tools.places_tools import PlacesClient
from tools.weather_tools import WeatherClient

_MAPS_SECRET = "SUPER_SECRET_MAPS_KEY_999"


def _addresses() -> AddressesConfig:
    return AddressesConfig(locations={"home_address": "100 Rue Principale, Montreal, QC"})


def _geo_json(place_id: str, addr: str, lat: float, lon: float) -> dict[str, object]:
    return {
        "status": "OK",
        "results": [
            {
                "place_id": place_id,
                "formatted_address": addr,
                "geometry": {"location": {"lat": lat, "lng": lon}},
            }
        ],
    }


def _hour_json(
    cond: str,
    temp: dict[str, object],
    feels: float,
    prob: dict[str, object],
    *,
    dt: dict[str, object] | None = None,
    start: str | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "isDaytime": False,
        "weatherCondition": {"description": {"text": cond}},
        "temperature": temp,
        "feelsLikeTemperature": {"degrees": feels, "unit": "CELSIUS"},
        "precipitation": {"probability": prob},
    }
    if dt is not None:
        entry["displayDateTime"] = dt
    if start is not None:
        entry["interval"] = {"startTime": start}
    return entry


def _day_json(
    day: int,
    hi: float,
    lo: float,
    *,
    day_fc: tuple[str, int] | None,
    night_fc: tuple[str, int],
) -> dict[str, object]:
    out: dict[str, object] = {
        "displayDate": {"year": 2026, "month": 12, "day": day},
        "maxTemperature": {"degrees": hi, "unit": "CELSIUS"},
        "minTemperature": {"degrees": lo, "unit": "CELSIUS"},
        "nighttimeForecast": {
            "weatherCondition": {"description": {"text": night_fc[0]}},
            "precipitation": {"probability": {"percent": night_fc[1], "type": "SNOW"}},
        },
    }
    if day_fc is not None:
        out["daytimeForecast"] = {
            "weatherCondition": {"description": {"text": day_fc[0]}},
            "precipitation": {"probability": {"percent": day_fc[1], "type": "SNOW"}},
        }
    return out


async def test_weather_headers_proto3_zeros_hourly_midnight_and_daily_budget() -> None:
    now: list[float] = [1000.0]
    weather_reqs: list[httpx.Request] = []
    long_addr = (
        "12345 Boulevard Saint-Laurent, Arrondissement Ahuntsic-Cartierville, Montreal, QC, Canada"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "geocode/json" in url:
            return httpx.Response(200, json=_geo_json("pid-home", long_addr, 45.5017, -73.5673))
        weather_reqs.append(request)
        if "currentConditions" in url:
            return httpx.Response(
                200,
                json={
                    "temperature": {"unit": "CELSIUS"},
                    "feelsLikeTemperature": {"degrees": -0.04, "unit": "CELSIUS"},
                    "weatherCondition": {"description": {"text": "Calm"}},
                    "precipitation": {"probability": {"type": "RAIN"}},
                    "relativeHumidity": 70,
                    "wind": {"speed": {"unit": "KILOMETERS_PER_HOUR"}},
                },
            )
        if "forecast/hours" in url:
            hours = [
                _hour_json(
                    "Clear night", {"degrees": -2.0, "unit": "CELSIUS"}, -6.0,
                    {"percent": 10, "type": "SNOW"},
                    dt={"year": 2026, "month": 12, "day": 24, "hours": 21},
                ),
                # Proto3 omits hours=0 at midnight; must render 00:00 (NOT UTC 05:00)
                _hour_json(
                    "Light snow", {"unit": "CELSIUS"}, -4.0, {"type": "SNOW"},
                    dt={"year": 2026, "month": 12, "day": 25},
                    start="2026-12-25T05:00:00Z",
                ),
                _hour_json(
                    "Cloudy", {"degrees": -3.0, "unit": "CELSIUS"}, -7.0,
                    {"percent": 20, "type": "SNOW"},
                    start="2026-12-25T08:00:00Z",
                ),
            ]
            return httpx.Response(200, json={"forecastHours": hours})
        days = [
            _day_json(
                15 + i, -10.0, -22.0,
                day_fc=("Heavy freezing drizzle and sleet", 100) if i > 0 else None,
                night_fc=("Scattered winter snow squalls", 100),
            )
            for i in range(10)
        ]
        return httpx.Response(200, json={"forecastDays": days})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        places = PlacesClient(client, _addresses(), api_key=_MAPS_SECRET)
        weather = WeatherClient(
            client, places, api_key=_MAPS_SECRET, cache_ttl_s=600.0, clock=lambda: now[0]
        )

        cur = await weather.get_weather("current")
        assert "0°C (feels 0°C), Calm, precip 0%, humidity 70%, wind 0 km/h." in cur
        req = weather_reqs[0]
        assert req.headers["x-goog-api-key"] == _MAPS_SECRET
        assert "key" not in req.url.params
        assert req.url.params["unitsSystem"] == "METRIC"
        assert req.url.params["languageCode"] == "en"

        hourly = await weather.get_weather("hourly")
        assert "21:00|Clear night|-2/-6|10%" in hourly
        assert "00:00|Light snow|0/-4|0%" in hourly
        assert "08:00Z|Cloudy|-3/-7|20%" in hourly

        # Daily 3 -> 7 -> 10 all served from a single 10-day RAM cache entry
        daily3 = await weather.get_weather("daily", days=3)
        assert weather_reqs[-1].url.params["days"] == "10"
        assert weather_reqs[-1].url.params["pageSize"] == "10"
        assert len(daily3.splitlines()) == 5
        assert "2026-12-15|-|" in daily3

        calls_after_daily3 = len(weather_reqs)
        daily7 = await weather.get_weather("daily", days=7)
        assert len(weather_reqs) == calls_after_daily3
        assert len(daily7.splitlines()) == 9

        daily10 = await weather.get_weather("daily", days=25)
        assert len(weather_reqs) == calls_after_daily3
        assert len(daily10.splitlines()) == 12
        assert len(daily10) <= 750

        for kind in ("current", "hourly", "daily"):
            with pytest.raises(ValueError, match="positive integer"):
                await weather.get_weather(kind, days=0)
            with pytest.raises(ValueError, match="positive integer"):
                await weather.get_weather(kind, days=True)


async def test_weather_cache_ttl_eviction_broken_payloads_and_redaction() -> None:
    now: list[float] = [100.0]
    mode: list[str] = ["empty_current"]
    weather_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "geocode/json" in url:
            addr = request.url.params.get("address", "")
            lat = 45.5 if "100 Rue" in addr else 46.8
            return httpx.Response(200, json=_geo_json(f"pid-{lat}", addr, lat, -73.5))
        weather_calls.append(request.url.path)
        if mode[0] == "empty_current":
            return httpx.Response(200, json={})
        if mode[0] == "empty_hours":
            return httpx.Response(200, json={"forecastHours": []})
        if mode[0] == "http_503":
            return httpx.Response(503, text="down")
        return httpx.Response(
            200,
            json={
                "temperature": {"degrees": 12.4, "unit": "CELSIUS"},
                "feelsLikeTemperature": {"degrees": 10.0, "unit": "CELSIUS"},
                "weatherCondition": {"description": {"text": "Partly cloudy"}},
                "precipitation": {"probability": {"percent": 20, "type": "RAIN"}},
                "relativeHumidity": 65,
                "wind": {"speed": {"value": 18, "unit": "KILOMETERS_PER_HOUR"}},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        places = PlacesClient(client, _addresses(), api_key=_MAPS_SECRET)
        weather = WeatherClient(
            client, places, api_key=_MAPS_SECRET, cache_ttl_s=600.0,
            max_cache_entries=1, clock=lambda: now[0],
        )

        # Broken empty responses are rejected and NOT cached
        with pytest.raises(ValueError, match="Weather service unavailable"):
            await weather.get_weather("current")
        mode[0] = "empty_hours"
        with pytest.raises(ValueError, match="No hourly forecast"):
            await weather.get_weather("hourly")

        mode[0] = "ok"
        first = await weather.get_weather("current", "home_address")
        assert "12.4°C" in first
        calls_after_ok = len(weather_calls)

        tool_handler = weather.tool_spec().handler
        assert await tool_handler({"location": ""}) == first
        assert await tool_handler({"location": "   "}) == first
        with pytest.raises(ValueError, match="non-empty"):
            await places.geocode("")

        now[0] += 599.0
        assert await weather.get_weather("current", "home_address") == first
        assert len(weather_calls) == calls_after_ok
        now[0] += 1.0
        assert await weather.get_weather("current", "home_address") == first
        assert len(weather_calls) == calls_after_ok + 1

        # max_cache_entries=1 evicts home_address when Quebec City is fetched
        await weather.get_weather("current", "Quebec City")
        calls_before_refetch = len(weather_calls)
        await weather.get_weather("current", "home_address")
        assert len(weather_calls) == calls_before_refetch + 1

        mode[0] = "http_503"
        now[0] += 600.0
        with pytest.raises(ValueError, match="Weather service unavailable") as exc_info:
            await weather.get_weather("current", "home_address")
        assert _MAPS_SECRET not in str(exc_info.value)
        assert exc_info.value.__cause__ is None
