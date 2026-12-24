from __future__ import annotations

import asyncio

import httpx
import pytest

from benchmarks._common import TOOLS as BENCH_TOOLS
from core.config import AddressesConfig, SearchConfig
from tools.calc_tool import calculate_tool_spec
from tools.places_tools import PlacesClient
from tools.registry import ToolRegistry
from tools.search_tool import BraveSearchProvider, SearchResult, SearchTool
from tools.session_tools import session_tool_specs
from tools.timer_tool import TimerManager
from tools.weather_tools import WeatherClient

_BRAVE_SECRET = "SUPER_SECRET_BRAVE_KEY_888"


async def test_brave_provider_headers_clamp_rate_limit_and_errors() -> None:
    now: list[float] = [50.0]
    sleeps: list[float] = []
    seen_requests: list[httpx.Request] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        q = request.url.params.get("q", "")
        if q == "empty":
            return httpx.Response(200, json={"web": {"results": []}})
        if q == "fail":
            return httpx.Response(429, text="rate limited")
        results = [
            {
                "title": "Habs &amp; Leafs  Score",
                "description": "Won 4&#39;2 in   OT.",
                "url": "https://a.test",
            }
        ]
        return httpx.Response(200, json={"web": {"results": results}})

    cfg = SearchConfig(provider="brave", max_results=3, rate_limit_seconds=1.05, timeout_s=6.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = BraveSearchProvider(
            client,
            cfg,
            api_key=_BRAVE_SECRET,
            clock=lambda: now[0],
            sleep=fake_sleep,
        )

        res1, res2 = await asyncio.gather(
            provider.search("habs score", max_results=50),
            provider.search("empty", max_results=3),
        )
        assert res1 == [SearchResult("Habs & Leafs Score", "Won 4'2 in OT.", "https://a.test")]
        assert res2 == []
        assert sleeps == [pytest.approx(1.05)]

        first_req = seen_requests[0]
        assert first_req.headers["x-subscription-token"] == _BRAVE_SECRET
        assert first_req.url.params["text_decorations"] == "false"
        assert first_req.url.params["count"] == "20"

        now[0] += 0.30
        with pytest.raises(ValueError, match="Web search service unavailable") as exc_info:
            await provider.search("fail", max_results=3)
        assert _BRAVE_SECRET not in str(exc_info.value)
        assert exc_info.value.__cause__ is None
        assert sleeps[-1] == pytest.approx(0.75)

        no_key = BraveSearchProvider(client, cfg, api_key="")
        with pytest.raises(ValueError, match="not configured"):
            await no_key.search("test", max_results=3)


async def test_search_tool_trimming_gap_free_numbering_and_from_config() -> None:
    class _StubProvider:
        async def search(self, query: str, *, max_results: int) -> list[SearchResult]:
            if query == "nothing":
                return []
            return [
                SearchResult(title="   ", snippet=" ", url="https://blank.test"),
                SearchResult(
                    title="SEO Title " * 20,
                    snippet="Long snippet content " * 20,
                    url="https://one.test",
                ),
                SearchResult(
                    title="Second Hit " * 15,
                    snippet="More detail " * 20,
                    url="https://two.test",
                ),
                SearchResult(
                    title="Third Hit " * 15,
                    snippet="Extra detail " * 20,
                    url="https://three.test",
                ),
            ]

    cfg = SearchConfig(provider="brave", max_results=3, rate_limit_seconds=1.05, timeout_s=6.0)
    tool = SearchTool.from_config(_StubProvider(), cfg)

    out = await tool.run("raspberry pi 5")
    lines = out.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("1. ")
    assert lines[1].startswith("2. ")
    assert lines[2].startswith("3. ")
    assert len(out) <= 700
    assert await tool.run("nothing") == "No search results found for 'nothing'."


async def test_full_nine_tool_registry_openai_and_gemini_parity() -> None:
    class _StubProvider:
        async def search(self, query: str, *, max_results: int) -> list[SearchResult]:
            return [SearchResult(title="Stub", snippet=f"Answer for {query}", url="https://x.test")]

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocode/json" in str(request.url):
            geo = {
                "status": "OK",
                "results": [
                    {
                        "place_id": "pid-home",
                        "formatted_address": "Montreal, QC",
                        "geometry": {"location": {"lat": 45.5, "lng": -73.5}},
                    }
                ],
            }
            return httpx.Response(200, json=geo)
        return httpx.Response(
            200,
            json={
                "temperature": {"degrees": 5.0, "unit": "CELSIUS"},
                "feelsLikeTemperature": {"degrees": 2.0, "unit": "CELSIUS"},
                "weatherCondition": {"description": {"text": "Clear"}},
                "precipitation": {"probability": {"percent": 0, "type": "RAIN"}},
                "relativeHumidity": 50,
                "wind": {"speed": {"value": 10, "unit": "KILOMETERS_PER_HOUR"}},
            },
        )

    addresses = AddressesConfig(locations={"home_address": "100 Rue Principale, Montreal, QC"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        places = PlacesClient(client, addresses, api_key="key-test")
        weather = WeatherClient(client, places, api_key="key-test")
        reg = ToolRegistry(
            [
                *TimerManager().tool_specs(),
                weather.tool_spec(),
                places.tool_spec(),
                SearchTool(_StubProvider()).tool_spec(),
                calculate_tool_spec(),
                *session_tool_specs(),
            ]
        )

        assert reg.openai_schemas() == BENCH_TOOLS
        assert reg.names() == frozenset(
            {
                "add_timer",
                "list_timers",
                "delete_timer",
                "get_weather",
                "get_route",
                "web_search",
                "calculate",
                "end_chat",
                "get_current_time",
            }
        )
        for decl in reg.gemini_declarations():
            params = decl.get("parameters")
            if isinstance(params, dict):
                assert "additionalProperties" not in params
                props = params.get("properties")
                if isinstance(props, dict):
                    for prop in props.values():
                        assert isinstance(prop, dict)
                        assert "default" not in prop

        res_search = await reg.execute("web_search", {"query": "pi 5"})
        assert res_search.ok
        assert res_search.output == "1. Stub: Answer for pi 5"
        res_weather = await reg.execute("get_weather", {})
        assert res_weather.ok
        assert "Montreal, QC: 5°C" in res_weather.output
