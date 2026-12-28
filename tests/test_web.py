from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from aiohttp.typedefs import Handler

from core.config import Tone, WebConfig
from core.engine import BackendMode, OnFillerCallback, OnNoticeCallback, TurnOutput
from core.llm_client import OnTokenCallback
from core.telemetry import LOGGER_NAME, PiHealth, ToolCallMetric, TurnSource, TurnTelemetry
from tools.timer_tool import TimerManager
from transports.web import WebTransport


@dataclass(frozen=True, slots=True)
class _RecordedCall:
    text: str
    session_id: str
    tone: Tone
    source: TurnSource
    backend: BackendMode


class _FakeEngine:
    def __init__(
        self, *, on_call: Callable[[str], Awaitable[None]] | None = None,
        after_first_token: Callable[[], Awaitable[None]] | None = None,
        extra_chunks: int = 1, raise_error: Exception | None = None,
    ) -> None:
        self.calls: list[_RecordedCall] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.aborted = asyncio.Event()
        self.cancelled = asyncio.Event()
        self._on_call = on_call
        self._after_first_token = after_first_token
        self._extra_chunks = extra_chunks
        self._raise_error = raise_error

    async def handle_text(
        self, text: str, *, session_id: str = "local", tone: Tone = "neutral",
        source: TurnSource = "console", backend_override: BackendMode = "hybrid",
        on_token: OnTokenCallback | None = None, on_filler: OnFillerCallback | None = None,
        on_notice: OnNoticeCallback | None = None,
    ) -> TurnOutput:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.calls.append(_RecordedCall(text, session_id, tone, source, backend_override))
        try:
            if self._on_call is not None:
                await self._on_call(text)
            if self._raise_error is not None:
                raise self._raise_error
            if on_filler is not None and (res := on_filler("tier3", tone)) is not None:
                await res
            if on_notice is not None and (res := on_notice("Using local model.")) is not None:
                await res
            chunks = (f"Echo({tone}): ", *(text for _ in range(self._extra_chunks)))
            if on_token is not None:
                for idx, chunk in enumerate(chunks):
                    if (res := on_token(chunk)) is not None:
                        await res
                    if idx == 0 and self._after_first_token is not None:
                        await self._after_first_token()
            telemetry = TurnTelemetry(
                timestamp="2026-12-28T10:00:00-05:00", turn_id="turn_web_01",
                session_id=session_id, source=source, tone=tone, route_taken="local_quality",
                model_name="LFM3-1.7B", prompt_tokens=120, completion_tokens=18,
                thinking_tokens=12, ttft_ms=110.0, e2e_ms=260.0,
                tool_calls=(ToolCallMetric(name="get_weather", duration_ms=42.5, ok=True),),
            )
            return TurnOutput("".join(chunks), False, False, telemetry)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        except Exception:
            self.aborted.set()
            raise
        finally:
            self.in_flight -= 1


class _FakeSessionStore:
    def __init__(self) -> None:
        self.reset_ids: list[str] = []

    def reset(self, session_id: str) -> None:
        self.reset_ids.append(session_id)


def _parse_sse(raw: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name, data_line = "", ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data_line = line.removeprefix("data: ")
        parsed: object = json.loads(data_line)
        assert isinstance(parsed, dict)
        events.append((event_name, parsed))
    return events


def _free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _make_transport(
    *, engine: _FakeEngine | None = None, sessions: _FakeSessionStore | None = None,
    timers: TimerManager | None = None, stats_fn: Callable[[], str] = lambda: "ok",
    health_fn: Callable[[], PiHealth] = lambda: PiHealth(None, None, None),
    static_dir: Path | None = None, default_tone: Tone = "neutral",
    default_backend: BackendMode = "hybrid", max_message_chars: int = 200,
    host: str = "127.0.0.1", port: int = 8090,
) -> WebTransport:
    return WebTransport(
        WebConfig(True, host, port, "web", max_message_chars),
        engine or _FakeEngine(), sessions or _FakeSessionStore(),
        timers or TimerManager(clock=lambda: 0.0), stats_fn=stats_fn, health_fn=health_fn,
        static_dir=static_dir, default_tone=default_tone, default_backend=default_backend,
    )


@asynccontextmanager
async def _client_for(
    app: web.Application,
) -> AsyncIterator[TestClient[web.Request, web.Application]]:
    async with TestClient(TestServer(app)) as client:
        yield client


async def test_chat_sse_sequence_custom_params_and_telemetry() -> None:
    engine = _FakeEngine()
    async with _client_for(_make_transport(engine=engine).build_app()) as client:
        resp = await client.post(
            "/api/chat",
            json={
                "message": "check weather", "tone": "sassy",
                "backend": "local", "session_id": "phone.1_a:b-c",
            },
        )
        assert resp.status == 200
        assert resp.headers["Content-Type"].startswith("text/event-stream")
        assert resp.headers["Cache-Control"] == "no-cache"
        assert resp.headers["X-Accel-Buffering"] == "no"
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        events = _parse_sse(await resp.text())

    assert engine.calls == [
        _RecordedCall("check weather", "phone.1_a:b-c", "sassy", "web", "local")
    ]
    assert [name for name, _ in events] == ["status", "status", "token", "token", "done"]
    assert events[0][1] == {"kind": "filler", "filler": "tier3", "tone": "sassy"}
    assert events[1][1] == {"kind": "notice", "message": "Using local model."}
    assert events[2][1] == {"text": "Echo(sassy): "}
    assert events[3][1] == {"text": "check weather"}
    assert events[4][1] == {
        "text": "Echo(sassy): check weather", "ended_chat": False, "stopped": False,
        "route_taken": "local_quality", "model_name": "LFM3-1.7B", "prompt_tokens": 120,
        "completion_tokens": 18, "thinking_tokens": 12, "ttft_ms": 110.0, "e2e_ms": 260.0,
        "tool_calls": [{"name": "get_weather", "duration_ms": 42.5, "ok": True}],
    }


async def test_chat_lock_serializes_concurrent_requests() -> None:
    first_entered, second_arrived = asyncio.Event(), asyncio.Event()
    release_first: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    seen = 0

    async def gate(text: str) -> None:
        if text == "first":
            first_entered.set()
            await release_first

    @web.middleware
    async def track(request: web.Request, handler: Handler) -> web.StreamResponse:
        nonlocal seen
        seen += 1
        if seen == 2:
            second_arrived.set()
        return await handler(request)

    engine = _FakeEngine(on_call=gate)
    app = _make_transport(engine=engine).build_app()
    app.middlewares.append(track)
    async with _client_for(app) as client:
        req1 = asyncio.create_task(client.post("/api/chat", json={"message": "first"}))
        await first_entered.wait()
        req2 = asyncio.create_task(client.post("/api/chat", json={"message": "second"}))
        await second_arrived.wait()
        assert engine.in_flight == 1
        release_first.set_result(None)
        resp1, resp2 = await asyncio.gather(req1, req2)
        assert resp1.status == 200 and resp2.status == 200
        assert _parse_sse(await resp1.text())[-1][0] == "done"
        assert _parse_sse(await resp2.text())[-1][0] == "done"

    assert engine.max_in_flight == 1 and [c.text for c in engine.calls] == ["first", "second"]


async def test_mid_sse_disconnect_aborts_turn_and_releases_lock() -> None:
    first_sent, proceed = asyncio.Event(), asyncio.Event()

    async def after_first() -> None:
        if not first_sent.is_set():
            first_sent.set()
            await proceed.wait()

    engine = _FakeEngine(after_first_token=after_first, extra_chunks=8)
    async with _client_for(_make_transport(engine=engine).build_app()) as client:
        resp = await client.post("/api/chat", json={"message": "stream"})
        assert resp.status == 200
        await first_sent.wait()
        await resp.content.readany()
        resp.close()
        proceed.set()
        await asyncio.wait_for(engine.aborted.wait(), timeout=2.0)

        followup = await client.post("/api/chat", json={"message": "after"})
        assert followup.status == 200 and _parse_sse(await followup.text())[-1][0] == "done"


@pytest.mark.parametrize(
    ("raw_body", "expected_snippet"),
    [
        (b"{not-json", "Invalid JSON"),
        (b"\xff\xfe", "Invalid JSON"),
        (b'["list"]', "JSON body must be an object"),
        (json.dumps({"message": "   "}).encode(), "message"),
        (json.dumps({"message": "x" * 21}).encode(), "maximum length"),
        (json.dumps({"message": "hi", "tone": "angry"}).encode(), "tone"),
        (json.dumps({"message": "hi", "backend": "cloud"}).encode(), "backend"),
        (json.dumps({"message": "hi", "session_id": "bad id!"}).encode(), "session_id"),
    ],
)
async def test_chat_validation_returns_400_before_sse(
    raw_body: bytes, expected_snippet: str
) -> None:
    engine = _FakeEngine()
    app = _make_transport(engine=engine, max_message_chars=20).build_app()
    async with _client_for(app) as client:
        resp = await client.post(
            "/api/chat", data=raw_body, headers={"Content-Type": "application/json"}
        )
        assert resp.status == 400 and resp.headers["X-Content-Type-Options"] == "nosniff"
        assert expected_snippet in (await resp.json())["error"]
    assert engine.calls == []


async def test_security_headers_csrf_content_type_and_413() -> None:
    app = _make_transport(max_message_chars=20).build_app()
    async with _client_for(app) as client:
        r415_chat = await client.post(
            "/api/chat", data=b'{"message":"hi"}', headers={"Content-Type": "text/plain"}
        )
        assert r415_chat.status == 415 and "application/json" in (await r415_chat.json())["error"]

        r415_reset = await client.post(
            "/api/reset", data=b'{"session_id":"web"}', headers={"Content-Type": "text/plain"}
        )
        assert r415_reset.status == 415

        oversized = b'{"message":"' + b"a" * (70 * 1024) + b'"}'
        r413 = await client.post(
            "/api/chat", data=oversized, headers={"Content-Type": "application/json"}
        )
        assert r413.status == 413 and "error" in await r413.json()

        csrf = {"Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"}
        for method, path in (
            ("POST", "/api/chat"), ("POST", "/api/reset"), ("DELETE", "/api/timers/x")
        ):
            resp = await client.request(method, path, data=b'{"message":"hi"}', headers=csrf)
            assert resp.status == 403 and resp.headers["X-Content-Type-Options"] == "nosniff"
            assert "error" in await resp.json()


async def test_chat_sanitizes_unhandled_engine_exception() -> None:
    engine = _FakeEngine(raise_error=RuntimeError("API_KEY=super-secret-token exploded"))
    async with _client_for(_make_transport(engine=engine).build_app()) as client:
        resp = await client.post("/api/chat", json={"message": "hello"})
        assert resp.status == 200
        raw = await resp.text()
        assert "super-secret-token" not in raw and "RuntimeError" not in raw
        assert _parse_sse(raw) == [("error", {"error": "Failed to generate reply."})]


async def test_timers_reset_stats_and_health_endpoints() -> None:
    timers = TimerManager(clock=lambda: 100.0)
    timers.add("pasta", minutes=5)
    timers.add("pasta", minutes=10)
    timers.add("1/2 cup", minutes=15)
    sessions = _FakeSessionStore()
    main_tid = threading.get_ident()
    stats_tids: list[int] = []
    health_tids: list[int] = []

    def stats_fn() -> str:
        stats_tids.append(threading.get_ident())
        return "Total turns: 42"

    def health_fn() -> PiHealth:
        health_tids.append(threading.get_ident())
        return PiHealth(rss_mb=312.5, soc_temp_c=51.4, throttled_flags="0x0")

    transport = _make_transport(
        sessions=sessions, timers=timers, stats_fn=stats_fn, health_fn=health_fn,
        default_tone="sassy", default_backend="local",
    )
    async with _client_for(transport.build_app()) as client:
        assert await (await client.get("/api/timers")).json() == {
            "timers": [
                {"name": "pasta", "remaining_seconds": 300, "total_seconds": 300},
                {"name": "pasta #2", "remaining_seconds": 600, "total_seconds": 600},
                {"name": "1/2 cup", "remaining_seconds": 900, "total_seconds": 900},
            ]
        }

        del_slash = await client.delete(f"/api/timers/{quote('1/2 cup', safe='')}")
        assert del_slash.status == 200 and await del_slash.json() == {"deleted": "1/2 cup"}
        assert (await client.delete("/api/timers/%20%20")).status == 400
        assert (await client.delete("/api/timers/pasta")).status == 200
        assert (await client.delete("/api/timers/pasta")).status == 404
        remaining = (await (await client.get("/api/timers")).json())["timers"]
        assert [t["name"] for t in remaining] == ["pasta #2"]
        del_two = await client.delete(f"/api/timers/{quote('pasta #2', safe='')}")
        assert del_two.status == 200 and await del_two.json() == {"deleted": "pasta #2"}

        assert await (await client.post("/api/reset")).json() == {"reset": "web"}
        assert await (
            await client.post("/api/reset", json={"session_id": "custom_1"})
        ).json() == {"reset": "custom_1"}
        assert (await client.post("/api/reset", json={"session_id": "bad id!"})).status == 400
        assert sessions.reset_ids == ["web", "custom_1"]

        stats_resp = await client.get("/api/stats")
        assert stats_resp.status == 200 and await stats_resp.json() == {"report": "Total turns: 42"}
        assert stats_tids and stats_tids[0] != main_tid

        health_resp = await client.get("/api/health")
        assert health_resp.status == 200 and health_tids and health_tids[0] != main_tid
        assert await health_resp.json() == {
            "rss_mb": 312.5, "soc_temp_c": 51.4, "throttled_flags": "0x0",
            "active_timers": 0, "default_tone": "sassy", "default_backend": "local",
        }
        assert (await client.get("/")).status == 404


async def test_static_allowlist_and_traversal_rejection(tmp_path: Path) -> None:
    ui_dir = tmp_path / "web_ui"
    ui_dir.mkdir()
    (ui_dir / "index.html").write_text("<h1>Hi</h1>", encoding="utf-8")
    (ui_dir / "app.js").write_text("console.log(1);", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    (ui_dir / "icon.svg").symlink_to(secret)

    async with _client_for(_make_transport(static_dir=ui_dir).build_app()) as client:
        idx = await client.get("/")
        assert idx.status == 200 and idx.headers["Content-Type"].startswith("text/html")
        assert idx.headers["X-Content-Type-Options"] == "nosniff"
        assert await idx.text() == "<h1>Hi</h1>"
        js = await client.get("/app.js")
        assert js.status == 200 and "javascript" in js.headers["Content-Type"]
        for bad_path in ("/style.css", "/icon.svg", "/../secret.txt", "/%2e%2e/secret.txt", "/x"):
            assert (await client.get(bad_path)).status == 404


async def test_lifecycle_shutdown_cancels_active_sse_and_handles_eaddrinuse(
    caplog: pytest.LogCaptureFixture,
) -> None:
    entered = asyncio.Event()
    hang: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def block(_text: str) -> None:
        entered.set()
        await hang

    port = _free_port("0.0.0.0")
    engine = _FakeEngine(on_call=block)
    transport = _make_transport(engine=engine, host="0.0.0.0", port=port)
    stop = asyncio.Event()
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)
    await transport.start()
    run_task = asyncio.create_task(transport.run(stop_event=stop))

    async with aiohttp.ClientSession() as session:
        req_task = asyncio.create_task(
            session.post(f"http://127.0.0.1:{port}/api/chat", json={"message": "hold"})
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        stop.set()
        await asyncio.wait_for(run_task, timeout=2.0)
        assert engine.cancelled.is_set()
        req_task.cancel()
        await asyncio.gather(req_task, return_exceptions=True)

    assert any("non-loopback" in rec.message for rec in caplog.records)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy = _make_transport(host="127.0.0.1", port=int(blocker.getsockname()[1]))
        with pytest.raises(OSError):
            await busy.start()
        await busy.close()


def test_web_turn_source_telemetry_round_trip() -> None:
    turn = TurnTelemetry(
        timestamp="2026-12-28T11:00:00-05:00", turn_id="w1", session_id="web",
        source="web", tone="neutral", route_taken="local_balanced",
        model_name="LFM3-1.7B", e2e_ms=123.4,
    )
    restored = TurnTelemetry.from_dict(json.loads(json.dumps(turn.to_dict())))
    assert restored == turn and restored.source == "web"
