from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from aiohttp import web
from aiohttp.typedefs import Handler

from core.config import WEB_SESSION_ID_RE, Tone, WebConfig
from core.engine import BackendMode, FillerKind, OnFillerCallback, OnNoticeCallback, TurnOutput
from core.llm_client import OnTokenCallback
from core.telemetry import LOGGER_NAME, PiHealth, TurnSource, read_pi_health
from tools.timer_tool import TimerEntry

if TYPE_CHECKING:
    from core.engine import AssistantEngine
    from core.session import SessionStore
    from tools.timer_tool import TimerManager

__all__ = [
    "WebEngineProtocol",
    "WebSessionStoreProtocol",
    "WebTimerStoreProtocol",
    "WebTransport",
]

_LOGGER = logging.getLogger(LOGGER_NAME)
_TONES: dict[str, Tone] = {"neutral": "neutral", "sassy": "sassy"}
_BACKENDS: dict[str, BackendMode] = {"hybrid": "hybrid", "local": "local", "gemini": "gemini"}
_SSE_HEADERS: dict[str, str] = {
    "Content-Type": "text/event-stream",
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}
_STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/manifest.json": ("manifest.json", "application/manifest+json; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
}
_HTTP_ERRORS: dict[int, type[web.HTTPClientError]] = {
    400: web.HTTPBadRequest,
    403: web.HTTPForbidden,
    404: web.HTTPNotFound,
    415: web.HTTPUnsupportedMediaType,
}


class _ClientDisconnectedError(Exception):
    pass


class WebEngineProtocol(Protocol):
    async def handle_text(
        self, text: str, *, session_id: str = "local", tone: Tone = "neutral",
        source: TurnSource = "console", backend_override: BackendMode = "hybrid",
        on_token: OnTokenCallback | None = None, on_filler: OnFillerCallback | None = None,
        on_notice: OnNoticeCallback | None = None,
    ) -> TurnOutput: ...


class WebSessionStoreProtocol(Protocol):
    def reset(self, session_id: str) -> None: ...


class WebTimerStoreProtocol(Protocol):
    def list_active(self) -> list[tuple[TimerEntry, int]]: ...
    def delete(self, name: str) -> TimerEntry | None: ...


if TYPE_CHECKING:

    def _verify_protocols(
        engine: AssistantEngine, sessions: SessionStore, timers: TimerManager
    ) -> tuple[WebEngineProtocol, WebSessionStoreProtocol, WebTimerStoreProtocol]:
        return engine, sessions, timers


@dataclass(frozen=True, slots=True)
class _ChatPayload:
    message: str
    tone: Tone
    backend: BackendMode
    session_id: str


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower()
    if normalized.rstrip(".") == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return addr.is_loopback


def _http_json_error(status: int, message: str) -> web.HTTPClientError:
    body = json.dumps({"error": message}, ensure_ascii=False, separators=(",", ":"))
    return _HTTP_ERRORS[status](text=body, content_type="application/json")


def _encode_sse(event: str, payload: Mapping[str, object]) -> bytes:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return f"event: {event}\ndata: {data}\n\n".encode()


def _done_payload(out: TurnOutput) -> dict[str, object]:
    t = out.telemetry
    return {
        "text": out.text,
        "ended_chat": out.ended_chat,
        "stopped": out.stopped,
        "route_taken": t.route_taken,
        "model_name": t.model_name,
        "prompt_tokens": t.prompt_tokens,
        "completion_tokens": t.completion_tokens,
        "thinking_tokens": t.thinking_tokens,
        "ttft_ms": t.ttft_ms,
        "e2e_ms": t.e2e_ms,
        "tool_calls": [
            {"name": tc.name, "duration_ms": tc.duration_ms, "ok": tc.ok} for tc in t.tool_calls
        ],
    }


async def _read_body(request: web.Request) -> bytes:
    try:
        return await request.read()
    except web.HTTPRequestEntityTooLarge as exc:
        body = json.dumps({"error": "Request body too large."}, separators=(",", ":"))
        raise web.HTTPRequestEntityTooLarge(
            0, 0, text=body, content_type="application/json"
        ) from exc


def _parse_json_object(raw_bytes: bytes) -> dict[str, object]:
    try:
        parsed: object = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise _http_json_error(400, "Invalid JSON body.") from exc
    if not isinstance(parsed, dict):
        raise _http_json_error(400, "JSON body must be an object.")
    return parsed


def _parse_choice[T: str](
    data: Mapping[str, object], key: str, choices: Mapping[str, T], default: T
) -> T:
    if key not in data:
        return default
    raw = data[key]
    if not isinstance(raw, str) or raw not in choices:
        raise _http_json_error(400, f"{key} must be one of: {', '.join(choices)}.")
    return choices[raw]


def _require_json_content_type(request: web.Request) -> None:
    if request.content_type != "application/json":
        raise _http_json_error(415, "Content-Type must be application/json.")


def _read_static_asset(static_dir: Path, filename: str) -> bytes | None:
    try:
        target = (static_dir / filename).resolve()
        if not target.is_relative_to(static_dir) or not target.is_file():
            return None
        return target.read_bytes()
    except OSError:
        return None


async def _add_security_headers(_request: web.Request, response: web.StreamResponse) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")


@web.middleware
async def _csrf_middleware(request: web.Request, handler: Handler) -> web.StreamResponse:
    if (
        request.method in {"POST", "DELETE"}
        and request.headers.get("Sec-Fetch-Site", "").strip().lower() == "cross-site"
    ):
        raise _http_json_error(403, "Cross-site state-changing requests are forbidden.")
    return await handler(request)


class WebTransport:
    def __init__(
        self, cfg: WebConfig, engine: WebEngineProtocol,
        sessions: WebSessionStoreProtocol, timers: WebTimerStoreProtocol, *,
        stats_fn: Callable[[], str], health_fn: Callable[[], PiHealth] = read_pi_health,
        static_dir: Path | None = None, default_tone: Tone = "neutral",
        default_backend: BackendMode = "hybrid",
    ) -> None:
        if default_tone not in _TONES:
            raise ValueError(f"Unsupported default_tone: {default_tone!r}")
        if default_backend not in _BACKENDS:
            raise ValueError(f"Unsupported default_backend: {default_backend!r}")

        self._cfg = cfg
        self._engine = engine
        self._sessions = sessions
        self._timers = timers
        self._stats_fn = stats_fn
        self._health_fn = health_fn
        self._static_dir = static_dir.resolve() if static_dir is not None else None
        self._default_tone: Tone = default_tone
        self._default_backend: BackendMode = default_backend
        # Serialize turns against single-slot llama-server (-np 1)
        self._chat_lock = asyncio.Lock()
        self._lifecycle_lock = asyncio.Lock()
        self._chat_tasks: set[asyncio.Task[object]] = set()
        self._runner: web.AppRunner | None = None

    def build_app(self) -> web.Application:
        max_body = max(64 * 1024, self._cfg.max_message_chars * 8)
        app = web.Application(client_max_size=max_body, middlewares=[_csrf_middleware])
        app.on_response_prepare.append(_add_security_headers)
        app.on_shutdown.append(self._on_shutdown)
        app.router.add_post("/api/chat", self._handle_chat)
        app.router.add_get("/api/timers", self._handle_list_timers)
        app.router.add_delete("/api/timers/{name:[^/]+}", self._handle_delete_timer)
        app.router.add_post("/api/reset", self._handle_reset)
        app.router.add_get("/api/stats", self._handle_stats)
        app.router.add_get("/api/health", self._handle_health)
        for route_path in _STATIC_ASSETS:
            app.router.add_get(route_path, self._handle_static)
        return app

    async def _on_shutdown(self, _app: web.Application) -> None:
        tasks = [task for task in self._chat_tasks if not task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def start(self) -> None:
        async with self._lifecycle_lock:
            if self._runner is not None:
                return
            if not _is_loopback_host(self._cfg.host):
                _LOGGER.warning(
                    "WebTransport binding to non-loopback host %r; tailscale expects loopback.",
                    self._cfg.host,
                )
            runner = web.AppRunner(
                self.build_app(), access_log=None, handler_cancellation=True, shutdown_timeout=2.0
            )
            await runner.setup()
            site = web.TCPSite(runner, self._cfg.host, self._cfg.port)
            try:
                await site.start()
            except BaseException:
                await runner.cleanup()
                raise
            self._runner = runner
            _LOGGER.info("Web UI listening on http://%s:%d", self._cfg.host, site.port)

    async def close(self) -> None:
        async with self._lifecycle_lock:
            runner = self._runner
            self._runner = None
            if runner is not None:
                await runner.cleanup()

    async def run(self, *, stop_event: asyncio.Event | None = None) -> None:
        await self.start()
        try:
            await (asyncio.Event() if stop_event is None else stop_event).wait()
        finally:
            await self.close()

    def _parse_session_id(self, data: Mapping[str, object]) -> str:
        if "session_id" not in data:
            return self._cfg.session_id
        raw = data["session_id"]
        if not isinstance(raw, str) or WEB_SESSION_ID_RE.match(raw) is None:
            raise _http_json_error(400, "session_id must match [A-Za-z0-9_.:-]{1,64}.")
        return raw

    def _parse_chat_payload(self, data: Mapping[str, object]) -> _ChatPayload:
        raw_msg = data.get("message")
        if not isinstance(raw_msg, str) or not raw_msg.strip():
            raise _http_json_error(400, "message must be a non-empty string.")
        if len(raw_msg) > self._cfg.max_message_chars:
            raise _http_json_error(
                400, f"message exceeds maximum length of {self._cfg.max_message_chars} chars."
            )
        tone = _parse_choice(data, "tone", _TONES, self._default_tone)
        backend = _parse_choice(data, "backend", _BACKENDS, self._default_backend)
        return _ChatPayload(raw_msg, tone, backend, self._parse_session_id(data))

    async def _handle_chat(self, request: web.Request) -> web.StreamResponse:
        _require_json_content_type(request)
        payload = self._parse_chat_payload(_parse_json_object(await _read_body(request)))

        response = web.StreamResponse(status=200, headers=_SSE_HEADERS)
        disconnected = False

        async def send_event(
            event: str, body: Mapping[str, object], *, suppress_disconnect: bool = False
        ) -> None:
            if not response.prepared:
                return
            if request.transport is None or request.transport.is_closing():
                if not suppress_disconnect:
                    raise _ClientDisconnectedError
                return
            try:
                await response.write(_encode_sse(event, body))
            except ConnectionError as exc:
                if not suppress_disconnect:
                    raise _ClientDisconnectedError from exc

        async def on_token(chunk: str) -> None:
            if chunk:
                await send_event("token", {"text": chunk})

        async def on_filler(kind: FillerKind, filler_tone: Tone) -> None:
            await send_event("status", {"kind": "filler", "filler": kind, "tone": filler_tone})

        async def on_notice(message: str) -> None:
            await send_event("status", {"kind": "notice", "message": message})

        task = asyncio.current_task()
        if task is not None:
            self._chat_tasks.add(task)
        try:
            await response.prepare(request)
            async with self._chat_lock:
                if request.transport is None or request.transport.is_closing():
                    disconnected = True
                    return response
                out = await self._engine.handle_text(
                    payload.message, session_id=payload.session_id, tone=payload.tone,
                    source="web", backend_override=payload.backend,
                    on_token=on_token, on_filler=on_filler, on_notice=on_notice,
                )
                await send_event("done", _done_payload(out))
        except (_ClientDisconnectedError, ConnectionError):
            disconnected = True
            _LOGGER.debug("Web chat client disconnected for session %s.", payload.session_id)
        except asyncio.CancelledError:
            _LOGGER.debug("Web chat cancelled for session %s.", payload.session_id)
            raise
        except Exception:
            _LOGGER.exception(
                "Unhandled error during web chat turn for session %s.", payload.session_id
            )
            await send_event(
                "error", {"error": "Failed to generate reply."}, suppress_disconnect=True
            )
        finally:
            if task is not None:
                self._chat_tasks.discard(task)

        if not disconnected and response.prepared:
            with contextlib.suppress(ConnectionError):
                await response.write_eof()
        return response

    async def _handle_list_timers(self, _request: web.Request) -> web.Response:
        items = [
            {"name": entry.name, "remaining_seconds": rem, "total_seconds": entry.total_seconds}
            for entry, rem in self._timers.list_active()
        ]
        return web.json_response({"timers": items})

    async def _handle_delete_timer(self, request: web.Request) -> web.Response:
        cleaned = " ".join(request.match_info["name"].split())
        if not cleaned:
            raise _http_json_error(400, "Timer name must be non-empty.")
        target = cleaned.casefold()
        matched = next(
            (entry for entry, _ in self._timers.list_active() if entry.name.casefold() == target),
            None,
        )
        if matched is None or (deleted := self._timers.delete(matched.name)) is None:
            raise _http_json_error(404, f"No matching active timer for {cleaned!r}.")
        return web.json_response({"deleted": deleted.name})

    async def _handle_reset(self, request: web.Request) -> web.Response:
        raw_bytes = await _read_body(request)
        if not raw_bytes.strip():
            session_id = self._cfg.session_id
        else:
            _require_json_content_type(request)
            session_id = self._parse_session_id(_parse_json_object(raw_bytes))
        self._sessions.reset(session_id)
        return web.json_response({"reset": session_id})

    async def _handle_stats(self, _request: web.Request) -> web.Response:
        return web.json_response({"report": await asyncio.to_thread(self._stats_fn)})

    async def _handle_health(self, _request: web.Request) -> web.Response:
        health = await asyncio.to_thread(self._health_fn)
        return web.json_response(
            {
                "rss_mb": health.rss_mb,
                "soc_temp_c": health.soc_temp_c,
                "throttled_flags": health.throttled_flags,
                "active_timers": len(self._timers.list_active()),
                "default_tone": self._default_tone,
                "default_backend": self._default_backend,
            }
        )

    async def _handle_static(self, request: web.Request) -> web.Response:
        if self._static_dir is None or (asset := _STATIC_ASSETS.get(request.path)) is None:
            raise web.HTTPNotFound()
        filename, content_type = asset
        body = await asyncio.to_thread(_read_static_asset, self._static_dir, filename)
        if body is None:
            raise web.HTTPNotFound()
        return web.Response(
            body=body, headers={"Content-Type": content_type, "Cache-Control": "no-cache"}
        )
