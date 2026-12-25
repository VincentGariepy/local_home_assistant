from __future__ import annotations

import asyncio
import contextlib
import math
import queue
import sys
import threading
from collections.abc import Awaitable, Callable, Mapping

from core.config import Tone
from core.engine import AssistantEngine, BackendMode, FillerKind
from core.logging_config import format_routing_trace
from core.session import SessionStore
from tools.timer_tool import TimerManager

__all__ = ["AsyncInputFn", "ConsoleTransport", "OutputFn", "StatsFn", "write_stdout"]

type AsyncInputFn = Callable[[str], Awaitable[str | None]]
type OutputFn = Callable[[str], None]
type StatsFn = Callable[[], str]
type _PromptRequest = tuple[str, asyncio.AbstractEventLoop, asyncio.Future[str | None]]

_TONES: dict[str, Tone] = {"neutral": "neutral", "sassy": "sassy"}
_BACKENDS: dict[str, BackendMode] = {"hybrid": "hybrid", "local": "local", "gemini": "gemini"}
_FILLER_LABELS: dict[FillerKind, str] = {
    "tier3": "Thinking carefully...",
    "tier4": "Asking Gemini...",
    "tool": "Checking...",
}
_HELP_TEXT = (
    "Commands:\n"
    "  /tone [neutral|sassy]           Show or switch persona tone\n"
    "  /backend [hybrid|local|gemini]  Show or switch routing backend\n"
    "  /stats                          Show telemetry stats report\n"
    "  /reset                          Clear current conversation history\n"
    "  /help                           Show this help message\n"
    "  /quit (or /exit)                Exit console chat\n"
)


def _resolve_future(fut: asyncio.Future[str | None], value: str | None) -> None:
    if not fut.done():
        fut.set_result(value)


def _fail_future(fut: asyncio.Future[str | None], exc: Exception) -> None:
    if not fut.done():
        fut.set_exception(exc)


class _StdinReader:
    # Dedicated daemon thread avoids asyncio.to_thread hanging shutdown_default_executor on Ctrl-C
    def __init__(self) -> None:
        self._queue: queue.Queue[_PromptRequest] = queue.Queue()
        self._thread: threading.Thread | None = None

    def _worker(self) -> None:
        while True:
            prompt, loop, fut = self._queue.get()
            if fut.done():
                continue
            try:
                line: str | None = input(prompt)
            except EOFError:
                line = None
            except Exception as exc:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_fail_future, fut, exc)
                continue
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_resolve_future, fut, line)

    async def readline(self, prompt: str) -> str | None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, name="console-stdin", daemon=True)
            self._thread.start()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str | None] = loop.create_future()
        self._queue.put((prompt, loop, fut))
        return await fut


_STDIN_READER = _StdinReader()


def write_stdout(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


class ConsoleTransport:
    def __init__(
        self,
        engine: AssistantEngine,
        sessions: SessionStore,
        timers: TimerManager,
        *,
        stats_fn: StatsFn | None = None,
        session_id: str = "local",
        tone: Tone = "neutral",
        backend: BackendMode = "hybrid",
        input_fn: AsyncInputFn | None = None,
        output_fn: OutputFn | None = None,
        alarm_poll_interval_s: float = 0.25,
    ) -> None:
        cleaned_session = session_id.strip()
        if not cleaned_session:
            raise ValueError("session_id must be non-empty.")
        if tone not in _TONES:
            raise ValueError(f"Unsupported tone: {tone!r}")
        if backend not in _BACKENDS:
            raise ValueError(f"Unsupported backend: {backend!r}")
        if (
            isinstance(alarm_poll_interval_s, bool)
            or not math.isfinite(alarm_poll_interval_s)
            or alarm_poll_interval_s <= 0.0
        ):
            raise ValueError("alarm_poll_interval_s must be finite and > 0.")

        self._engine = engine
        self._sessions = sessions
        self._timers = timers
        self._stats_fn = stats_fn
        self._session_id = cleaned_session
        self._tone: Tone = tone
        self._backend: BackendMode = backend
        self._input: AsyncInputFn = _STDIN_READER.readline if input_fn is None else input_fn
        self._out: OutputFn = write_stdout if output_fn is None else output_fn
        self._alarm_poll_interval_s = alarm_poll_interval_s

    async def run(self) -> None:
        self._out(
            "Local Home Assistant (console mode)\n"
            f"Mode: {self._backend} | Tone: {self._tone} | Session: {self._session_id} "
            "| Type /help for commands\n"
        )
        alarm_task = asyncio.create_task(self._poll_alarms())
        try:
            while True:
                raw = await self._input(f"\n[{self._tone}|{self._backend}] you> ")
                if raw is None:
                    break
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("/"):
                    if not self._handle_command(line):
                        break
                    continue
                await self._run_turn(line)
        finally:
            alarm_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await alarm_task

    async def _poll_alarms(self) -> None:
        while True:
            for entry in self._timers.pop_expired():
                self._out(f"\n[ALARM] Timer '{entry.name}' finished!\n")
            await asyncio.sleep(self._alarm_poll_interval_s)

    def _handle_command(self, line: str) -> bool:
        parts = line.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("/quit", "/exit"):
            if args:
                self._out(f"Usage: {cmd}\n")
                return True
            return False
        if cmd == "/help":
            self._out("Usage: /help\n" if args else _HELP_TEXT)
        elif cmd == "/tone":
            self._tone = self._switch_option("tone", self._tone, args, _TONES)
        elif cmd == "/backend":
            self._backend = self._switch_option("backend", self._backend, args, _BACKENDS)
        elif cmd == "/reset":
            if args:
                self._out("Usage: /reset\n")
            else:
                self._sessions.reset(self._session_id)
                self._out("Session reset.\n")
        elif cmd == "/stats":
            if args:
                self._out("Usage: /stats\n")
            else:
                text = "Stats are unavailable.\n" if self._stats_fn is None else self._stats_fn()
                self._out(text)
        else:
            self._out("Unknown command. Type /help for options.\n")
        return True

    def _switch_option[T: str](
        self, name: str, current: T, args: list[str], choices: Mapping[str, T]
    ) -> T:
        if not args:
            self._out(f"Current {name}: {current} (options: {', '.join(choices)})\n")
            return current
        if len(args) == 1 and (selected := choices.get(args[0].lower())) is not None:
            self._out(f"{name.capitalize()} set to {selected}.\n")
            return selected
        self._out(f"Usage: /{name} [{'|'.join(choices)}]\n")
        return current

    async def _run_turn(self, text: str) -> None:
        reply_open = False
        saw_token = False
        last_char = "\n"

        def flush_reply() -> None:
            nonlocal reply_open, last_char
            if reply_open:
                if last_char != "\n":
                    self._out("\n")
                    last_char = "\n"
                reply_open = False

        def on_token(token: str) -> None:
            nonlocal reply_open, saw_token, last_char
            if not token:
                return
            saw_token = True
            if not reply_open:
                self._out("assistant> ")
                reply_open = True
            self._out(token)
            last_char = token[-1]

        def on_filler(kind: FillerKind, _tone: Tone) -> None:
            flush_reply()
            self._out(f"[filler:{kind}] {_FILLER_LABELS[kind]}\n")

        def on_notice(notice: str) -> None:
            flush_reply()
            self._out(f"[notice] {notice}\n")

        result = await self._engine.handle_text(
            text,
            session_id=self._session_id,
            tone=self._tone,
            source="console",
            backend_override=self._backend,
            on_token=on_token,
            on_filler=on_filler,
            on_notice=on_notice,
        )
        if not saw_token and result.text:
            on_token(result.text)
        flush_reply()
        self._out(f"{format_routing_trace(result.telemetry)}\n")
        if result.stopped:
            self._out("[stopped — session closed]\n")
        elif result.ended_chat:
            self._out("[session closed — next message starts fresh]\n")
