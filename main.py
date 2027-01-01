from __future__ import annotations

import argparse
import asyncio
import signal
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx
from dotenv import load_dotenv

from core import config, reporting
from core.config import WEB_SESSION_ID_RE, AddressesConfig, AppConfig, PromptsConfig, Tone
from core.engine import AssistantEngine, BackendMode
from core.llm_client import GeminiClient, LocalLlamaClient
from core.logging_config import configure_logging
from core.reporting import ModelCost, SMTPClient
from core.session import SessionStore
from core.telemetry import TelemetryWriter
from tools.calc_tool import calculate_tool_spec
from tools.places_tools import PlacesClient
from tools.registry import ToolRegistry
from tools.search_tool import BraveSearchProvider, SearchTool
from tools.session_tools import session_tool_specs
from tools.timer_tool import TimerManager
from tools.weather_tools import WeatherClient
from transports.console import AsyncInputFn, ConsoleTransport, OutputFn, write_stdout

__all__ = [
    "DEFAULT_WEB_UI_DIR",
    "CliArgs",
    "RuntimeBundle",
    "SMTPFactory",
    "anchor_config_paths",
    "build_runtime",
    "main",
    "parse_args",
    "run_console_cli",
    "run_stats_cli",
    "run_voice_cli",
    "run_web_cli",
]

type SMTPFactory = Callable[[str, int, float], SMTPClient]

_REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_WEB_UI_DIR = _REPO_ROOT / "transports/web_ui"
_DEFAULT_CONFIG = _REPO_ROOT / "config/settings.yaml"
_DEFAULT_PROMPTS = _REPO_ROOT / "config/prompts.yaml"
_DEFAULT_COSTS = _REPO_ROOT / "config/model_costs.yaml"
_BACKENDS: dict[str, BackendMode] = {"hybrid": "hybrid", "local": "local", "gemini": "gemini"}
_TONES: dict[str, Tone] = {"neutral": "neutral", "sassy": "sassy"}


def _anchor_path(raw: str, root: Path = _REPO_ROOT) -> str:
    path = Path(raw)
    return raw if path.is_absolute() else str(root / path)


def anchor_config_paths(cfg: AppConfig, root: Path = _REPO_ROOT) -> AppConfig:
    audio_cfg = replace(
        cfg.audio,
        alarm_sound_path=_anchor_path(cfg.audio.alarm_sound_path, root),
        fillers_dir=_anchor_path(cfg.audio.fillers_dir, root),
    )
    wake_cfg = replace(
        cfg.wake_words,
        models_dir=_anchor_path(cfg.wake_words.models_dir, root),
        entries=tuple(
            replace(entry, model_path=_anchor_path(entry.model_path, root))
            for entry in cfg.wake_words.entries
        ),
    )
    telemetry_cfg = replace(
        cfg.telemetry,
        logs_dir=_anchor_path(cfg.telemetry.logs_dir, root),
        tmpfs_dir=_anchor_path(cfg.telemetry.tmpfs_dir, root),
    )
    return replace(cfg, audio=audio_cfg, wake_words=wake_cfg, telemetry=telemetry_cfg)


@dataclass(frozen=True, slots=True)
class CliArgs:
    text_mode: bool
    web_mode: bool
    no_web: bool
    stats: bool
    from_date: str | None
    to_date: str | None
    email: bool
    monthly_email: bool
    dev: bool
    debug: bool
    backend: BackendMode
    tone: Tone
    session_id: str | None
    config_path: Path
    prompts_path: Path
    costs_path: Path


@dataclass(slots=True)
class RuntimeBundle:
    engine: AssistantEngine
    sessions: SessionStore
    timers: TimerManager
    registry: ToolRegistry
    telemetry: TelemetryWriter
    http_client: httpx.AsyncClient

    async def aclose(self) -> None:
        try:
            await self.http_client.aclose()
        finally:
            self.telemetry.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.aclose()


def parse_args(argv: Sequence[str] | None = None) -> CliArgs:
    parser = argparse.ArgumentParser(description="Local Home Assistant CLI")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--text",
        "--no_audio",
        dest="text_mode",
        action="store_true",
        help="Run interactive console chat",
    )
    mode.add_argument(
        "--web",
        dest="web_mode",
        action="store_true",
        help="Run standalone mobile web UI server",
    )
    mode.add_argument("--stats", action="store_true", help="Print telemetry and cost statistics")
    mode.add_argument("--monthly-email", action="store_true", help="Send monthly report if due")
    parser.add_argument(
        "--no-web",
        action="store_true",
        help="Disable co-hosted web UI in voice mode",
    )
    parser.add_argument("--from-date", default=None, help="Filter stats from ISO date/timestamp")
    parser.add_argument("--to-date", default=None, help="Filter stats before ISO date/timestamp")
    parser.add_argument("--email", action="store_true", help="Email the --stats report")
    parser.add_argument("--dev", action="store_true", help="Use dev_ telemetry and log files")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    parser.add_argument("--backend", choices=tuple(_BACKENDS), default="hybrid")
    parser.add_argument("--tone", choices=tuple(_TONES), default=None)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--prompts", type=Path, default=_DEFAULT_PROMPTS)
    parser.add_argument("--costs", type=Path, default=_DEFAULT_COSTS)

    ns = parser.parse_args(list(argv) if argv is not None else None)
    text_mode = bool(ns.text_mode)
    web_mode = bool(ns.web_mode)
    no_web = bool(ns.no_web)
    stats = bool(ns.stats)
    email = bool(ns.email)
    monthly_email = bool(ns.monthly_email)
    dev = bool(ns.dev)
    from_date = str(ns.from_date) if ns.from_date is not None else None
    to_date = str(ns.to_date) if ns.to_date is not None else None
    raw_session_id = str(ns.session_id) if ns.session_id is not None else None

    if no_web and (web_mode or text_mode or stats or monthly_email):
        parser.error("--no-web only applies to voice mode.")
    if email and not stats:
        parser.error("--email requires --stats.")
    if monthly_email and dev:
        parser.error(
            "--dev cannot be combined with --monthly-email (monthly reports are production-only)."
        )
    if (from_date is not None or to_date is not None) and not stats:
        parser.error("--from-date and --to-date require --stats.")
    if from_date is not None or to_date is not None:
        empty: tuple[str, ...] = ()
        try:
            reporting.filter_by_date(empty, get_timestamp=str, from_date=from_date, to_date=to_date)
        except ValueError as exc:
            parser.error(str(exc))
    if raw_session_id is not None:
        if not raw_session_id.strip():
            parser.error("--session-id must be non-empty.")
        if web_mode and WEB_SESSION_ID_RE.match(raw_session_id) is None:
            parser.error("--session-id must match [A-Za-z0-9_.:-]{1,64}.")
        session_id: str | None = raw_session_id if web_mode else raw_session_id.strip()
    else:
        session_id = None if web_mode else "local"
    if ns.tone is not None and not (text_mode or web_mode):
        parser.error(
            "--tone requires --text or --web (voice mode selects tone from the wake word)."
        )

    return CliArgs(
        text_mode=text_mode,
        web_mode=web_mode,
        no_web=no_web,
        stats=stats,
        from_date=from_date,
        to_date=to_date,
        email=email,
        monthly_email=monthly_email,
        dev=dev,
        debug=bool(ns.debug),
        backend=_BACKENDS[str(ns.backend)],
        tone=_TONES[str(ns.tone)] if ns.tone is not None else "neutral",
        session_id=session_id,
        config_path=Path(str(ns.config)),
        prompts_path=Path(str(ns.prompts)),
        costs_path=Path(str(ns.costs)),
    )


def build_runtime(
    cfg: AppConfig,
    prompts: PromptsConfig,
    addresses: AddressesConfig,
    *,
    dev: bool = False,
    http_client: httpx.AsyncClient | None = None,
) -> RuntimeBundle:
    client = httpx.AsyncClient() if http_client is None else http_client
    timers = TimerManager()
    places = PlacesClient(client, addresses)
    weather = WeatherClient(client, places)
    search_tool = SearchTool.from_config(BraveSearchProvider(client, cfg.search), cfg.search)
    specs = (
        *timers.tool_specs(),
        places.tool_spec(),
        weather.tool_spec(),
        search_tool.tool_spec(),
        calculate_tool_spec(),
        *session_tool_specs(),
    )
    registry = ToolRegistry(
        specs,
        max_output_tokens=cfg.session.tool_output_max_tokens,
        max_retries=cfg.session.max_tool_retries,
    )
    sessions = SessionStore(cfg.session)
    telemetry = TelemetryWriter(cfg.telemetry, dev=dev)
    engine = AssistantEngine(
        cfg,
        prompts,
        addresses,
        registry,
        sessions,
        LocalLlamaClient(client, cfg.llm),
        gemini_client=GeminiClient(client, cfg.gemini),
        telemetry=telemetry,
    )
    return RuntimeBundle(engine, sessions, timers, registry, telemetry, client)


def _build_stats_report(
    cfg: AppConfig,
    costs: Mapping[str, ModelCost],
    *,
    dev: bool,
    from_date: str | None = None,
    to_date: str | None = None,
) -> tuple[str, str]:
    prefix = "dev_" if dev else ""
    logs_dir = Path(cfg.telemetry.logs_dir)
    tmpfs_dir = Path(cfg.telemetry.tmpfs_dir)
    turns = reporting.load_jsonl_turns(logs_dir / f"{prefix}turns.jsonl", tmpfs_dir=tmpfs_dir)
    errors = reporting.load_jsonl_errors(logs_dir / f"{prefix}errors.jsonl", tmpfs_dir=tmpfs_dir)

    if from_date is not None or to_date is not None:
        turns = reporting.filter_by_date(
            turns,
            get_timestamp=lambda turn: turn.timestamp,
            from_date=from_date,
            to_date=to_date,
        )
        errors = reporting.filter_by_date(
            errors,
            get_timestamp=lambda err: err.timestamp,
            from_date=from_date,
            to_date=to_date,
        )

    base = "Local Home Assistant Stats (dev)" if dev else "Local Home Assistant Stats"
    date_span = f" [{from_date or '...'} -> {to_date or '...'}]"
    title = f"{base}{date_span}" if (from_date is not None or to_date is not None) else base
    report = reporting.compute_stats(turns, errors, costs)
    return title, reporting.format_stats_report(report, title=title)


def run_stats_cli(
    args: CliArgs,
    cfg: AppConfig,
    costs: Mapping[str, ModelCost],
    *,
    output_fn: OutputFn = write_stdout,
    smtp_factory: SMTPFactory | None = None,
) -> int:
    cfg = anchor_config_paths(cfg)
    title, body = _build_stats_report(
        cfg,
        costs,
        dev=args.dev,
        from_date=args.from_date,
        to_date=args.to_date,
    )
    output_fn(body)
    if args.email:
        attachment = (
            "assistant_dev_stats_report.txt" if args.dev else "assistant_stats_report.txt"
        )
        if smtp_factory is None:
            reporting.send_email_report(
                cfg.telemetry,
                subject=title,
                body=body,
                attachment_name=attachment,
            )
        else:
            reporting.send_email_report(
                cfg.telemetry,
                subject=title,
                body=body,
                attachment_name=attachment,
                smtp_factory=smtp_factory,
            )
        output_fn(f"Emailed report to {cfg.telemetry.email_to}.\n")
    return 0


@contextmanager
def _signal_stop_event(loop: asyncio.AbstractEventLoop) -> Iterator[asyncio.Event]:
    stop_event = asyncio.Event()
    installed: list[signal.Signals] = []
    # Loop signal handlers fail in non-main threads or on unsupported event loops.
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError, RuntimeError, ValueError):
            loop.add_signal_handler(sig, stop_event.set)
            installed.append(sig)
    try:
        yield stop_event
    finally:
        for sig in installed:
            with suppress(NotImplementedError, RuntimeError, ValueError):
                loop.remove_signal_handler(sig)


async def _warmup_local_prefix(
    engine: AssistantEngine,
    cfg: AppConfig,
    backend: BackendMode,
    out: OutputFn,
    *,
    tone: Tone = "neutral",
    stop_event: asyncio.Event | None = None,
) -> None:
    prefill_kv = backend != "gemini"
    if stop_event is None:
        prefix_tok = await engine.warmup_prefix_tokens(prefill_kv=prefill_kv, prefill_tone=tone)
    else:
        if stop_event.is_set():
            return
        warmup_task = asyncio.create_task(
            engine.warmup_prefix_tokens(prefill_kv=prefill_kv, prefill_tone=tone)
        )
        stop_task = asyncio.create_task(stop_event.wait())
        try:
            done, _ = await asyncio.wait(
                (warmup_task, stop_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done or stop_event.is_set():
                return
            prefix_tok = warmup_task.result()
        finally:
            for task in (warmup_task, stop_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(warmup_task, stop_task, return_exceptions=True)
    if prefix_tok is None and backend != "gemini":
        out(f"[warning] Local llama-server at {cfg.llm.base_url} is not reachable yet.\n")


def _make_stats_renderer(
    rt: RuntimeBundle,
    cfg: AppConfig,
    costs: Mapping[str, ModelCost],
    *,
    dev: bool,
) -> Callable[[], str]:
    def render_stats() -> str:
        rt.telemetry.flush()
        _, body = _build_stats_report(cfg, costs, dev=dev)
        return body

    return render_stats


async def run_console_cli(
    args: CliArgs,
    cfg: AppConfig,
    prompts: PromptsConfig,
    costs: Mapping[str, ModelCost],
    *,
    input_fn: AsyncInputFn | None = None,
    output_fn: OutputFn | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> int:
    cfg = anchor_config_paths(cfg)
    out = write_stdout if output_fn is None else output_fn
    addresses = config.load_addresses(cfg.addresses)
    async with build_runtime(
        cfg,
        prompts,
        addresses,
        dev=args.dev,
        http_client=http_client,
    ) as rt:
        await _warmup_local_prefix(rt.engine, cfg, args.backend, out, tone=args.tone)
        await ConsoleTransport(
            rt.engine,
            rt.sessions,
            rt.timers,
            stats_fn=_make_stats_renderer(rt, cfg, costs, dev=args.dev),
            session_id=args.session_id or "local",
            tone=args.tone,
            backend=args.backend,
            input_fn=input_fn,
            output_fn=out,
        ).run()
        return 0


async def _reap_web_timers(
    timers: TimerManager,
    out: OutputFn,
    stop_event: asyncio.Event,
    *,
    poll_interval_s: float = 0.5,
) -> None:
    while not stop_event.is_set():
        for entry in timers.pop_expired():
            out(f"[alarm] Timer finished: {entry.name}\n")
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_s)
        except TimeoutError:
            continue


async def run_web_cli(
    args: CliArgs,
    cfg: AppConfig,
    prompts: PromptsConfig,
    costs: Mapping[str, ModelCost],
    *,
    output_fn: OutputFn | None = None,
    http_client: httpx.AsyncClient | None = None,
    static_dir: Path | None = None,
) -> int:
    cfg = anchor_config_paths(cfg)
    out = write_stdout if output_fn is None else output_fn
    loop = asyncio.get_running_loop()
    web_cfg = (
        replace(cfg.web, session_id=args.session_id)
        if args.session_id is not None
        else cfg.web
    )

    with _signal_stop_event(loop) as stop_event:
        from transports.web import WebTransport

        addresses = config.load_addresses(cfg.addresses)
        async with build_runtime(
            cfg,
            prompts,
            addresses,
            dev=args.dev,
            http_client=http_client,
        ) as rt:
            await _warmup_local_prefix(
                rt.engine, cfg, args.backend, out, tone=args.tone, stop_event=stop_event
            )
            if stop_event.is_set():
                return 0

            transport = WebTransport(
                web_cfg,
                rt.engine,
                rt.sessions,
                rt.timers,
                stats_fn=_make_stats_renderer(rt, cfg, costs, dev=args.dev),
                static_dir=DEFAULT_WEB_UI_DIR if static_dir is None else static_dir,
                default_tone=args.tone,
                default_backend=args.backend,
            )
            await transport.start()
            reaper_task: asyncio.Task[None] | None = None
            try:
                if not stop_event.is_set():
                    out(f"Web UI listening on http://{web_cfg.host}:{web_cfg.port}\n")
                    reaper_task = asyncio.create_task(_reap_web_timers(rt.timers, out, stop_event))
                    await stop_event.wait()
            finally:
                if reaper_task is not None:
                    reaper_task.cancel()
                    await asyncio.gather(reaper_task, return_exceptions=True)
                await transport.close()
            return 0


async def run_voice_cli(
    args: CliArgs,
    cfg: AppConfig,
    prompts: PromptsConfig,
    *,
    costs: Mapping[str, ModelCost] | None = None,
    output_fn: OutputFn | None = None,
    http_client: httpx.AsyncClient | None = None,
    static_dir: Path | None = None,
) -> int:
    cfg = anchor_config_paths(cfg)
    out = write_stdout if output_fn is None else output_fn
    loop = asyncio.get_running_loop()
    web_enabled = cfg.web.enabled and not args.no_web
    # Load costs before audio/model startup so config errors fail fast without sync I/O after ALSA.
    loaded_costs: Mapping[str, ModelCost] = (
        (reporting.load_model_costs(args.costs_path) if costs is None else costs)
        if web_enabled
        else {}
    )

    with _signal_stop_event(loop) as stop_event:
        # Load ONNX-backed modules before other audio/transport imports on Pi 5.
        from audio.stt import MoonshineSTT
        from audio.tts import DEFAULT_KOKORO_DIR, create_tts_engine
        from audio.wake_word import WakeWordDetector

        # isort: split
        from audio.device import AudioDevice
        from audio.output import AudioOutputArbitrator
        from transports.voice import VoiceTransport
        from transports.voice_io import VoiceIO
        from transports.voice_support import FillerPlayer, SystemdNotifier

        addresses = config.load_addresses(cfg.addresses)
        async with build_runtime(
            cfg,
            prompts,
            addresses,
            dev=args.dev,
            http_client=http_client,
        ) as rt:
            with MoonshineSTT(cfg.stt) as stt:
                kokoro_dir = _REPO_ROOT / DEFAULT_KOKORO_DIR if cfg.tts.engine == "kokoro" else None
                tts = create_tts_engine(cfg.tts, kokoro_dir=kokoro_dir)
                wake_detector = WakeWordDetector(cfg.wake_words)

                # Yield so pending loop signal callbacks fire before blocking TTS warmup starts.
                await asyncio.sleep(0)
                if stop_event.is_set():
                    return 0
                await asyncio.to_thread(tts.warmup)
                if stop_event.is_set():
                    return 0
                await _warmup_local_prefix(
                    rt.engine, cfg, args.backend, out, stop_event=stop_event
                )
                if stop_event.is_set():
                    return 0

                with AudioDevice(cfg.audio) as device:
                    arbitrator = AudioOutputArbitrator(device)
                    voice_io = VoiceIO(cfg, device, arbitrator, wake_detector, stt, tts)
                    fillers = FillerPlayer(
                        arbitrator,
                        tts,
                        prompts,
                        Path(cfg.audio.fillers_dir),
                        max_clause_chars=cfg.tts.max_clause_chars,
                    )
                    notifier = SystemdNotifier()
                    transport = VoiceTransport(
                        cfg,
                        rt.engine,
                        rt.timers,
                        voice_io,
                        fillers,
                        arbitrator,
                        notifier,
                        session_id=args.session_id or "local",
                        backend=args.backend,
                    )
                    web_transport = None
                    if web_enabled:
                        from transports.web import WebTransport

                        web_transport = WebTransport(
                            cfg.web,
                            rt.engine,
                            rt.sessions,
                            rt.timers,
                            stats_fn=_make_stats_renderer(rt, cfg, loaded_costs, dev=args.dev),
                            static_dir=DEFAULT_WEB_UI_DIR if static_dir is None else static_dir,
                            default_backend=args.backend,
                        )
                        await web_transport.start()
                    try:
                        if web_transport is not None and stop_event.is_set():
                            return 0
                        await transport.run(stop_event=stop_event)
                        # Check health before AudioDevice.__exit__() marks the device stopped.
                        return 0 if voice_io.is_healthy else 1
                    finally:
                        if web_transport is not None:
                            await web_transport.close()


def main(
    argv: Sequence[str] | None = None,
    *,
    output_fn: OutputFn = write_stdout,
    smtp_factory: SMTPFactory | None = None,
    dotenv_path: Path | None = _REPO_ROOT / ".env",
) -> int:
    if dotenv_path is not None:
        load_dotenv(dotenv_path, override=False)
    args = parse_args(argv)
    cfg = anchor_config_paths(config.load_config(args.config_path))
    logger = configure_logging(
        logs_dir=Path(cfg.telemetry.logs_dir),
        debug=args.debug,
        dev=args.dev,
    )
    try:
        if args.monthly_email:
            costs = reporting.load_model_costs(args.costs_path)
            if smtp_factory is None:
                sent = reporting.send_monthly_report_if_due(cfg.telemetry, costs)
            else:
                sent = reporting.send_monthly_report_if_due(
                    cfg.telemetry,
                    costs,
                    smtp_factory=smtp_factory,
                )
            output_fn("Monthly report sent.\n" if sent else "Monthly report already sent.\n")
            return 0

        if args.stats:
            costs = reporting.load_model_costs(args.costs_path)
            return run_stats_cli(
                args,
                cfg,
                costs,
                output_fn=output_fn,
                smtp_factory=smtp_factory,
            )

        prompts = config.load_prompts(args.prompts_path)
        try:
            if args.text_mode:
                costs = reporting.load_model_costs(args.costs_path)
                return asyncio.run(run_console_cli(args, cfg, prompts, costs, output_fn=output_fn))
            if args.web_mode:
                costs = reporting.load_model_costs(args.costs_path)
                return asyncio.run(run_web_cli(args, cfg, prompts, costs, output_fn=output_fn))
            return asyncio.run(run_voice_cli(args, cfg, prompts, output_fn=output_fn))
        except KeyboardInterrupt:
            output_fn("\n")
            return 0
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
