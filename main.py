from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx
from dotenv import load_dotenv

from core import config, reporting
from core.config import AddressesConfig, AppConfig, PromptsConfig, Tone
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
    "CliArgs",
    "RuntimeBundle",
    "SMTPFactory",
    "build_runtime",
    "main",
    "parse_args",
    "run_console_cli",
    "run_stats_cli",
]

type SMTPFactory = Callable[[str, int, float], SMTPClient]

_REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_CONFIG = _REPO_ROOT / "config/settings.yaml"
_DEFAULT_PROMPTS = _REPO_ROOT / "config/prompts.yaml"
_DEFAULT_COSTS = _REPO_ROOT / "config/model_costs.yaml"
_BACKENDS: dict[str, BackendMode] = {"hybrid": "hybrid", "local": "local", "gemini": "gemini"}
_TONES: dict[str, Tone] = {"neutral": "neutral", "sassy": "sassy"}


@dataclass(frozen=True, slots=True)
class CliArgs:
    text_mode: bool
    stats: bool
    from_date: str | None
    to_date: str | None
    email: bool
    monthly_email: bool
    dev: bool
    debug: bool
    backend: BackendMode
    tone: Tone
    session_id: str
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
    mode.add_argument("--stats", action="store_true", help="Print telemetry and cost statistics")
    mode.add_argument("--monthly-email", action="store_true", help="Send monthly report if due")
    parser.add_argument("--from-date", default=None, help="Filter stats from ISO date/timestamp")
    parser.add_argument("--to-date", default=None, help="Filter stats before ISO date/timestamp")
    parser.add_argument("--email", action="store_true", help="Email the --stats report")
    parser.add_argument("--dev", action="store_true", help="Use dev_ telemetry and log files")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging")
    parser.add_argument("--backend", choices=tuple(_BACKENDS), default="hybrid")
    parser.add_argument("--tone", choices=tuple(_TONES), default="neutral")
    parser.add_argument("--session-id", default="local")
    parser.add_argument("--config", type=Path, default=_DEFAULT_CONFIG)
    parser.add_argument("--prompts", type=Path, default=_DEFAULT_PROMPTS)
    parser.add_argument("--costs", type=Path, default=_DEFAULT_COSTS)

    ns = parser.parse_args(list(argv) if argv is not None else None)
    stats = bool(ns.stats)
    email = bool(ns.email)
    monthly_email = bool(ns.monthly_email)
    dev = bool(ns.dev)
    from_date = str(ns.from_date) if ns.from_date is not None else None
    to_date = str(ns.to_date) if ns.to_date is not None else None
    session_id = str(ns.session_id).strip()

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
    if not session_id:
        parser.error("--session-id must be non-empty.")

    return CliArgs(
        text_mode=bool(ns.text_mode),
        stats=stats,
        from_date=from_date,
        to_date=to_date,
        email=email,
        monthly_email=monthly_email,
        dev=dev,
        debug=bool(ns.debug),
        backend=_BACKENDS[str(ns.backend)],
        tone=_TONES[str(ns.tone)],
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
    out = write_stdout if output_fn is None else output_fn
    addresses = config.load_addresses(cfg.addresses)
    async with build_runtime(
        cfg,
        prompts,
        addresses,
        dev=args.dev,
        http_client=http_client,
    ) as rt:
        prefix_tok = await rt.engine.warmup_prefix_tokens()
        if prefix_tok is None and args.backend != "gemini":
            out(f"[warning] Local llama-server at {cfg.llm.base_url} is not reachable yet.\n")

        def render_stats() -> str:
            rt.telemetry.flush()
            _, body = _build_stats_report(cfg, costs, dev=args.dev)
            return body

        await ConsoleTransport(
            rt.engine,
            rt.sessions,
            rt.timers,
            stats_fn=render_stats,
            session_id=args.session_id,
            tone=args.tone,
            backend=args.backend,
            input_fn=input_fn,
            output_fn=out,
        ).run()
        return 0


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
    cfg = config.load_config(args.config_path)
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

        if args.text_mode:
            prompts = config.load_prompts(args.prompts_path)
            costs = reporting.load_model_costs(args.costs_path)
            try:
                return asyncio.run(run_console_cli(args, cfg, prompts, costs, output_fn=output_fn))
            except KeyboardInterrupt:
                output_fn("\n")
                return 0

        output_fn("Voice mode is not wired yet. Run with --text for interactive console chat.\n")
        return 2
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    raise SystemExit(main())
