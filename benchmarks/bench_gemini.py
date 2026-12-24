from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import get_args

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks._common import (
    GEMINI_TOOL_DECLARATIONS,
    JsonMap,
    build_system_prompt,
    clip_preview,
    parse_literal,
    saved_location_keys,
)
from core.config import (
    AppConfig,
    PromptsConfig,
    ThinkingLevel,
    load_config,
    load_prompts,
)
from core.llm_client import (
    ContextOverflowError,
    GeminiClient,
    LLMError,
    LLMResponse,
    ToolCallRequest,
)
from tools.search_tool import BraveSearchProvider, SearchTool

_THINKING_LEVELS: tuple[ThinkingLevel, ...] = get_args(ThinkingLevel)
_THINKING_PROMPTS: tuple[tuple[str, str], ...] = (
    ("winter_tires", "Briefly explain why winter tires grip better in freezing weather."),
    ("drive_eta", "I leave Montreal at 2:15 PM for 145 km at 90 km/h. Roughly when do I arrive?"),
)
_SEARCH_PROMPT = "Search the web for the latest Debian stable release codename and summarize it."
_SYNTHETIC_SEARCH = "Debian 13 (Trixie) is the current Debian stable release with Linux 6.12+ LTS."


@dataclass(frozen=True, slots=True)
class LevelOutcome:
    level: ThinkingLevel
    prompt_id: str
    ttft_ms: float
    elapsed_ms: float
    out_tokens: int | None
    think_tokens: int | None
    words: int
    sentences: int
    leaked_thoughts: int
    unsupported: bool
    preview: str


@dataclass(frozen=True, slots=True)
class ToolLoopOutcome:
    source: str
    called_tools: tuple[str, ...]
    has_thought_signature: bool
    turn1_ttft_ms: float
    turn2_ttft_ms: float
    passed: bool
    preview: str


@dataclass(frozen=True, slots=True)
class CrossBackendOutcome:
    clean_ok: bool
    needs_skip_validator: bool
    skip_ok: bool | None
    ttft_ms: float
    note: str
    preview: str


@dataclass(frozen=True, slots=True)
class CliArgs:
    model: str
    levels: tuple[ThinkingLevel, ...]
    no_brave: bool
    json_out: Path | None


def _preview_result(result: LLMResponse) -> str:
    if text := result.text.strip():
        return clip_preview(text)
    if result.tool_calls:
        return clip_preview(f"tool:{','.join(call.name for call in result.tool_calls)}")
    return ""


def _has_thought_signature(result: LLMResponse) -> bool:
    return any("thoughtSignature" in part for part in result.gemini_raw_parts)


def _web_search_query(call: ToolCallRequest) -> str | None:
    if not isinstance(call.arguments, dict):
        return None
    raw = call.arguments.get("query")
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _is_cross_backend_400(exc: LLMError) -> bool:
    return (
        not isinstance(exc, ContextOverflowError)
        and exc.status_code == 400
        and exc.reason != "invalid_api_key"
    )


def _select_active_level(
    outcomes: list[LevelOutcome],
    configured: ThinkingLevel,
    requested: tuple[ThinkingLevel, ...],
) -> ThinkingLevel:
    supported = [o.level for o in outcomes if not o.unsupported]
    if configured in supported:
        return configured
    return supported[0] if supported else requested[0]


@dataclass(slots=True)
class GeminiRunner:
    http: httpx.AsyncClient
    cfg: AppConfig
    prompts: PromptsConfig
    model: str
    location_keys: tuple[str, ...] = ()
    search_tool: SearchTool | None = None

    async def stream(
        self, contents: list[JsonMap], level: ThinkingLevel, *, with_tools: bool
    ) -> LLMResponse:
        system_text = build_system_prompt(
            self.prompts, "neutral", location_keys=self.location_keys
        )
        client = GeminiClient(
            self.http, replace(self.cfg.gemini, model_name=self.model, thinking_level=level)
        )
        declarations = GEMINI_TOOL_DECLARATIONS if with_tools else ()
        return await client.stream_chat(system_text, contents, declarations)

    async def _execute_tool_call(self, call: ToolCallRequest) -> tuple[str, bool]:
        if call.name == "web_search":
            query = _web_search_query(call)
            if query is None:
                return "Error: missing required 'query' argument for web_search.", False
            if self.search_tool is not None:
                try:
                    return await self.search_tool.run(query), True
                except ValueError as exc:
                    return f"Error: {exc}", False
            return _SYNTHETIC_SEARCH, True
        return f"Synthetic result for {call.name}: ok.", True

    async def run_level_sweep(self, levels: tuple[ThinkingLevel, ...]) -> list[LevelOutcome]:
        outcomes: list[LevelOutcome] = []
        for level in levels:
            for prompt_id, prompt in _THINKING_PROMPTS:
                contents: list[JsonMap] = [{"role": "user", "parts": [{"text": prompt}]}]
                try:
                    result = await self.stream(contents, level, with_tools=False)
                except LLMError as exc:
                    if (
                        isinstance(exc, ContextOverflowError)
                        or exc.status_code != 400
                        or exc.reason != "thinking_config"
                    ):
                        raise
                    outcomes.append(
                        LevelOutcome(
                            level=level, prompt_id=prompt_id, ttft_ms=0.0, elapsed_ms=0.0,
                            out_tokens=None, think_tokens=None, words=0, sentences=0,
                            leaked_thoughts=0, unsupported=True,
                            preview="HTTP 400: thinking level unsupported",
                        )
                    )
                    break
                text = result.text.strip()
                sentences = len([s for s in re.split(r"[.!?]+", text) if s.strip()])
                outcomes.append(
                    LevelOutcome(
                        level=level, prompt_id=prompt_id, ttft_ms=result.ttft_ms,
                        elapsed_ms=result.elapsed_ms, out_tokens=result.completion_tokens,
                        think_tokens=result.thinking_tokens, words=len(text.split()),
                        sentences=sentences, leaked_thoughts=result.leaked_thoughts,
                        unsupported=False, preview=clip_preview(text, limit=50),
                    )
                )
        return outcomes

    async def run_tool_loop(self, level: ThinkingLevel) -> ToolLoopOutcome:
        source = "brave" if self.search_tool is not None else "synthetic"
        contents: list[JsonMap] = [{"role": "user", "parts": [{"text": _SEARCH_PROMPT}]}]
        first = await self.stream(contents, level, with_tools=True)
        has_sig = _has_thought_signature(first)
        if not first.tool_calls:
            return ToolLoopOutcome(
                source=source, called_tools=(), has_thought_signature=has_sig,
                turn1_ttft_ms=first.ttft_ms, turn2_ttft_ms=0.0, passed=False,
                preview=_preview_result(first),
            )
        response_parts: list[JsonMap] = []
        tool_ok = True
        for call in first.tool_calls:
            output, ok = await self._execute_tool_call(call)
            tool_ok = tool_ok and ok
            response_parts.append(
                {"functionResponse": {"name": call.name, "response": {"result": output}}}
            )
        # Gemini REST requires raw model parts echoed verbatim and one functionResponse per call
        contents.append({"role": "model", "parts": list(first.gemini_raw_parts)})
        contents.append({"role": "user", "parts": response_parts})
        second = await self.stream(contents, level, with_tools=True)
        called_names = tuple(call.name for call in first.tool_calls)
        has_valid_search = any(
            call.name == "web_search" and _web_search_query(call) is not None
            for call in first.tool_calls
        )
        passed = (
            has_valid_search
            and tool_ok
            and bool(second.text.strip())
            and second.leaked_thoughts == 0
        )
        return ToolLoopOutcome(
            source=source, called_tools=called_names,
            has_thought_signature=has_sig, turn1_ttft_ms=first.ttft_ms,
            turn2_ttft_ms=second.ttft_ms, passed=passed, preview=_preview_result(second),
        )

    async def run_cross_backend(self, level: ThinkingLevel) -> CrossBackendOutcome:
        turn1_model: JsonMap = {"text": "It is four degrees and cloudy in Montreal right now."}
        history: list[JsonMap] = [
            {"role": "user", "parts": [{"text": "How is the weather in Montreal today?"}]},
            {"role": "model", "parts": [turn1_model]},
            {"role": "user", "parts": [{"text": "Should I wear a warm coat for a 20-min walk?"}]},
        ]
        try:
            first = await self.stream(history, level, with_tools=True)
            clean_ok = bool(first.text.strip() or first.tool_calls) and first.leaked_thoughts == 0
            note = (
                "Clean text history accepted without thoughtSignature."
                if clean_ok
                else f"Empty reply or leaked thoughts ({first.leaked_thoughts})."
            )
            return CrossBackendOutcome(
                clean_ok=clean_ok, needs_skip_validator=False, skip_ok=None,
                ttft_ms=first.ttft_ms, note=note, preview=_preview_result(first),
            )
        except LLMError as exc:
            if not _is_cross_backend_400(exc):
                raise
        turn1_model["thoughtSignature"] = "skip_thought_signature_validator"
        try:
            retry = await self.stream(history, level, with_tools=True)
        except LLMError as exc:
            if not _is_cross_backend_400(exc):
                raise
            return CrossBackendOutcome(
                clean_ok=False, needs_skip_validator=True, skip_ok=False, ttft_ms=0.0,
                note="HTTP 400 on clean history; skip_thought_signature_validator also rejected.",
                preview="HTTP 400",
            )
        skip_ok = bool(retry.text.strip() or retry.tool_calls) and retry.leaked_thoughts == 0
        note = (
            "HTTP 400 on clean history; skip_thought_signature_validator succeeded."
            if skip_ok
            else f"HTTP 400 on clean history; retry failed (leaks={retry.leaked_thoughts})."
        )
        return CrossBackendOutcome(
            clean_ok=False, needs_skip_validator=True, skip_ok=skip_ok,
            ttft_ms=retry.ttft_ms, note=note, preview=_preview_result(retry),
        )


def _print_report(
    model: str, levels: list[LevelOutcome], loop: ToolLoopOutcome, cross: CrossBackendOutcome
) -> None:
    print(f"\nGemini Benchmark ({model})")
    header = (
        f"{'Level':<8} {'Prompt':<13} {'TTFT':>7} {'Total':>7} "
        f"{'Out':>5} {'Thk':>5} {'Leak':>4} {'W/S':>6}  Preview"
    )
    print(f"{header}\n{'-' * len(header)}")
    for outcome in levels:
        out_str = "?" if outcome.out_tokens is None else str(outcome.out_tokens)
        thk_str = "?" if outcome.think_tokens is None else str(outcome.think_tokens)
        ws_str = "N/A" if outcome.unsupported else f"{outcome.words}/{outcome.sentences}"
        print(
            f"{outcome.level:<8} {outcome.prompt_id:<13} {outcome.ttft_ms:5.0f}ms "
            f"{outcome.elapsed_ms:5.0f}ms {out_str:>5} {thk_str:>5} "
            f"{outcome.leaked_thoughts:>4} {ws_str:>6}  {outcome.preview}"
        )
    tools_str = ",".join(loop.called_tools) if loop.called_tools else "none"
    print(
        f"\nTool Loop ({loop.source}): {'PASS' if loop.passed else 'FAIL'} | "
        f"tools={tools_str} sig={loop.has_thought_signature} "
        f"t1={loop.turn1_ttft_ms:.0f}ms t2={loop.turn2_ttft_ms:.0f}ms\n  Reply: {loop.preview}"
    )
    print(
        f"\nCross-Backend (LFM3 -> Gemini): clean_ok={cross.clean_ok} "
        f"needs_skip_validator={cross.needs_skip_validator} skip_ok={cross.skip_ok} "
        f"ttft={cross.ttft_ms:.0f}ms\n  Note:  {cross.note}\n  Reply: {cross.preview}"
    )


def _parse_args(cfg: AppConfig) -> CliArgs:
    parser = argparse.ArgumentParser(description="Benchmark native Gemini REST streaming & tools.")
    parser.add_argument("--model", default=cfg.gemini.model_name)
    parser.add_argument(
        "--levels", nargs="+", default=["MINIMAL", "LOW"], choices=_THINKING_LEVELS
    )
    parser.add_argument("--no-brave", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    ns = parser.parse_args()
    return CliArgs(
        model=str(ns.model),
        levels=tuple(parse_literal(level, _THINKING_LEVELS, "--levels") for level in ns.levels),
        no_brave=bool(ns.no_brave),
        json_out=Path(ns.json_out) if ns.json_out is not None else None,
    )


async def _run_async(args: CliArgs, cfg: AppConfig, prompts: PromptsConfig) -> None:
    brave_key = None if args.no_brave else (os.environ.get("BRAVE_API_KEY", "").strip() or None)
    location_keys = saved_location_keys(cfg.addresses)
    async with httpx.AsyncClient() as http:
        if not GeminiClient(http, replace(cfg.gemini, model_name=args.model)).is_configured:
            sys.exit(
                "Error: Gemini API key required "
                "(set GOOGLE_AI_KEY, GEMINI_API_KEY, or GOOGLE_API_KEY)."
            )
        search_tool = (
            SearchTool.from_config(
                BraveSearchProvider(http, cfg.search, api_key=brave_key), cfg.search
            )
            if brave_key
            else None
        )
        runner = GeminiRunner(
            http=http,
            cfg=cfg,
            prompts=prompts,
            model=args.model,
            location_keys=location_keys,
            search_tool=search_tool,
        )
        levels = await runner.run_level_sweep(args.levels)
        active_level = _select_active_level(levels, cfg.gemini.thinking_level, args.levels)
        loop = await runner.run_tool_loop(active_level)
        cross = await runner.run_cross_backend(active_level)

    _print_report(args.model, levels, loop, cross)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "model": args.model,
            "levels": [asdict(outcome) for outcome in levels],
            "tool_loop": asdict(loop),
            "cross_backend": asdict(cross),
        }
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    cfg = load_config()
    prompts = load_prompts()
    args = _parse_args(cfg)
    asyncio.run(_run_async(args, cfg, prompts))


if __name__ == "__main__":
    main()
