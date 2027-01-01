from __future__ import annotations

import inspect
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

from core.config import AddressesConfig, AppConfig, FewShotExample, PromptsConfig, Tone
from core.llm_client import (
    ContextOverflowError,
    GeminiClient,
    LLMError,
    LLMResponse,
    LLMUnavailableError,
    LocalLlamaClient,
    OnTokenCallback,
    ToolCallRequest,
)
from core.logging_config import format_routing_trace
from core.routing import RoutingCueResult, is_stop_command, parse_routing_cue
from core.session import (
    BackendName,
    SessionStore,
    TurnRecord,
    build_gemini_contents,
    build_openai_messages,
)
from core.telemetry import (
    LOGGER_NAME,
    ErrorTelemetry,
    PiHealth,
    RouteTaken,
    TelemetryWriter,
    ToolCallMetric,
    TurnSource,
    TurnTelemetry,
    read_pi_health,
)
from tools.registry import AttemptTracker, JsonMap, ToolRegistry, ToolResult

__all__ = [
    "AssistantEngine",
    "BackendMode",
    "FillerKind",
    "OnFillerCallback",
    "OnNoticeCallback",
    "TurnOutput",
    "build_dynamic_system_prompt",
    "build_static_system_prompt",
    "build_system_prompt",
]

type BackendMode = Literal["hybrid", "local", "gemini"]
type FillerKind = Literal["tier3", "tier4", "tool"]
type OnFillerCallback = Callable[[FillerKind, Tone], Awaitable[None] | None]
type OnNoticeCallback = Callable[[str], Awaitable[None] | None]

_LOGGER = logging.getLogger(LOGGER_NAME)
_PREVIEW_LIMIT = 80
_LOCAL_UNAVAILABLE_NOTICE = "My local brain is unreachable right now. Please try again in a moment."
_GEMINI_REPLAY_OFFLINE_NOTICE = "Gemini is unreachable right now."
_MUTATED_FAILURE_NOTICE = (
    "I completed the action, but I hit a snag finishing my reply. Please check the result."
)
_WATCHDOG_NOTICE = "I ran out of time thinking about that. Please ask again."
_EMPTY_REPLY_NOTICE = "Sorry, I could not finish that request."


@dataclass(frozen=True, slots=True)
class TurnOutput:
    text: str
    ended_chat: bool
    stopped: bool
    telemetry: TurnTelemetry


@dataclass(slots=True)
class _TurnRun:
    turn_id: str
    started_at: float
    session_id: str
    tone: Tone
    source: TurnSource
    wake_word: str | None
    stt_ms: float | None
    on_token: OnTokenCallback | None
    on_filler: OnFillerCallback | None
    on_notice: OnNoticeCallback | None
    tts_ttfa_fn: Callable[[], float | None] | None = None
    route_taken: RouteTaken = "local_balanced"
    cue_matched: str | None = None
    thinking_enabled: bool = False
    user_text: str = ""
    model_name: str = "none"
    text: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    ttft_ms: float | None = None
    llm_ms: float = 0.0
    tool_calls: list[ToolCallMetric] = field(default_factory=list)
    mutated: bool = False
    ended_chat: bool = False
    stopped: bool = False
    watchdog_tripped: bool = False
    tokens_emitted: bool = False
    emitted_chunks: list[str] = field(default_factory=list)
    gemini_model_parts: tuple[JsonMap, ...] = ()

    def add_response(self, resp: LLMResponse) -> None:
        self.model_name = resp.model_name
        self.prompt_tokens += resp.prompt_tokens
        self.completion_tokens += resp.completion_tokens
        self.thinking_tokens += resp.thinking_tokens
        self.llm_ms += resp.elapsed_ms
        if self.ttft_ms is None:
            self.ttft_ms = resp.ttft_ms
        if resp.watchdog_tripped:
            self.watchdog_tripped = True

    async def emit_token(self, text: str) -> None:
        if not text:
            return
        if text.strip():
            self.tokens_emitted = True
        self.emitted_chunks.append(text)
        if self.on_token is not None:
            await _maybe_await(self.on_token(text))

    async def emit_filler(self, kind: FillerKind) -> None:
        if self.on_filler is not None:
            await _maybe_await(self.on_filler(kind, self.tone))

    async def emit_notice(self, message: str) -> None:
        if self.on_notice is not None and message:
            await _maybe_await(self.on_notice(message))

    def reset_attempt(self, model_name: str) -> None:
        self.model_name = model_name
        self.text = ""
        self.ttft_ms = None
        self.llm_ms = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.thinking_tokens = 0
        self.mutated = False
        self.ended_chat = False
        self.watchdog_tripped = False
        self.tokens_emitted = False
        self.emitted_chunks.clear()
        self.gemini_model_parts = ()
        self.tool_calls.clear()


def _local_now() -> datetime:
    return datetime.now().astimezone()


def _clip_preview(text: str) -> str:
    return " ".join(text.split())[:_PREVIEW_LIMIT]


async def _maybe_await(result: Awaitable[None] | None) -> None:
    if inspect.isawaitable(result):
        await result


def _is_end_chat_only(calls: tuple[ToolCallRequest, ...]) -> bool:
    return bool(calls) and all(call.name == "end_chat" for call in calls)


def _format_openai_call(call: ToolCallRequest) -> JsonMap:
    raw = call.arguments
    args = raw if isinstance(raw, str) else json.dumps(raw, separators=(",", ":"))
    fn: JsonMap = {"name": call.name, "arguments": args}
    return {"id": call.call_id, "type": "function", "function": fn}


def _resolve_route(
    cue: RoutingCueResult, raw_text: str, backend_override: BackendMode
) -> RoutingCueResult:
    if backend_override == "local":
        if cue.tier == "gemini":
            return RoutingCueResult("local_balanced", None, cue.cleaned_text or raw_text.strip())
        return cue
    if backend_override == "gemini":
        if cue.tier == "gemini_replay":
            return cue
        matched = cue.cue_matched if cue.tier == "gemini" else None
        return RoutingCueResult("gemini", matched, cue.cleaned_text or raw_text.strip())
    return cue


def build_static_system_prompt(prompts: PromptsConfig, addresses: AddressesConfig) -> str:
    # Keep messages[0] free of date/tone so llama-server preserves the KV cache across <tools>
    parts = [prompts.base_system]
    if addresses.locations:
        keys = ", ".join(sorted(addresses.locations, key=lambda key: (key != "home_address", key)))
        parts.append(
            "Saved location keys (use these exact keys for home or known people, "
            f"default to home_address): {keys}."
        )
    return "\n".join(parts)


def build_dynamic_system_prompt(
    prompts: PromptsConfig, tone: Tone, *, today: date
) -> str:
    # Date-only (never HH:MM) keeps llama-server's post-tools KV suffix warm across turns
    return f"Today's date is {today.isoformat()}.\n{prompts.system[tone]}"


def build_system_prompt(
    prompts: PromptsConfig, tone: Tone, addresses: AddressesConfig, *, today: date
) -> str:
    static = build_static_system_prompt(prompts, addresses)
    dynamic = build_dynamic_system_prompt(prompts, tone, today=today)
    return f"{static}\n{dynamic}"


class AssistantEngine:
    def __init__(
        self,
        cfg: AppConfig,
        prompts: PromptsConfig,
        addresses: AddressesConfig,
        registry: ToolRegistry,
        sessions: SessionStore,
        local_client: LocalLlamaClient,
        *,
        gemini_client: GeminiClient | None = None,
        telemetry: TelemetryWriter | None = None,
        max_tool_rounds: int = 4,
        now_fn: Callable[[], datetime] = _local_now,
        perf_clock: Callable[[], float] = time.perf_counter,
        health_fn: Callable[[], PiHealth] = read_pi_health,
    ) -> None:
        if max_tool_rounds < 1:
            raise ValueError(f"max_tool_rounds must be >= 1, got {max_tool_rounds}")
        self._cfg = cfg
        self._prompts = prompts
        self._addresses = addresses
        self._registry = registry
        self._sessions = sessions
        self._local_client = local_client
        self._gemini_client = gemini_client
        self._telemetry = telemetry
        self._max_tool_rounds = max_tool_rounds
        self._now_fn = now_fn
        self._perf_clock = perf_clock
        self._health_fn = health_fn

    async def warmup_prefix_tokens(
        self,
        tone: Tone | None = None,
        *,
        prefill_kv: bool = True,
        prefill_tone: Tone | None = None,
    ) -> int | None:
        tones: tuple[Tone, ...] = ("neutral", "sassy") if tone is None else (tone,)
        today = self._now_fn().date()
        static_system = build_static_system_prompt(self._prompts, self._addresses)
        schemas = list(self._registry.openai_schemas())
        counts: list[int] = []
        try:
            for item_tone in tones:
                dynamic_system = build_dynamic_system_prompt(
                    self._prompts, item_tone, today=today
                )
                payload: JsonMap = {
                    "static_system": static_system,
                    "dynamic_system": dynamic_system,
                    "few_shot": [
                        {"user": ex.user, "assistant": ex.assistant}
                        for ex in (self._prompts.sassy_few_shot if item_tone == "sassy" else ())
                    ],
                    "tools": schemas,
                }
                counts.append(
                    await self._local_client.tokenize(
                        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                    )
                )
        except LLMUnavailableError:
            _LOGGER.warning("Prefix token warmup skipped: local llama-server unreachable.")
            return None
        max_count = max(counts)
        self._sessions.static_prefix_tokens = max_count

        if prefill_kv:
            active_prefill_tone: Tone = (
                prefill_tone if prefill_tone is not None else ("neutral" if tone is None else tone)
            )
            prefill_dynamic = build_dynamic_system_prompt(
                self._prompts, active_prefill_tone, today=today
            )
            prefill_few_shot = (
                self._prompts.sassy_few_shot if active_prefill_tone == "sassy" else ()
            )
            # LFM3-1.7B's hybrid recurrent cache only plants checkpoints at role=="user" boundaries:
            # Step 1 checkpoints right after static_system + <tools> so tone switches and midnight
            # rollovers never re-prefill <tools>; Step 2 warms the active tone's dynamic suffix.
            static_prefill_messages = build_openai_messages(static_system, (), ".")
            dynamic_prefill_messages = build_openai_messages(
                static_system,
                (),
                ".",
                dynamic_system=prefill_dynamic,
                few_shot=prefill_few_shot,
            )
            try:
                for prefill_messages in (static_prefill_messages, dynamic_prefill_messages):
                    await self._local_client.stream_chat(
                        prefill_messages,
                        schemas,
                        temperature=0.0,
                        max_tokens=1,
                        thinking=False,
                        thinking_budget=0,
                    )
            except LLMError as exc:
                _LOGGER.warning("Boot KV prefill skipped: %s", exc)
        return max_count

    async def handle_text(
        self,
        text: str,
        *,
        session_id: str = "local",
        tone: Tone = "neutral",
        source: TurnSource = "console",
        wake_word: str | None = None,
        backend_override: BackendMode = "hybrid",
        stt_ms: float | None = None,
        on_token: OnTokenCallback | None = None,
        on_filler: OnFillerCallback | None = None,
        on_notice: OnNoticeCallback | None = None,
        tts_ttfa_fn: Callable[[], float | None] | None = None,
    ) -> TurnOutput:
        run = _TurnRun(
            turn_id=uuid.uuid4().hex[:12],
            started_at=self._perf_clock(),
            session_id=session_id,
            tone=tone,
            source=source,
            wake_word=wake_word,
            stt_ms=stt_ms,
            on_token=on_token,
            on_filler=on_filler,
            on_notice=on_notice,
            tts_ttfa_fn=tts_ttfa_fn,
            user_text=text,
        )

        if not text.strip():
            return self._finalize(run)

        if is_stop_command(text):
            self._sessions.reset(session_id)
            run.route_taken = "stop"
            run.ended_chat = True
            run.stopped = True
            return self._finalize(run)

        resolved = _resolve_route(parse_routing_cue(text), text, backend_override)
        run.user_text = resolved.cleaned_text
        run.cue_matched = resolved.cue_matched

        if resolved.tier == "gemini_replay":
            return await self._handle_gemini_replay(
                run, raw_text=text, allow_gemini=backend_override != "local"
            )
        if resolved.tier == "gemini":
            return await self._handle_gemini_turn(run)
        run.route_taken = "local_quality" if resolved.tier == "local_quality" else "local_balanced"
        run.thinking_enabled = resolved.tier == "local_quality"
        return await self._handle_local_turn(run)

    def _prompt_for_session(
        self, turns: Sequence[TurnRecord], requested_tone: Tone
    ) -> tuple[str, str, tuple[FewShotExample, ...]]:
        # Keep the initial session tone in the system prompt so mid-chat switches preserve KV cache
        system_tone: Tone = turns[0].tone if turns else requested_tone
        static_system = build_static_system_prompt(self._prompts, self._addresses)
        dynamic_system = build_dynamic_system_prompt(
            self._prompts, system_tone, today=self._now_fn().date()
        )
        return (
            static_system,
            dynamic_system,
            self._prompts.sassy_few_shot if system_tone == "sassy" else (),
        )

    def _ready_gemini_client(self) -> GeminiClient | None:
        client = self._gemini_client
        if client is None or not client.is_configured:
            return None
        return client

    async def _finish_with_reply(
        self, run: _TurnRun, message: str, *, reset_session: bool = False
    ) -> TurnOutput:
        if reset_session:
            self._sessions.reset(run.session_id)
        if run.tokens_emitted:
            partial = (run.text or "".join(run.emitted_chunks)).rstrip()
            sep = "" if not run.emitted_chunks or run.emitted_chunks[-1][-1:].isspace() else " "
            await run.emit_token(f"{sep}{message}")
            run.text = f"{partial} {message}" if partial else message
            return self._finalize(run)
        await run.emit_token(message)
        run.text = message
        return self._finalize(run)

    async def _commit_and_finalize(
        self,
        run: _TurnRun,
        *,
        backend: BackendName,
        tone: Tone,
        tone_note: str | None,
        target: TurnRecord | None = None,
    ) -> TurnOutput:
        if not run.text.strip():
            fallback = (
                _WATCHDOG_NOTICE
                if run.watchdog_tripped
                else _MUTATED_FAILURE_NOTICE
                if run.mutated
                else _EMPTY_REPLY_NOTICE
            )
            return await self._finish_with_reply(run, fallback, reset_session=run.ended_chat)

        if run.ended_chat:
            self._sessions.reset(run.session_id)
            return self._finalize(run)

        record = TurnRecord(
            user_text=run.user_text,
            assistant_text=run.text,
            tone=tone,
            backend=backend,
            mutated=run.mutated,
            tone_note=tone_note,
            gemini_model_parts=run.gemini_model_parts if backend == "gemini" else (),
        )
        if target is not None:
            self._sessions.commit_gemini_replay(run.session_id, record, expected_turn=target)
        else:
            self._sessions.record_turn(run.session_id, record)
        return self._finalize(run)

    async def _handle_gemini_replay(
        self, run: _TurnRun, *, raw_text: str, allow_gemini: bool
    ) -> TurnOutput:
        run.route_taken = "gemini"
        plan = self._sessions.prepare_gemini_replay(run.session_id, self._prompts.notices)
        if not plan.ok or plan.target_turn is None:
            run.user_text = raw_text
            return await self._finish_with_reply(run, plan.error_message)

        target = plan.target_turn
        run.user_text = plan.user_text
        gemini_client = self._ready_gemini_client() if allow_gemini else None
        if gemini_client is None:
            return await self._finish_with_reply(run, _GEMINI_REPLAY_OFFLINE_NOTICE)

        tone_note = (
            self._prompts.tone_switch_note.format(tone=run.tone)
            if plan.prior_turns and plan.prior_turns[-1].tone != run.tone
            else None
        )
        outcome = await self._execute_gemini(
            gemini_client,
            run,
            prior_turns=plan.prior_turns,
            requested_tone=run.tone,
            tone_note=tone_note,
            error_route="gemini_replay",
            allow_local_fallback=False,
        )
        if outcome is not None:
            return outcome
        return await self._commit_and_finalize(
            run, backend="gemini", tone=run.tone, tone_note=tone_note, target=target
        )

    async def _handle_gemini_turn(self, run: _TurnRun) -> TurnOutput:
        run.route_taken = "gemini"
        gemini_client = self._ready_gemini_client()
        if gemini_client is None:
            await run.emit_notice(self._prompts.notices.gemini_offline)
            return await self._fallback_to_local(run)

        prior_turns = self._sessions.get_turns(run.session_id)
        tone_note = self._sessions.tone_switch_note(run.session_id, run.tone, self._prompts)
        outcome = await self._execute_gemini(
            gemini_client,
            run,
            prior_turns=prior_turns,
            requested_tone=run.tone,
            tone_note=tone_note,
            error_route="gemini",
            allow_local_fallback=True,
        )
        if outcome is not None:
            return outcome
        return await self._commit_and_finalize(
            run, backend="gemini", tone=run.tone, tone_note=tone_note
        )

    async def _fallback_to_local(self, run: _TurnRun) -> TurnOutput:
        run.route_taken = "gemini_fallback_local"
        run.thinking_enabled = False
        run.reset_attempt(self._cfg.llm.model_name)
        return await self._handle_local_turn(run)

    async def _execute_gemini(
        self,
        gemini_client: GeminiClient,
        run: _TurnRun,
        *,
        prior_turns: Sequence[TurnRecord],
        requested_tone: Tone,
        tone_note: str | None,
        error_route: str,
        allow_local_fallback: bool,
    ) -> TurnOutput | None:
        await run.emit_filler("tier4")
        static_system, dynamic_system, few_shot = self._prompt_for_session(
            prior_turns, requested_tone
        )
        system_prompt = f"{static_system}\n{dynamic_system}"
        contents = build_gemini_contents(
            prior_turns, run.user_text, tone_note=tone_note, few_shot=few_shot
        )
        run.thinking_enabled = self._cfg.gemini.thinking_level != "MINIMAL"
        run.model_name = self._cfg.gemini.model_name

        try:
            await self._run_gemini_loop(gemini_client, system_prompt, contents, run)
        except ContextOverflowError as exc:
            self._record_error(run, exc, route=error_route)
            return await self._finish_with_reply(
                run, self._prompts.notices.memory_overflow, reset_session=True
            )
        except LLMError as exc:
            self._record_error(run, exc, route=error_route)
            if run.mutated or run.tokens_emitted:
                msg = _MUTATED_FAILURE_NOTICE if run.mutated else _EMPTY_REPLY_NOTICE
                return await self._finish_with_reply(run, msg, reset_session=run.ended_chat)
            if allow_local_fallback:
                await run.emit_notice(self._prompts.notices.gemini_offline)
                return await self._fallback_to_local(run)
            return await self._finish_with_reply(run, _GEMINI_REPLAY_OFFLINE_NOTICE)
        return None

    async def _handle_local_turn(self, run: _TurnRun) -> TurnOutput:
        if run.thinking_enabled:
            await run.emit_filler("tier3")

        llm = self._cfg.llm
        max_tokens = llm.tier3_max_tokens if run.thinking_enabled else llm.tier2_max_tokens
        reserve = max_tokens + self._cfg.session.tool_output_max_tokens

        while self._sessions.would_overflow(
            run.session_id, run.user_text, context_limit=llm.context_limit, reserve_tokens=reserve
        ):
            if self._sessions.evict_oldest_chunk(run.session_id) == 0:
                break

        run.model_name = llm.model_name
        tone_note: str | None = None

        for attempt in range(2):
            prior_turns = self._sessions.get_turns(run.session_id)
            tone_note = self._sessions.tone_switch_note(run.session_id, run.tone, self._prompts)
            static_system, dynamic_system, few_shot = self._prompt_for_session(
                prior_turns, run.tone
            )
            messages = build_openai_messages(
                static_system,
                prior_turns,
                run.user_text,
                dynamic_system=dynamic_system,
                tone_note=tone_note,
                few_shot=few_shot,
            )
            try:
                await self._run_local_loop(messages, run, max_tokens=max_tokens)
                break
            except ContextOverflowError as exc:
                if (
                    attempt == 0
                    and not run.mutated
                    and not run.tokens_emitted
                    and self._sessions.evict_oldest_chunk(run.session_id) > 0
                ):
                    run.reset_attempt(llm.model_name)
                    continue
                self._record_error(run, exc, route=run.route_taken)
                return await self._finish_with_reply(
                    run, self._prompts.notices.memory_overflow, reset_session=True
                )
            except LLMError as exc:
                self._record_error(run, exc, route=run.route_taken)
                msg = _MUTATED_FAILURE_NOTICE if run.mutated else _LOCAL_UNAVAILABLE_NOTICE
                return await self._finish_with_reply(run, msg, reset_session=run.ended_chat)

        return await self._commit_and_finalize(
            run, backend="local", tone=run.tone, tone_note=tone_note
        )

    async def _execute_tool(
        self, call: ToolCallRequest, attempts: AttemptTracker, run: _TurnRun
    ) -> ToolResult:
        result = await self._registry.execute(call.name, call.arguments, attempts=attempts)
        run.tool_calls.append(
            ToolCallMetric(result.name, result.duration_ms, result.ok, result.mutating)
        )
        if result.ok and result.mutating:
            run.mutated = True
        if result.name == "end_chat" and result.ok:
            run.ended_chat = True
        return result

    async def _run_local_loop(
        self, messages: list[JsonMap], run: _TurnRun, *, max_tokens: int
    ) -> None:
        attempts = AttemptTracker()
        tools = self._registry.openai_schemas()
        llm = self._cfg.llm

        for round_idx in range(self._max_tool_rounds + 1):
            is_first = round_idx == 0
            temp = llm.turn1_temperature if is_first else llm.post_tool_temperature
            round_thinking = run.thinking_enabled if is_first else False
            allow_tools = round_idx < self._max_tool_rounds and not run.ended_chat
            round_tools = tools if allow_tools else ()

            resp = await self._local_client.stream_chat(
                messages,
                round_tools,
                temperature=temp,
                max_tokens=max_tokens,
                thinking=round_thinking,
                thinking_budget=llm.tier3_thinking_budget if round_thinking else 0,
                watchdog_seconds=llm.tier3_watchdog_seconds if round_thinking else None,
                on_token=run.emit_token,
            )
            run.add_response(resp)
            if not resp.tool_calls or not allow_tools:
                run.text = resp.text
                return

            end_chat_only = _is_end_chat_only(resp.tool_calls)
            if not end_chat_only and not resp.text.strip():
                await run.emit_filler("tool")

            assistant_calls = [_format_openai_call(call) for call in resp.tool_calls]
            messages.append(
                {"role": "assistant", "content": resp.text or None, "tool_calls": assistant_calls}
            )
            for call in resp.tool_calls:
                result = await self._execute_tool(call, attempts, run)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.call_id,
                        "name": call.name,
                        "content": result.output,
                    }
                )
            if end_chat_only and resp.text.strip():
                run.text = resp.text
                return

    async def _run_gemini_loop(
        self,
        gemini_client: GeminiClient,
        system_prompt: str,
        contents: list[JsonMap],
        run: _TurnRun,
    ) -> None:
        attempts = AttemptTracker()
        declarations = self._registry.gemini_declarations()

        for round_idx in range(self._max_tool_rounds + 1):
            allow_tools = round_idx < self._max_tool_rounds and not run.ended_chat
            round_decls = declarations if allow_tools else ()
            resp = await gemini_client.stream_chat(
                system_prompt, contents, round_decls, on_token=run.emit_token
            )
            run.add_response(resp)
            if not resp.tool_calls or not allow_tools:
                run.text = resp.text
                run.gemini_model_parts = tuple(
                    p for p in resp.gemini_raw_parts if "functionCall" not in p
                )
                return

            end_chat_only = _is_end_chat_only(resp.tool_calls)
            if not end_chat_only and not resp.text.strip():
                await run.emit_filler("tool")

            # Echo exact model parts verbatim so Gemini thoughtSignature survives multi-turn tools
            contents.append({"role": "model", "parts": list(resp.gemini_raw_parts)})
            response_parts: list[JsonMap] = []
            for call in resp.tool_calls:
                result = await self._execute_tool(call, attempts, run)
                response_parts.append(
                    {"functionResponse": {"name": call.name, "response": {"result": result.output}}}
                )
            contents.append({"role": "user", "parts": response_parts})
            if end_chat_only and resp.text.strip():
                run.text = resp.text
                return

    def _record_error(self, run: _TurnRun, exc: Exception, *, route: str) -> None:
        if self._telemetry is None:
            return
        self._telemetry.record_error(
            ErrorTelemetry(
                self._now_fn().isoformat(timespec="seconds"),
                run.turn_id,
                run.session_id,
                type(exc).__name__,
                str(exc),
                {"route": route},
            )
        )

    def _finalize(self, run: _TurnRun) -> TurnOutput:
        health = self._health_fn()
        e2e_ms = max(0.0, (self._perf_clock() - run.started_at) * 1000.0)
        tts_ttfa_ms = run.tts_ttfa_fn() if run.tts_ttfa_fn is not None else None
        metrics = TurnTelemetry(
            timestamp=self._now_fn().isoformat(timespec="seconds"),
            turn_id=run.turn_id,
            session_id=run.session_id,
            source=run.source,
            tone=run.tone,
            route_taken=run.route_taken,
            model_name=run.model_name,
            wake_word=run.wake_word,
            cue_matched=run.cue_matched,
            thinking_enabled=run.thinking_enabled,
            prompt_tokens=run.prompt_tokens,
            completion_tokens=run.completion_tokens,
            thinking_tokens=run.thinking_tokens,
            tool_calls=tuple(run.tool_calls),
            stt_ms=run.stt_ms,
            ttft_ms=run.ttft_ms,
            llm_ms=run.llm_ms if run.ttft_ms is not None else None,
            tts_ttfa_ms=tts_ttfa_ms,
            e2e_ms=e2e_ms,
            rss_mb=health.rss_mb,
            soc_temp_c=health.soc_temp_c,
            throttled_flags=health.throttled_flags,
            ended_chat=run.ended_chat,
            user_preview=_clip_preview(run.user_text),
            assistant_preview=_clip_preview(run.text),
        )
        if self._telemetry is not None:
            self._telemetry.record_turn(metrics)
        _LOGGER.debug("%s", format_routing_trace(metrics))
        return TurnOutput(
            text=run.text, ended_chat=run.ended_chat, stopped=run.stopped, telemetry=metrics
        )
