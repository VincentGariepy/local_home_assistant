from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from core.config import (
    AddressesConfig,
    AppConfig,
    PromptsConfig,
    TelemetryConfig,
    Tone,
    load_config,
    load_prompts,
)
from core.engine import (
    AssistantEngine,
    FillerKind,
    build_dynamic_system_prompt,
    build_static_system_prompt,
    build_system_prompt,
)
from core.llm_client import GeminiClient, LocalLlamaClient
from core.session import SessionStore, TurnRecord
from core.telemetry import LOGGER_NAME, PiHealth, TelemetryWriter
from tools.registry import JsonMap, ToolRegistry
from tools.session_tools import session_tool_specs
from tools.timer_tool import TimerManager

_FIXED_NOW = datetime(2026, 12, 24, 14, 30, tzinfo=UTC)
_FIXED_HEALTH = PiHealth(rss_mb=128.5, soc_temp_c=49.2, throttled_flags="0")


@dataclass(slots=True)
class _Env:
    engine: AssistantEngine
    sessions: SessionStore
    timers: TimerManager
    telemetry: TelemetryWriter
    prompts: PromptsConfig
    cfg: AppConfig


def _as_list(val: object) -> list[JsonMap]:
    assert isinstance(val, list)
    return [item for item in val if isinstance(item, dict)]


def _as_map(val: object) -> JsonMap:
    assert isinstance(val, dict)
    return val


def _sse_bytes(events: Sequence[JsonMap | str]) -> bytes:
    return "".join(
        f"data: {ev if isinstance(ev, str) else json.dumps(ev)}\n\n" for ev in events
    ).encode("utf-8")


def _local_resp(delta: JsonMap, *, prompt: int = 30, comp: int = 8) -> httpx.Response:
    events: list[JsonMap | str] = [
        {"choices": [{"delta": delta}]},
        {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": comp}},
        "[DONE]",
    ]
    return httpx.Response(200, content=_sse_bytes(events))


def _local_text_resp(text: str) -> httpx.Response:
    return _local_resp({"content": text})


def _local_tool_resp(
    call_id: str, name: str, arguments: str, *, text: str = ""
) -> httpx.Response:
    tc: JsonMap = {"index": 0, "id": call_id, "function": {"name": name, "arguments": arguments}}
    delta: JsonMap = {"tool_calls": [tc]}
    if text:
        delta["content"] = text
    return _local_resp(delta, prompt=35, comp=12)


def _gemini_text_resp(text: str, *, signature: str = "sig-txt") -> httpx.Response:
    usage: JsonMap = {"promptTokenCount": 40, "candidatesTokenCount": 10, "thoughtsTokenCount": 5}
    event: JsonMap = {
        "candidates": [{"content": {"parts": [{"text": text, "thoughtSignature": signature}]}}],
        "usageMetadata": usage,
    }
    return httpx.Response(200, content=_sse_bytes([event]))


def _gemini_tool_resp(name: str, args: JsonMap, *, signature: str | None = None) -> httpx.Response:
    part: JsonMap = {"functionCall": {"name": name, "args": args}}
    if signature is not None:
        part["thoughtSignature"] = signature
    event: JsonMap = {"candidates": [{"content": {"parts": [part]}}]}
    return httpx.Response(200, content=_sse_bytes([event]))


def _turn(
    user: str, assistant: str, *, tone: Tone = "neutral", mutated: bool = False
) -> TurnRecord:
    return TurnRecord(
        user_text=user, assistant_text=assistant, tone=tone, backend="local", mutated=mutated
    )


def _scripted(
    responses: Sequence[httpx.Response],
) -> tuple[list[JsonMap], Callable[[httpx.Request], httpx.Response]]:
    captured: list[JsonMap] = []
    it = iter(responses)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/tokenize":
            return httpx.Response(404)
        captured.append(json.loads(req.content.decode("utf-8")))
        return next(it)

    return captured, handler


@asynccontextmanager
async def _engine_env(
    tmp_path: Path,
    local_handler: Callable[[httpx.Request], httpx.Response],
    gemini_handler: Callable[[httpx.Request], httpx.Response] | None = None,
    *,
    gemini_api_key: str = "test-key",
    max_tool_rounds: int = 4,
    now_fn: Callable[[], datetime] | None = None,
) -> AsyncIterator[_Env]:
    clock_now = (lambda: _FIXED_NOW) if now_fn is None else now_fn
    cfg = load_config()
    prompts = load_prompts()
    addresses = AddressesConfig(locations={"chantal_address": "2 Rue B", "home_address": "1 Rue A"})
    timers = TimerManager(clock=lambda: 100.0)
    registry = ToolRegistry(
        (*timers.tool_specs(), *session_tool_specs(now_fn=clock_now)),
        max_output_tokens=cfg.session.tool_output_max_tokens,
        max_retries=cfg.session.max_tool_retries,
    )
    sessions = SessionStore(cfg.session, clock=lambda: 100.0)
    log_dir = str(tmp_path / "logs")
    telemetry = TelemetryWriter(
        TelemetryConfig(log_dir, log_dir, 30.0, "a@example.com", "b@example.com"),
        clock=lambda: 100.0,
    )
    async with AsyncExitStack() as stack:
        local_http = await stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.MockTransport(local_handler))
        )
        local_client = LocalLlamaClient(local_http, cfg.llm)
        gemini_client: GeminiClient | None = None
        if gemini_handler is not None:
            gem_http = await stack.enter_async_context(
                httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler))
            )
            gemini_client = GeminiClient(gem_http, cfg.gemini, api_key=gemini_api_key)
        engine = AssistantEngine(
            cfg,
            prompts,
            addresses,
            registry,
            sessions,
            local_client,
            gemini_client=gemini_client,
            telemetry=telemetry,
            max_tool_rounds=max_tool_rounds,
            now_fn=clock_now,
            health_fn=lambda: _FIXED_HEALTH,
        )
        yield _Env(engine, sessions, timers, telemetry, prompts, cfg)


async def test_stop_command_and_blank_input_short_circuit(tmp_path: Path) -> None:
    def fail_handler(_req: httpx.Request) -> httpx.Response:
        raise AssertionError("must not call LLM")

    async with _engine_env(tmp_path, fail_handler) as env:
        env.sessions.record_turn("local", _turn("Hi", "Hello"))
        blank = await env.engine.handle_text("   \n\t  ")
        assert blank.text == ""
        assert blank.stopped is False
        assert blank.ended_chat is False
        assert len(env.sessions.get_turns("local")) == 1

        out = await env.engine.handle_text("Stop, please!")
        assert out.stopped is True
        assert out.ended_chat is True
        assert out.text == ""
        assert out.telemetry.route_taken == "stop"
        assert env.sessions.get_turns("local") == ()


async def test_mid_chat_tone_switch_keeps_initial_system_prompt(tmp_path: Path) -> None:
    payloads, handler = _scripted(
        [_local_text_resp("Reply 1"), _local_text_resp("Reply 2"), _local_text_resp("Reply 3")]
    )
    async with _engine_env(tmp_path, handler) as env:
        await env.engine.handle_text("Hello", tone="neutral")
        await env.engine.handle_text("Roast me", tone="sassy")
        await env.engine.handle_text("More", tone="sassy")

        msgs = [_as_list(p["messages"]) for p in payloads]
        static_prompts = [str(m[0]["content"]) for m in msgs]
        dynamic_prompts = [str(m[1]["content"]) for m in msgs]
        assert static_prompts[0] == static_prompts[1] == static_prompts[2]
        assert dynamic_prompts[0] == dynamic_prompts[1] == dynamic_prompts[2]
        assert msgs[0][0]["role"] == "system"
        assert msgs[0][1]["role"] == "system"
        assert "home_address, chantal_address" in static_prompts[0]
        assert "2026-12-24" not in static_prompts[0]
        assert "Persona:" not in static_prompts[0]
        assert "2026-12-24" in dynamic_prompts[0]
        assert env.prompts.system["neutral"] in dynamic_prompts[0]
        note = env.prompts.tone_switch_note.format(tone="sassy")
        assert note in str(msgs[1][-1]["content"])
        assert note in str(msgs[2][4]["content"])
        assert note not in str(msgs[2][-1]["content"])


async def test_static_kv_prefix_split_invariant_across_tones_and_midnight(tmp_path: Path) -> None:
    prompts = load_prompts()
    addresses = AddressesConfig(locations={"chantal_address": "2 Rue B", "home_address": "1 Rue A"})
    static_a = build_static_system_prompt(prompts, addresses)
    static_b = build_static_system_prompt(prompts, addresses)
    assert static_a == static_b
    assert "Today's date" not in static_a
    assert "Persona:" not in static_a
    assert prompts.system["neutral"] not in static_a
    assert prompts.system["sassy"] not in static_a

    dyn_neutral = build_dynamic_system_prompt(prompts, "neutral", today=date(2026, 12, 24))
    dyn_sassy = build_dynamic_system_prompt(prompts, "sassy", today=date(2026, 12, 25))
    assert dyn_neutral == f"Today's date is 2026-12-24.\n{prompts.system['neutral']}"
    assert dyn_sassy == f"Today's date is 2026-12-25.\n{prompts.system['sassy']}"
    assert (
        build_system_prompt(prompts, "neutral", addresses, today=date(2026, 12, 24))
        == f"{static_a}\n{dyn_neutral}"
    )

    now_box = [datetime(2026, 12, 24, 23, 59, tzinfo=UTC)]
    payloads, handler = _scripted(
        [_local_text_resp("Neutral reply."), _local_text_resp("Sassy midnight reply.")]
    )
    async with _engine_env(tmp_path, handler, now_fn=lambda: now_box[0]) as env:
        await env.engine.handle_text("Hi", session_id="s1", tone="neutral")
        now_box[0] = datetime(2026, 12, 25, 0, 1, tzinfo=UTC)
        await env.engine.handle_text("Hi", session_id="s2", tone="sassy")

        m0 = _as_list(payloads[0]["messages"])
        m1 = _as_list(payloads[1]["messages"])
        assert m0[0] == m1[0]
        assert m0[1] == {"role": "system", "content": dyn_neutral}
        assert m1[1] == {"role": "system", "content": dyn_sassy}
        assert m1[2] == {"role": "user", "content": env.prompts.sassy_few_shot[0].user}


async def test_local_quality_and_backend_overrides(tmp_path: Path) -> None:
    local_reqs, local_handler = _scripted(
        [_local_text_resp("Rayleigh scattering."), _local_text_resp("Local Rome.")]
    )
    gem_reqs, gem_handler = _scripted([_gemini_text_resp("Gemini answer.")])
    fillers: list[tuple[FillerKind, Tone]] = []

    async with _engine_env(tmp_path, local_handler, gem_handler) as env:
        out_q = await env.engine.handle_text(
            "Think carefully: why is the sky blue?",
            tone="sassy",
            on_filler=lambda kind, tone: fillers.append((kind, tone)),
        )
        assert fillers == [("tier3", "sassy")]
        assert out_q.telemetry.route_taken == "local_quality"
        assert out_q.telemetry.thinking_enabled is True
        assert local_reqs[0]["chat_template_kwargs"] == {"enable_thinking": True}
        assert local_reqs[0]["thinking_budget_tokens"] == env.cfg.llm.tier3_thinking_budget

        out_loc = await env.engine.handle_text("Ask Gemini about Rome", backend_override="local")
        assert out_loc.telemetry.route_taken == "local_balanced"
        assert out_loc.text == "Local Rome."

        out_gem = await env.engine.handle_text(
            "Think carefully: compare TCP and UDP", backend_override="gemini"
        )
        assert out_gem.telemetry.route_taken == "gemini"
        assert out_gem.telemetry.cue_matched is None
        gem_user = _as_list(_as_list(gem_reqs[0]["contents"])[-1]["parts"])[0]["text"]
        assert gem_user == "compare TCP and UDP"


async def test_local_tool_loop_end_chat_ux_and_round_cap(tmp_path: Path) -> None:
    payloads, handler = _scripted(
        [
            _local_tool_resp("c1", "add_timer", '{"name":"tea","minutes":5}'),
            _local_text_resp("Tea timer set for 5 minutes."),
            _local_tool_resp("c2", "end_chat", "{}", text="Bye now!"),
            _local_tool_resp("c3", "get_current_time", "{}"),
            _local_tool_resp("c4", "add_timer", '{"name":"bad","minutes":1}'),
        ]
    )
    fillers: list[tuple[FillerKind, Tone]] = []
    async with _engine_env(tmp_path, handler, max_tool_rounds=1) as env:
        out1 = await env.engine.handle_text(
            "Set a 5 minute tea timer",
            on_filler=lambda kind, tone: fillers.append((kind, tone)),
        )
        assert out1.text == "Tea timer set for 5 minutes."
        assert fillers == [("tool", "neutral")]
        assert payloads[0]["temperature"] == env.cfg.llm.turn1_temperature
        assert payloads[1]["temperature"] == env.cfg.llm.post_tool_temperature
        assert len(env.timers.list_active()) == 1

        # Single-round end_chat with goodbye text skips filler and avoids a 2nd LLM round
        fillers.clear()
        out2 = await env.engine.handle_text(
            "Thanks, bye!", on_filler=lambda kind, tone: fillers.append((kind, tone))
        )
        assert out2.text == "Bye now!"
        assert out2.ended_chat is True
        assert fillers == []
        assert env.sessions.get_turns("local") == ()

        # Exhausting max_tool_rounds=1 must NOT execute round N+1 or poison SessionStore
        out3 = await env.engine.handle_text("Loop forever")
        assert len(env.timers.list_active()) == 1
        assert len(out3.telemetry.tool_calls) == 1
        assert out3.text == "Sorry, I could not finish that request."
        assert env.sessions.get_turns("local") == ()


async def test_whitespace_only_reply_after_think_emits_empty_notice(tmp_path: Path) -> None:
    _, handler = _scripted([_local_text_resp("<think>hidden</think>\n\n")])
    streamed: list[str] = []
    async with _engine_env(tmp_path, handler) as env:
        out = await env.engine.handle_text("Hello", on_token=streamed.append)
        assert out.text == "Sorry, I could not finish that request."
        assert streamed == ["\n\n", "Sorry, I could not finish that request."]
        assert env.sessions.get_turns("local") == ()


async def test_local_context_overflow_retry_reset_and_mid_stream_block(tmp_path: Path) -> None:
    calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal calls
        if req.url.path == "/tokenize":
            return httpx.Response(404)
        calls += 1
        if calls in (1, 3, 5):
            return httpx.Response(400, text="request exceeds the available context size")
        if calls == 4:
            return _local_tool_resp("c1", "get_current_time", "{}", text="Checking ")
        return _local_text_resp("Recovered cleanly.")

    async with _engine_env(tmp_path, handler) as env:
        for i in range(4):
            env.sessions.record_turn("local", _turn(f"Q{i}", f"A{i}"))
        out1 = await env.engine.handle_text("Next")
        assert out1.text == "Recovered cleanly."
        assert len(env.sessions.get_turns("local")) == 2

        env.sessions.reset("local")
        tokens: list[str] = []
        out2 = await env.engine.handle_text("Too big", on_token=tokens.append)
        assert out2.text == env.prompts.notices.memory_overflow
        assert tokens == [env.prompts.notices.memory_overflow]
        assert env.telemetry.errors_log_path.exists()

        # Tokens already emitted on round 0 block overflow retry and append notice cleanly
        env.sessions.record_turn("local", _turn("Seed", "Reply"))
        streamed: list[str] = []
        out3 = await env.engine.handle_text("Mid-stream", on_token=streamed.append)
        assert streamed == ["Checking ", env.prompts.notices.memory_overflow]
        assert out3.text == f"Checking {env.prompts.notices.memory_overflow}"
        assert calls == 5
        assert env.sessions.get_turns("local") == ()


async def test_gemini_thought_signature_tool_loop_and_cross_backend_history(tmp_path: Path) -> None:
    local_reqs, local_handler = _scripted([_local_text_resp("L1"), _local_text_resp("L2")])
    gem_reqs, gem_handler = _scripted(
        [
            _gemini_tool_resp("get_current_time", {}, signature="sig-tool-1"),
            _gemini_text_resp("It is 2:30 PM.", signature="sig-final"),
        ]
    )
    fillers: list[tuple[FillerKind, Tone]] = []
    async with _engine_env(tmp_path, local_handler, gem_handler) as env:
        await env.engine.handle_text("Hi there")
        out2 = await env.engine.handle_text(
            "Ask Gemini what time it is",
            on_filler=lambda kind, tone: fillers.append((kind, tone)),
        )
        assert out2.text == "It is 2:30 PM."
        assert fillers == [("tier4", "neutral"), ("tool", "neutral")]
        gem_sys_parts = _as_list(_as_map(gem_reqs[0]["systemInstruction"])["parts"])
        expected_gem_sys = build_system_prompt(
            env.prompts,
            "neutral",
            AddressesConfig(locations={"chantal_address": "2 Rue B", "home_address": "1 Rue A"}),
            today=_FIXED_NOW.date(),
        )
        assert gem_sys_parts == [{"text": expected_gem_sys}]
        gem_contents = _as_list(gem_reqs[1]["contents"])
        assert gem_contents[-2]["role"] == "model"
        assert _as_list(gem_contents[-2]["parts"])[0]["thoughtSignature"] == "sig-tool-1"
        fn_resp = _as_map(_as_list(gem_contents[-1]["parts"])[0]["functionResponse"])
        assert fn_resp["name"] == "get_current_time"
        assert env.sessions.get_turns("local")[-1].gemini_model_parts == (
            {"text": "It is 2:30 PM.", "thoughtSignature": "sig-final"},
        )
        await env.engine.handle_text("Thanks")
        assert len(_as_list(local_reqs[1]["messages"])) == 7


async def test_gemini_fallback_404_unconfigured_and_blocks_on_mutation_or_tokens(
    tmp_path: Path,
) -> None:
    local_calls = 0

    def local_handler(req: httpx.Request) -> httpx.Response:
        nonlocal local_calls
        if req.url.path == "/tokenize":
            return httpx.Response(404)
        local_calls += 1
        return _local_text_resp(f"Local fallback {local_calls}.")

    gem_responses = iter(
        [
            httpx.Response(404, text="model not found"),
            _gemini_tool_resp("add_timer", {"name": "eggs", "minutes": 6}),
            httpx.Response(503, text="dropped after tool"),
            httpx.Response(
                200,
                content=_sse_bytes(
                    [
                        {"candidates": [{"content": {"parts": [{"text": "Partial "}]}}]},
                        {"error": {"code": 503, "message": "mid-stream drop"}},
                    ]
                ),
            ),
        ]
    )
    notices: list[str] = []
    async with _engine_env(tmp_path, local_handler, lambda _r: next(gem_responses)) as env:
        out1 = await env.engine.handle_text("Ask Gemini about Mars", on_notice=notices.append)
        assert notices == [env.prompts.notices.gemini_offline]
        assert out1.telemetry.route_taken == "gemini_fallback_local"
        assert out1.text == "Local fallback 1."
        assert env.telemetry.errors_log_path.exists()

        out2 = await env.engine.handle_text("Ask Gemini to set an eggs timer")
        assert len(env.timers.list_active()) == 1
        assert local_calls == 1
        assert "completed the action" in out2.text

        streamed: list[str] = []
        out3 = await env.engine.handle_text("Ask Gemini a story", on_token=streamed.append)
        assert streamed == ["Partial ", "Sorry, I could not finish that request."]
        assert out3.text == "Partial Sorry, I could not finish that request."
        assert local_calls == 1

    # Unconfigured GeminiClient skips tier4 filler and falls back cleanly
    fillers: list[tuple[FillerKind, Tone]] = []
    async with _engine_env(
        tmp_path, local_handler, lambda _r: _gemini_text_resp("x"), gemini_api_key=""
    ) as env:
        out4 = await env.engine.handle_text(
            "Ask Gemini anything", on_filler=lambda kind, tone: fillers.append((kind, tone))
        )
        assert fillers == []
        assert out4.telemetry.route_taken == "gemini_fallback_local"


async def test_gemini_replay_empty_offline_tone_switch_and_blocked(tmp_path: Path) -> None:
    gem_online = False
    gem_reqs: list[JsonMap] = []

    def gem_handler(req: httpx.Request) -> httpx.Response:
        gem_reqs.append(json.loads(req.content.decode("utf-8")))
        if not gem_online:
            return httpx.Response(503, text="offline")
        return _gemini_text_resp("Gemini sassy upgrade.")

    async with _engine_env(
        tmp_path, lambda _r: _local_text_resp("Local draft."), gem_handler
    ) as env:
        empty_out = await env.engine.handle_text("Ask Gemini that instead")
        assert empty_out.text == env.prompts.notices.gemini_replay_missing

        env.sessions.record_turn("local", _turn("Prior", "Reply", tone="neutral"))
        await env.engine.handle_text("Explain tides", tone="neutral")

        offline_out = await env.engine.handle_text("Ask Gemini that instead", tone="neutral")
        assert "locally" not in offline_out.text.lower()
        assert env.sessions.get_turns("local")[-1].assistant_text == "Local draft."

        gem_online = True
        ok_out = await env.engine.handle_text("Ask Gemini that instead", tone="sassy")
        assert ok_out.text == "Gemini sassy upgrade."
        assert env.sessions.get_turns("local")[-1].tone == "sassy"
        user_part = _as_list(_as_list(gem_reqs[-1]["contents"])[-1]["parts"])[0]["text"]
        assert env.prompts.tone_switch_note.format(tone="sassy") in str(user_part)

        env.sessions.record_turn("local", _turn("Set timer", "Done", mutated=True))
        blocked_out = await env.engine.handle_text("Ask Gemini that instead")
        assert blocked_out.text == env.prompts.notices.gemini_replay_blocked


async def test_warmup_max_across_tones_telemetry_and_tts_ttfa(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    chat_payloads: list[JsonMap] = []
    prefix_tokenizes: list[str] = []
    fail_chat = False

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if req.url.path == "/tokenize":
            content = str(body["content"])
            if "parse_special" not in body:
                prefix_tokenizes.append(content)
            return httpx.Response(200, json={"tokens": list(range(len(content)))})
        chat_payloads.append(body)
        if fail_chat:
            return httpx.Response(503, text="busy")
        return _local_text_resp("All good.")

    async with _engine_env(tmp_path, handler) as env:
        neutral_count = await env.engine.warmup_prefix_tokens("neutral", prefill_kv=False)
        assert chat_payloads == []
        assert len(prefix_tokenizes) == 1

        prefix_tokenizes.clear()
        max_count = await env.engine.warmup_prefix_tokens()
        assert neutral_count is not None
        assert max_count is not None
        assert max_count > neutral_count
        assert len(prefix_tokenizes) == 2
        assert env.sessions.static_prefix_tokens == max_count
        assert len(chat_payloads) == 2

        step1, step2 = chat_payloads
        for prefill in (step1, step2):
            assert prefill["temperature"] == 0.0
            assert prefill["max_tokens"] == 1
            assert prefill["chat_template_kwargs"] == {"enable_thinking": False}
            assert prefill["thinking_budget_tokens"] == 0
            assert len(_as_list(prefill.get("tools"))) > 0

        # Step 1 plants a static-only recurrent checkpoint right after static_system + <tools>
        step1_msgs = _as_list(step1["messages"])
        assert len(step1_msgs) == 2
        assert step1_msgs[0]["role"] == "system"
        assert "2026-12-24" not in str(step1_msgs[0]["content"])
        assert step1_msgs[1] == {"role": "user", "content": "."}

        # Step 2 warms the active tone's dynamic suffix + matches Turn 1 byte-for-byte
        step2_msgs = _as_list(step2["messages"])
        assert len(step2_msgs) == 3
        assert step2_msgs[0] == step1_msgs[0]
        assert step2_msgs[1]["role"] == "system"
        assert "2026-12-24" in str(step2_msgs[1]["content"])
        assert env.prompts.system["neutral"] in str(step2_msgs[1]["content"])
        assert step2_msgs[2] == {"role": "user", "content": "."}

        with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
            out = await env.engine.handle_text("Status?", stt_ms=45.0, tts_ttfa_fn=lambda: 123.5)
        turn1 = chat_payloads[-1]
        assert _as_list(turn1["messages"])[:2] == step2_msgs[:2]
        assert turn1["tools"] == step2["tools"]
        assert out.telemetry.tts_ttfa_ms == 123.5
        assert len(env.telemetry.turns_log_path.read_text(encoding="utf-8").splitlines()) == 1
        assert "[ROUTE]" in caplog.text
        assert "tts=124ms" in caplog.text

        # Sassy prefill includes sassy_few_shot in Step 2; prefill_tone keeps 2-tone tokenization
        sassy_cases: tuple[tuple[Tone | None, Tone | None, int], ...] = (
            ("sassy", None, 1),
            (None, "sassy", 2),
        )
        for tone_arg, prefill_arg, expected_tok_calls in sassy_cases:
            chat_payloads.clear()
            prefix_tokenizes.clear()
            count = await env.engine.warmup_prefix_tokens(tone_arg, prefill_tone=prefill_arg)
            assert count == max_count
            assert len(prefix_tokenizes) == expected_tok_calls
            assert len(chat_payloads) == 2
            sassy_step2_msgs = _as_list(chat_payloads[1]["messages"])
            assert sassy_step2_msgs[1]["content"] == build_dynamic_system_prompt(
                env.prompts, "sassy", today=_FIXED_NOW.date()
            )
            assert sassy_step2_msgs[2] == {
                "role": "user",
                "content": env.prompts.sassy_few_shot[0].user,
            }
            assert sassy_step2_msgs[-1] == {"role": "user", "content": "."}

        fail_chat = True
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            warn_count = await env.engine.warmup_prefix_tokens("sassy")
        assert warn_count is not None
        assert "Boot KV prefill skipped" in caplog.text
