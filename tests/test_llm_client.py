from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence

import httpx
import pytest

from core.config import GeminiConfig, LLMConfig
from core.llm_client import (
    ContextOverflowError,
    GeminiClient,
    LLMError,
    LLMErrorReason,
    LLMResponse,
    LLMUnavailableError,
    LocalLlamaClient,
    _ThinkTagStripper,
)
from tools.registry import JsonMap


def _llm_cfg() -> LLMConfig:
    return LLMConfig(
        base_url="http://127.0.0.1:8080",
        model_name="LFM3-1.7B",
        context_limit=4096,
        turn1_temperature=0.2,
        post_tool_temperature=0.65,
        top_k=50,
        repeat_penalty=1.1,
        tier2_max_tokens=250,
        tier3_max_tokens=600,
        tier3_thinking_budget=120,
        tier3_watchdog_seconds=18.0,
        connect_timeout_s=2.0,
        read_timeout_s=10.0,
    )


def _gemini_cfg(*, model_name: str = "gemini-helium", ttft_timeout_s: float = 5.0) -> GeminiConfig:
    return GeminiConfig(
        model_name=model_name,
        thinking_level="LOW",
        max_output_tokens=1536,
        temperature=0.5,
        connect_timeout_s=2.0,
        ttft_timeout_s=ttft_timeout_s,
        read_timeout_s=10.0,
    )


def _sse_bytes(events: Sequence[JsonMap | str]) -> bytes:
    return "".join(
        f"data: {ev if isinstance(ev, str) else json.dumps(ev)}\n\n" for ev in events
    ).encode("utf-8")


def _delta(body: JsonMap) -> JsonMap:
    return {"choices": [{"delta": body}]}


def _gem_chunk(parts: list[JsonMap], *, usage: JsonMap | None = None) -> JsonMap:
    chunk: JsonMap = {"candidates": [{"content": {"parts": parts}}]}
    if usage is not None:
        chunk["usageMetadata"] = usage
    return chunk


class _StagedByteStream(httpx.AsyncByteStream):
    def __init__(self, stages: Sequence[tuple[float, bytes]]) -> None:
        self._stages = stages

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for delay_s, chunk in self._stages:
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            yield chunk


def test_think_tag_stripper_split_tags_unclosed_and_unicode_indices() -> None:
    clean = _ThinkTagStripper()
    assert clean.feed("Hello world") + clean.flush() == "Hello world"
    assert clean.saw_think_tag is False

    stripper = _ThinkTagStripper()
    chunks = ("<thi", "nk>hidden", "</th", "ink>Hello ", "2 < 3 and <t", "est")
    assert "".join(stripper.feed(c) for c in chunks) + stripper.flush() == "Hello 2 < 3 and <test"
    assert stripper.saw_think_tag is True

    unicode_out = stripper.feed("İstanbul <THINK>secret</THINK>İzmir") + stripper.flush()
    assert unicode_out == "İstanbul İzmir"

    assert stripper.feed("Before<think>unclosed") == "Before"
    assert stripper.flush() == ""
    assert stripper.feed("After reset") + stripper.flush() == "After reset"


async def test_local_stream_chat_payload_tokens_and_usage() -> None:
    captured: list[JsonMap] = []
    events: list[JsonMap | str] = [
        {"error": None, "choices": [{"delta": {"content": "Hello "}}]},
        _delta({"content": "world."}),
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 42,
                "completion_tokens": 9,
                "completion_tokens_details": {"reasoning_tokens": 3},
            },
        },
        "[DONE]",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            return httpx.Response(404)
        assert request.url == httpx.URL("http://127.0.0.1:8080/v1/chat/completions")
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=_sse_bytes(events))

    ticks = iter([10.0, 10.1, 10.3])
    tokens: list[str] = []

    async def on_token(tok: str) -> None:
        tokens.append(tok)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LocalLlamaClient(http, _llm_cfg(), clock=lambda: next(ticks))
        resp = await client.stream_chat(
            [{"role": "user", "content": "Hi"}],
            [{"type": "function", "function": {"name": "ping"}}],
            temperature=0.2,
            max_tokens=250,
            thinking=False,
            thinking_budget=120,
            on_token=on_token,
        )

    assert tokens == ["Hello ", "world."]
    assert resp.text == "Hello world."
    assert resp.prompt_tokens == 42
    assert resp.completion_tokens == 9
    assert resp.thinking_tokens == 3
    assert resp.ttft_ms == pytest.approx(100.0)
    assert resp.elapsed_ms == pytest.approx(300.0)
    assert captured[0]["cache_prompt"] is True
    assert captured[0]["stream_options"] == {"include_usage": True}
    assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured[0]["thinking_budget_tokens"] == 0


async def test_local_cumulative_tools_timings_cache_sum_and_reasoning_fallback() -> None:
    tc1: JsonMap = {"index": 0, "id": "tc_1", "function": {"name": "get_", "arguments": '{"loc'}}
    tc2: JsonMap = {"index": 0, "function": {"name": "get_weather", "arguments": 'ation":"home"}'}}
    events: list[JsonMap | str] = [
        _delta({"reasoning_content": "step1"}),
        _delta({"reasoning_content": "step2"}),
        _delta({"content": "<thi"}),
        _delta({"content": "nk>plan</th"}),
        _delta({"content": "ink>"}),
        _delta({"tool_calls": [tc1]}),
        _delta({"tool_calls": [tc2]}),
        {
            "choices": [],
            "timings": {"cache_n": 100, "prompt_n": 27, "predicted_n": 14, "prompt_ms": 123.5},
        },
        "[DONE]",
    ]

    emitted: list[str] = []
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, content=_sse_bytes(events)))
    async with httpx.AsyncClient(transport=transport) as http:
        client = LocalLlamaClient(http, _llm_cfg())
        resp = await client.stream_chat(
            [{"role": "user", "content": "Weather?"}],
            [],
            temperature=0.2,
            max_tokens=250,
            on_token=emitted.append,
        )

    assert emitted == []
    assert resp.text == ""
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].call_id == "tc_1"
    assert resp.tool_calls[0].name == "get_weather"
    assert resp.tool_calls[0].arguments == '{"location":"home"}'
    assert resp.prompt_tokens == 127
    assert resp.completion_tokens == 14
    assert resp.thinking_tokens == 2
    assert resp.reasoning == "step1step2"
    assert resp.prompt_ms == pytest.approx(123.5)
    assert resp.prompt_n == 27
    assert resp.cache_n == 100
    assert resp.leaked_thoughts == 1


async def test_local_watchdog_fake_clock_and_zero_sse_stall() -> None:
    events: list[JsonMap | str] = [
        _delta({"reasoning_content": "step 1"}),
        _delta({"reasoning_content": "step 2"}),
        _delta({"content": "Too late"}),
        "[DONE]",
    ]
    ticks = iter([0.0, 5.0, 20.0, 20.1])
    emitted: list[str] = []
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, content=_sse_bytes(events)))
    async with httpx.AsyncClient(transport=transport) as http:
        client = LocalLlamaClient(http, _llm_cfg(), clock=lambda: next(ticks))
        resp = await client.stream_chat(
            [{"role": "user", "content": "Think"}],
            [],
            temperature=0.2,
            max_tokens=600,
            thinking=True,
            thinking_budget=120,
            watchdog_seconds=18.0,
            on_token=emitted.append,
        )
    assert resp.watchdog_tripped is True
    assert resp.text == ""
    assert resp.reasoning == "step 1step 2"
    assert resp.leaked_thoughts == 0
    assert emitted == []

    stall_stream = _StagedByteStream([(0.25, _sse_bytes([_delta({"content": "late"}), "[DONE]"]))])
    stall_transport = httpx.MockTransport(lambda _r: httpx.Response(200, stream=stall_stream))
    async with httpx.AsyncClient(transport=stall_transport) as http:
        client = LocalLlamaClient(http, _llm_cfg())
        stalled = await client.stream_chat(
            [{"role": "user", "content": "Stall"}],
            [],
            temperature=0.2,
            max_tokens=600,
            thinking=True,
            watchdog_seconds=0.05,
        )
    assert stalled.watchdog_tripped is True
    assert stalled.text == ""


async def test_local_tokenize_overflow_marker_and_sse_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tokenize":
            body = json.loads(request.content.decode("utf-8"))
            if body["content"] == "bad":
                return httpx.Response(500, text="server error")
            return httpx.Response(200, json={"tokens": [1, 2, 3, 4]})
        msg = json.loads(request.content.decode("utf-8"))["messages"][0]["content"]
        if msg == "overflow":
            return httpx.Response(400, json={"error": {"type": "exceed_context_size_error"}})
        if msg == "sse_err":
            err_evt: JsonMap = {"error": {"code": 503, "message": "slot busy"}}
            return httpx.Response(200, content=_sse_bytes([err_evt]))
        if msg == "timeout":
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(503, text="busy")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LocalLlamaClient(http, _llm_cfg())
        assert await client.tokenize("hello") == 4
        with pytest.raises(LLMUnavailableError):
            await client.tokenize("bad")
        with pytest.raises(ContextOverflowError):
            await client.stream_chat(
                [{"role": "user", "content": "overflow"}], [], temperature=0.2, max_tokens=100
            )
        with pytest.raises(LLMUnavailableError):
            await client.stream_chat(
                [{"role": "user", "content": "sse_err"}], [], temperature=0.2, max_tokens=100
            )
        with pytest.raises(LLMUnavailableError):
            await client.stream_chat(
                [{"role": "user", "content": "timeout"}], [], temperature=0.2, max_tokens=100
            )


async def test_gemini_key_precedence_is_configured_and_thought_filtering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_AI_KEY", "   ")
    monkeypatch.setenv("GEMINI_API_KEY", "from-gemini-env")
    monkeypatch.setenv("GOOGLE_API_KEY", "from-google-env")

    captured_req: list[httpx.Request] = []
    captured_body: list[JsonMap] = []
    events = [
        _gem_chunk(
            [
                {"text": ""},
                {"text": "internal thought", "thought": True},
                {"text": "Ottawa ", "thoughtSignature": "sig-a"},
            ]
        ),
        _gem_chunk(
            [{"text": "is the capital."}],
            usage={"promptTokenCount": 55, "candidatesTokenCount": 12, "thoughtsTokenCount": 19},
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured_req.append(request)
        captured_body.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=_sse_bytes(events))

    tokens: list[str] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GeminiClient(http, _gemini_cfg())
        assert client.is_configured is True
        resp = await client.stream_chat(
            "Be concise.",
            [{"role": "user", "parts": [{"text": "Capital?"}]}],
            on_token=tokens.append,
        )

        monkeypatch.setenv("GOOGLE_AI_KEY", "  pi-primary-key  ")
        primary = GeminiClient(http, _gemini_cfg())
        await primary.stream_chat("Sys", [{"role": "user", "parts": [{"text": "Hi"}]}])

    assert captured_req[0].headers["x-goog-api-key"] == "from-gemini-env"
    assert captured_req[1].headers["x-goog-api-key"] == "pi-primary-key"
    assert "from-gemini-env" not in str(captured_req[0].url)
    assert captured_req[0].url.params["alt"] == "sse"
    gen_cfg = captured_body[0]["generationConfig"]
    assert isinstance(gen_cfg, dict)
    assert gen_cfg["thinkingConfig"] == {"thinkingLevel": "LOW", "includeThoughts": False}
    assert tokens == ["Ottawa ", "is the capital."]
    assert resp.text == "Ottawa is the capital."
    assert resp.prompt_tokens == 55
    assert resp.completion_tokens == 12
    assert resp.thinking_tokens == 19
    assert resp.leaked_thoughts == 1
    assert len(resp.gemini_raw_parts) == 3
    assert resp.gemini_raw_parts[1]["thoughtSignature"] == "sig-a"


async def test_gemini_25_budget_and_thought_signature_function_call() -> None:
    captured_body: list[JsonMap] = []
    events = [
        _gem_chunk(
            [
                {"text": "", "thoughtSignature": "sig-empty"},
                {
                    "functionCall": {"name": "add_timer", "args": {"name": "tea", "minutes": 5}},
                    "thoughtSignature": "sig-call",
                },
            ]
        )
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=_sse_bytes(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GeminiClient(http, _gemini_cfg(model_name="gemini-2.5-flash"), api_key="key-25")
        resp = await client.stream_chat(
            "System",
            [{"role": "user", "parts": [{"text": "Timer 5 min"}]}],
            [{"name": "add_timer", "description": "Add timer"}],
        )

    gen_cfg = captured_body[0]["generationConfig"]
    assert isinstance(gen_cfg, dict)
    assert gen_cfg["thinkingConfig"] == {"thinkingBudget": 512, "includeThoughts": False}
    assert "tools" in captured_body[0]
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].call_id == "gemini_0"
    assert resp.tool_calls[0].name == "add_timer"
    assert resp.tool_calls[0].arguments == {"name": "tea", "minutes": 5}
    assert resp.gemini_raw_parts[0] == {"text": "", "thoughtSignature": "sig-empty"}
    assert resp.gemini_raw_parts[1]["thoughtSignature"] == "sig-call"


async def test_gemini_thought_frame_does_not_disarm_ttft_timeout() -> None:
    stream = _StagedByteStream(
        [
            (0.0, _sse_bytes([_gem_chunk([{"text": "thinking...", "thought": True}])])),
            (0.25, _sse_bytes([_gem_chunk([{"text": "too late"}])])),
        ]
    )
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, stream=stream))
    async with httpx.AsyncClient(transport=transport) as http:
        client = GeminiClient(http, _gemini_cfg(ttft_timeout_s=0.05), api_key="k")
        with pytest.raises(LLMUnavailableError):
            await client.stream_chat("Sys", [{"role": "user", "parts": [{"text": "Hi"}]}])


async def test_on_token_timeout_error_propagates_after_disarm() -> None:
    def boom(_token: str) -> None:
        raise TimeoutError("downstream callback timeout")

    local_transport = httpx.MockTransport(
        lambda _r: httpx.Response(200, content=_sse_bytes([_delta({"content": "Hi"}), "[DONE]"]))
    )
    async with httpx.AsyncClient(transport=local_transport) as http:
        client = LocalLlamaClient(http, _llm_cfg())
        with pytest.raises(TimeoutError, match="downstream callback timeout"):
            await client.stream_chat(
                [{"role": "user", "content": "Hi"}],
                [],
                temperature=0.2,
                max_tokens=100,
                thinking=True,
                watchdog_seconds=5.0,
                on_token=boom,
            )

    gem_transport = httpx.MockTransport(
        lambda _r: httpx.Response(200, content=_sse_bytes([_gem_chunk([{"text": "Hi"}])]))
    )
    async with httpx.AsyncClient(transport=gem_transport) as http:
        gem_client = GeminiClient(http, _gemini_cfg(ttft_timeout_s=5.0), api_key="k")
        with pytest.raises(TimeoutError, match="downstream callback timeout"):
            await gem_client.stream_chat(
                "Sys", [{"role": "user", "parts": [{"text": "Hi"}]}], on_token=boom
            )


async def test_local_leaked_thoughts_branches_and_prompt_ms_guards() -> None:
    cases: tuple[tuple[list[JsonMap | str], bool, int], ...] = (
        ([_delta({"reasoning_content": "secret"}), _delta({"content": "ok"}), "[DONE]"], False, 1),
        ([_delta({"content": "<think>secret</think>ok"}), "[DONE]"], True, 1),
        ([_delta({"content": "stray</think>ok"}), "[DONE]"], False, 1),
        (
            [
                _delta({"content": "ok"}),
                {"choices": [], "timings": {"prompt_ms": -5.0}},
                "[DONE]",
            ],
            False,
            0,
        ),
        (
            [
                _delta({"content": "ok"}),
                {"choices": [], "timings": {"prompt_ms": float("nan")}},
                "[DONE]",
            ],
            False,
            0,
        ),
        (
            [
                _delta({"content": "ok"}),
                {"choices": [], "timings": {"prompt_ms": 10**400}},
                "[DONE]",
            ],
            False,
            0,
        ),
    )
    for events, thinking, expected_leaks in cases:
        transport = httpx.MockTransport(
            lambda _r, ev=events: httpx.Response(200, content=_sse_bytes(ev))
        )
        async with httpx.AsyncClient(transport=transport) as http:
            resp = await LocalLlamaClient(http, _llm_cfg()).stream_chat(
                [{"role": "user", "content": "Hi"}],
                [],
                temperature=0.2,
                max_tokens=100,
                thinking=thinking,
            )
        assert resp.leaked_thoughts == expected_leaks
        assert resp.prompt_ms is None


async def test_gemini_http_error_status_code_and_safe_reason() -> None:
    secret = "raw-secret-token"
    cases: tuple[tuple[str, int, str, LLMErrorReason | None], ...] = (
        ("bad_key", 400, f"API_KEY_INVALID for {secret}", "invalid_api_key"),
        ("bad_think", 400, f"Invalid thinkingLevel for {secret}", "thinking_config"),
        ("bad_sig", 400, f"Missing thought_signature for {secret}", "thought_signature"),
        ("other", 400, f"Malformed schema {secret}", None),
    )
    by_prompt = {prompt: (status, body) for prompt, status, body, _ in cases}

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content.decode("utf-8"))["contents"][0]["parts"][0]["text"]
        status, body = by_prompt[prompt]
        return httpx.Response(status, text=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = GeminiClient(http, _gemini_cfg(), api_key=secret)
        for prompt, status, _, expected_reason in cases:
            with pytest.raises(LLMError) as exc_info:
                await client.stream_chat("Sys", [{"role": "user", "parts": [{"text": prompt}]}])
            assert exc_info.value.status_code == status
            assert exc_info.value.reason == expected_reason
            assert secret not in str(exc_info.value)


async def test_gemini_errors_missing_key_sse_error_redaction_and_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_key in ("GOOGLE_AI_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(env_key, raising=False)
    secret = "super-secret-gemini-key"

    def handler(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content.decode("utf-8"))["contents"][0]["parts"][0]["text"]
        if prompt == "overflow":
            return httpx.Response(400, text="The input token count exceeds the maximum")
        if prompt == "sse_err":
            return httpx.Response(
                200, content=_sse_bytes([{"error": {"code": 500, "message": secret}}])
            )
        if prompt == "rate":
            return httpx.Response(429, text=f"quota error for {secret}")
        return httpx.Response(500, text=f"internal failure {secret}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        missing = GeminiClient(http, _gemini_cfg())
        assert missing.is_configured is False
        with pytest.raises(LLMUnavailableError):
            await missing.stream_chat("Sys", [{"role": "user", "parts": [{"text": "hi"}]}])

        client = GeminiClient(http, _gemini_cfg(), api_key=secret)
        with pytest.raises(ContextOverflowError):
            await client.stream_chat("Sys", [{"role": "user", "parts": [{"text": "overflow"}]}])
        with pytest.raises(LLMUnavailableError) as sse_err:
            await client.stream_chat("Sys", [{"role": "user", "parts": [{"text": "sse_err"}]}])
        assert secret not in str(sse_err.value)
        with pytest.raises(LLMUnavailableError) as rate_err:
            await client.stream_chat("Sys", [{"role": "user", "parts": [{"text": "rate"}]}])
        assert secret not in str(rate_err.value)


async def _chat(
    client: LocalLlamaClient, text: str = "hi", *, thinking: bool = False
) -> LLMResponse:
    return await client.stream_chat(
        [{"role": "user", "content": text}],
        [],
        temperature=0.2,
        max_tokens=100,
        thinking=thinking,
    )


async def test_local_think_ban_logit_bias_caches_under_contention_and_omits_when_thinking() -> (
    None
):
    tokenize_reqs: list[JsonMap] = []
    chat_reqs: list[JsonMap] = []
    ok_sse = _sse_bytes([_delta({"content": "ok"}), "[DONE]"])

    async def handler(request: httpx.Request) -> httpx.Response:
        body: JsonMap = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/tokenize":
            await asyncio.sleep(0)
            tokenize_reqs.append(body)
            tid = 151667 if body["content"] == "<think>" else 151668
            return httpx.Response(200, json={"tokens": [tid]})
        chat_reqs.append(body)
        return httpx.Response(200, content=ok_sse)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LocalLlamaClient(http, _llm_cfg())
        await _chat(client, "Think", thinking=True)
        assert tokenize_reqs == []
        assert "logit_bias" not in chat_reqs[0]

        await asyncio.gather(_chat(client, "A"), _chat(client, "B"))
        await _chat(client, "Think again", thinking=True)

    assert tokenize_reqs == [
        {"content": "<think>", "add_special": False, "parse_special": True},
        {"content": "</think>", "add_special": False, "parse_special": True},
    ]
    assert chat_reqs[1]["logit_bias"] == [[151667, False], [151668, False]]
    assert chat_reqs[2]["logit_bias"] == [[151667, False], [151668, False]]
    assert "logit_bias" not in chat_reqs[3]


@pytest.mark.parametrize(
    ("token_map", "expected_bias"),
    [
        ({"<think>": [10, 20], "</think>": [True]}, None),
        ({"<think>": [-1], "</think>": []}, None),
        ({"<think>": [77], "</think>": [77]}, [[77, False]]),
        ({"<think>": [10, 20], "</think>": [88]}, [[88, False]]),
    ],
)
async def test_local_think_ban_skips_invalid_ids_and_deduplicates(
    token_map: dict[str, list[object]],
    expected_bias: list[list[int | bool]] | None,
) -> None:
    ok_sse = _sse_bytes([_delta({"content": "ok"}), "[DONE]"])
    tokenize_hits = 0
    chat_reqs: list[JsonMap] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tokenize_hits
        body: JsonMap = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/tokenize":
            tokenize_hits += 1
            return httpx.Response(200, json={"tokens": token_map[str(body["content"])]})
        chat_reqs.append(body)
        return httpx.Response(200, content=ok_sse)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LocalLlamaClient(http, _llm_cfg())
        await _chat(client, "1")
        await _chat(client, "2")

    assert tokenize_hits == 2
    for req in chat_reqs:
        if expected_bias is None:
            assert "logit_bias" not in req
        else:
            assert req["logit_bias"] == expected_bias


@pytest.mark.parametrize(
    "make_resp",
    [
        lambda: httpx.Response(404, text="not found"),
        lambda: httpx.Response(200, text="not json"),
        lambda: httpx.Response(200, json={"unexpected": 1}),
    ],
)
async def test_local_think_ban_permanent_failures_cache_empty(
    make_resp: Callable[[], httpx.Response],
) -> None:
    ok_sse = _sse_bytes([_delta({"content": "ok"}), "[DONE]"])
    tok_hits = 0
    chat_reqs: list[JsonMap] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tok_hits
        if request.url.path == "/tokenize":
            tok_hits += 1
            return make_resp()
        chat_reqs.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=ok_sse)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LocalLlamaClient(http, _llm_cfg())
        r1 = await _chat(client, "1")
        r2 = await _chat(client, "2")

    assert (r1.text, r2.text) == ("ok", "ok")
    assert tok_hits == 1
    assert all("logit_bias" not in req for req in chat_reqs)


async def test_local_think_ban_transient_and_partial_failures_retry_until_recovery() -> None:
    ok_sse = _sse_bytes([_delta({"content": "ok"}), "[DONE]"])
    phase = 0
    tok_hits = 0
    chat_reqs: list[JsonMap] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal tok_hits
        if request.url.path == "/tokenize":
            tok_hits += 1
            tag = json.loads(request.content.decode("utf-8"))["content"]
            if phase == 0:
                raise httpx.ConnectError("booting")
            if phase == 1:
                return (
                    httpx.Response(200, json={"tokens": [201]})
                    if tag == "<think>"
                    else httpx.Response(503, text="loading model")
                )
            if phase == 2:
                return (
                    httpx.Response(200, json={"tokens": [201]})
                    if tag == "<think>"
                    else httpx.Response(408, text="timeout")
                )
            return httpx.Response(200, json={"tokens": [201 if tag == "<think>" else 202]})
        chat_reqs.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=ok_sse)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = LocalLlamaClient(http, _llm_cfg())
        await _chat(client, "1")
        phase = 1
        await _chat(client, "2")
        phase = 2
        await _chat(client, "3")
        phase = 3
        await _chat(client, "4")
        await _chat(client, "5")

    assert all("logit_bias" not in req for req in chat_reqs[:3])
    assert chat_reqs[3]["logit_bias"] == [[201, False], [202, False]]
    assert chat_reqs[4]["logit_bias"] == [[201, False], [202, False]]
    assert tok_hits == 7
