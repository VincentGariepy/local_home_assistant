from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import os
import string
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, NoReturn

import httpx

from core.config import GeminiConfig, LLMConfig, ThinkingLevel
from tools.registry import JsonMap

__all__ = [
    "ContextOverflowError",
    "GeminiClient",
    "LLMError",
    "LLMErrorReason",
    "LLMResponse",
    "LLMUnavailableError",
    "LocalLlamaClient",
    "OnTokenCallback",
    "ToolCallRequest",
]

type OnTokenCallback = Callable[[str], Awaitable[None] | None]
type LLMErrorReason = Literal["invalid_api_key", "thinking_config", "thought_signature"]
type _LogitBias = tuple[tuple[int, Literal[False]], ...]

_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
_GEMINI_ENV_KEYS: tuple[str, ...] = ("GOOGLE_AI_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")
_GEMINI_25_BUDGETS: dict[ThinkingLevel, int] = {
    "MINIMAL": 0,
    "LOW": 512,
    "MEDIUM": 2048,
    "HIGH": 4096,
}
_OVERFLOW_MARKERS: tuple[str, ...] = (
    "exceeds the available context size",
    "exceed_context_size_error",
    "context length",
    "n_ctx",
    "too many tokens",
    "exceeds the maximum number of tokens",
    "input token count",
)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
# ASCII-only lowering keeps string indices aligned even on multi-codepoint Unicode like 'İ'
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


class LLMError(Exception):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        reason: LLMErrorReason | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.reason = reason


class LLMUnavailableError(LLMError):
    pass


class ContextOverflowError(LLMError):
    pass


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    call_id: str
    name: str
    arguments: str | JsonMap


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCallRequest, ...]
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int
    ttft_ms: float
    elapsed_ms: float
    watchdog_tripped: bool = False
    gemini_raw_parts: tuple[JsonMap, ...] = ()
    reasoning: str = ""
    prompt_ms: float | None = None
    prompt_n: int | None = None
    cache_n: int | None = None
    leaked_thoughts: int = 0


def _trailing_prefix_len(lower_text: str, tag: str) -> int:
    for size in range(min(len(lower_text), len(tag) - 1), 0, -1):
        if lower_text.endswith(tag[:size]):
            return size
    return 0


class _ThinkTagStripper:
    """Incrementally strips <think>...</think> blocks split across SSE token chunks."""

    def __init__(self) -> None:
        self._in_think = False
        self._pending = ""
        self.saw_think_tag = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        buf = self._pending + chunk
        self._pending = ""
        emitted: list[str] = []

        while buf:
            tag = _THINK_CLOSE if self._in_think else _THINK_OPEN
            lower = buf.translate(_ASCII_LOWER)
            idx = lower.find(tag)
            if idx != -1:
                if not self._in_think and idx > 0:
                    emitted.append(buf[:idx])
                buf = buf[idx + len(tag) :]
                if not self._in_think:
                    self.saw_think_tag = True
                self._in_think = not self._in_think
                continue
            keep = _trailing_prefix_len(lower, tag)
            if not self._in_think:
                emitted.append(buf[:-keep] if keep else buf)
            self._pending = buf[-keep:] if keep else ""
            buf = ""

        return "".join(emitted)

    def flush(self) -> str:
        remainder = "" if self._in_think else self._pending
        self._pending = ""
        self._in_think = False
        return remainder


@dataclass(slots=True)
class _ToolCallBuilder:
    call_id: str
    name: str = ""
    arguments: str = ""


@dataclass(slots=True)
class _StreamState:
    first_token_ts: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0

    def mark_first_token(self, clock: Callable[[], float]) -> None:
        if self.first_token_ts is None:
            self.first_token_ts = clock()


@dataclass(slots=True)
class _LlamaAccumulator(_StreamState):
    content_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    tool_builders: dict[int, _ToolCallBuilder] = field(default_factory=dict)
    stripper: _ThinkTagStripper = field(default_factory=_ThinkTagStripper)
    has_usage: bool = False
    has_reasoning_tokens: bool = False
    timings_prompt_ms: float | None = None
    timings_cache_n: int | None = None
    timings_prompt_n: int | None = None
    timings_predicted_n: int | None = None


@dataclass(slots=True)
class _GeminiAccumulator(_StreamState):
    text_parts: list[str] = field(default_factory=list)
    raw_parts: list[JsonMap] = field(default_factory=list)
    calls: list[ToolCallRequest] = field(default_factory=list)
    leaked_thoughts: int = 0


def _as_map(value: object) -> JsonMap:
    return value if isinstance(value, dict) else {}


def _as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        num = float(value)
    except OverflowError:
        return None
    return num if math.isfinite(num) and num >= 0.0 else None


def _build_timeout(connect_s: float, read_s: float) -> httpx.Timeout:
    return httpx.Timeout(connect=connect_s, read=read_s, write=read_s, pool=connect_s)


def _timings_ms(start: float, first_ts: float | None, now: float) -> tuple[float, float]:
    elapsed_ms = max(0.0, (now - start) * 1000.0)
    ttft_ms = max(0.0, (first_ts - start) * 1000.0) if first_ts is not None else elapsed_ms
    return elapsed_ms, ttft_ms


def _classify_http_error_reason(lowered: str) -> LLMErrorReason | None:
    if "api key" in lowered or "api_key_invalid" in lowered:
        return "invalid_api_key"
    if "thought_signature" in lowered or "thought signature" in lowered:
        return "thought_signature"
    if "thinking" in lowered or "thinkinglevel" in lowered or "thinkingbudget" in lowered:
        return "thinking_config"
    return None


def _raise_http_error(provider: str, status_code: int, body: str) -> NoReturn:
    # Never interpolate raw error bodies into exceptions to avoid leaking backend secrets
    lowered = body.lower()
    reason = _classify_http_error_reason(lowered)
    if status_code == 400 and any(m in lowered for m in _OVERFLOW_MARKERS):
        raise ContextOverflowError(
            f"{provider} context window exceeded.", status_code=status_code, reason=reason
        )
    if status_code == 429 or status_code >= 500:
        raise LLMUnavailableError(
            f"{provider} returned HTTP {status_code}.", status_code=status_code, reason=reason
        )
    raise LLMError(
        f"{provider} returned HTTP {status_code}.", status_code=status_code, reason=reason
    )


def _check_sse_error(provider: str, chunk: JsonMap) -> None:
    err = chunk.get("error")
    if not err:
        return
    if isinstance(err, dict):
        code = _as_int(err.get("code")) or 500
        body = json.dumps(err)
    else:
        code = 500
        body = str(err)
    _raise_http_error(provider, code, body)


async def _emit_token(on_token: OnTokenCallback | None, token: str) -> None:
    if on_token is None or not token:
        return
    result = on_token(token)
    if inspect.isawaitable(result):
        await result


async def _read_error_body(response: httpx.Response) -> str:
    return (await response.aread()).decode("utf-8", errors="replace")


async def _iter_sse_json(
    response: httpx.Response, *, stop_token: str | None = None
) -> AsyncIterator[JsonMap]:
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if not body:
            continue
        if stop_token is not None and body == stop_token:
            break
        try:
            parsed: object = json.loads(body)
        except ValueError:
            raise LLMUnavailableError("Malformed JSON payload in SSE stream.") from None
        if not isinstance(parsed, dict):
            raise LLMUnavailableError("Expected JSON object in SSE stream.")
        yield parsed


def _merge_llama_tool_deltas(
    builders: dict[int, _ToolCallBuilder], raw_deltas: list[object]
) -> None:
    for delta_obj in raw_deltas:
        delta = _as_map(delta_obj)
        index = _as_int(delta.get("index")) or 0
        builder = builders.setdefault(index, _ToolCallBuilder(call_id=f"call_{index}"))
        if isinstance(call_id := delta.get("id"), str) and call_id:
            builder.call_id = call_id
        fn = _as_map(delta.get("function"))
        # llama-server emits cumulative prefixes for function.name rather than diffs
        if isinstance(name := fn.get("name"), str) and name:
            builder.name = (
                name if (not builder.name or name.startswith(builder.name)) else builder.name + name
            )
        if isinstance(args := fn.get("arguments"), str) and args:
            builder.arguments += args


def _resolve_gemini_api_key(api_key: str | None) -> str:
    if api_key is not None:
        return api_key.strip()
    for env_key in _GEMINI_ENV_KEYS:
        candidate = os.environ.get(env_key, "").strip()
        if candidate:
            return candidate
    return ""


def _gemini_thinking_config(model_name: str, level: ThinkingLevel) -> JsonMap:
    if model_name.startswith("gemini-2.5"):
        return {"thinkingBudget": _GEMINI_25_BUDGETS[level], "includeThoughts": False}
    return {"thinkingLevel": level, "includeThoughts": False}


class LocalLlamaClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        cfg: LLMConfig,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        self._cfg = cfg
        self._base_url = cfg.base_url.rstrip("/")
        self._clock = clock
        self._timeout = _build_timeout(cfg.connect_timeout_s, cfg.read_timeout_s)
        self._think_ban_bias: _LogitBias | None = None
        self._think_ban_lock = asyncio.Lock()

    async def _post_tokenize(
        self,
        content: str,
        *,
        add_special: bool | None = None,
        parse_special: bool | None = None,
    ) -> list[object]:
        req_body: JsonMap = {"content": content}
        if add_special is not None:
            req_body["add_special"] = add_special
        if parse_special is not None:
            req_body["parse_special"] = parse_special
        try:
            resp = await self._client.post(
                f"{self._base_url}/tokenize", json=req_body, timeout=self._timeout
            )
        except httpx.HTTPError:
            raise LLMUnavailableError("Local llama-server tokenize request failed.") from None

        if resp.status_code in (408, 429) or resp.status_code >= 500:
            raise LLMUnavailableError(
                f"Local llama-server tokenize returned HTTP {resp.status_code}.",
                status_code=resp.status_code,
            )
        if not resp.is_success:
            raise LLMError(
                f"Local llama-server tokenize returned HTTP {resp.status_code}.",
                status_code=resp.status_code,
            )
        try:
            payload: object = resp.json()
        except ValueError:
            raise LLMError("Local llama-server tokenize returned invalid JSON.") from None

        tokens = _as_map(payload).get("tokens")
        if not isinstance(tokens, list):
            raise LLMError("Local llama-server tokenize response missing tokens list.")
        return tokens

    async def _get_think_ban_bias(self) -> _LogitBias:
        if (cached := self._think_ban_bias) is not None:
            return cached
        async with self._think_ban_lock:
            if self._think_ban_bias is not None:
                return self._think_ban_bias
            token_ids: list[int] = []
            try:
                for tag in (_THINK_OPEN, _THINK_CLOSE):
                    # add_special=False avoids BOS prefixes hiding single-token special tags
                    tokens = await self._post_tokenize(
                        tag, add_special=False, parse_special=True
                    )
                    if (
                        len(tokens) == 1
                        and (tid := _as_int(tokens[0])) is not None
                        and tid >= 0
                        and tid not in token_ids
                    ):
                        token_ids.append(tid)
            except LLMUnavailableError:
                return ()
            except LLMError:
                self._think_ban_bias = ()
                return ()
            bias: _LogitBias = tuple((tid, False) for tid in token_ids)
            self._think_ban_bias = bias
            return bias

    async def tokenize(self, text: str) -> int:
        try:
            return len(await self._post_tokenize(text))
        except LLMUnavailableError:
            raise
        except LLMError as exc:
            raise LLMUnavailableError(str(exc), status_code=exc.status_code) from None

    async def stream_chat(
        self,
        messages: Sequence[JsonMap],
        tools: Sequence[JsonMap],
        *,
        temperature: float,
        max_tokens: int,
        thinking: bool = False,
        thinking_budget: int = 0,
        watchdog_seconds: float | None = None,
        on_token: OnTokenCallback | None = None,
    ) -> LLMResponse:
        payload: JsonMap = {
            "model": self._cfg.model_name,
            "messages": list(messages),
            "stream": True,
            "stream_options": {"include_usage": True},
            "cache_prompt": True,
            "temperature": temperature,
            "top_k": self._cfg.top_k,
            "repeat_penalty": self._cfg.repeat_penalty,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "thinking_budget_tokens": thinking_budget if thinking else 0,
        }
        if tools:
            payload["tools"] = list(tools)
        if not thinking and (think_ban_bias := await self._get_think_ban_bias()):
            payload["logit_bias"] = think_ban_bias

        start = self._clock()
        acc = _LlamaAccumulator()
        watchdog_tripped = False
        wd_limit = watchdog_seconds if (watchdog_seconds is not None and thinking) else None

        try:
            async with self._client.stream(
                "POST",
                f"{self._base_url}/v1/chat/completions",
                json=payload,
                timeout=self._timeout,
            ) as resp:
                if resp.is_error:
                    body = await _read_error_body(resp)
                    _raise_http_error("Local llama-server", resp.status_code, body)

                wd_cm: asyncio.Timeout | None = None
                try:
                    async with asyncio.timeout(wd_limit) as wd_cm:
                        async for chunk in _iter_sse_json(resp, stop_token="[DONE]"):
                            _check_sse_error("Local llama-server", chunk)
                            await self._consume_chunk(acc, chunk, wd_cm, on_token)
                            if (
                                watchdog_seconds is not None
                                and (thinking or acc.reasoning_parts)
                                and not acc.content_parts
                                and not acc.tool_builders
                                and (self._clock() - start) > watchdog_seconds
                            ):
                                watchdog_tripped = True
                                break
                except TimeoutError:
                    if wd_cm is None or not wd_cm.expired():
                        raise
                    watchdog_tripped = True
        except httpx.HTTPError:
            raise LLMUnavailableError("Local llama-server request failed.") from None

        if not watchdog_tripped and (tail := acc.stripper.flush()):
            acc.mark_first_token(self._clock)
            acc.content_parts.append(tail)
            await _emit_token(on_token, tail)

        return self._build_response(
            acc, start=start, thinking=thinking, watchdog_tripped=watchdog_tripped
        )

    def _build_response(
        self,
        acc: _LlamaAccumulator,
        *,
        start: float,
        thinking: bool,
        watchdog_tripped: bool,
    ) -> LLMResponse:
        elapsed_ms, ttft_ms = _timings_ms(start, acc.first_token_ts, self._clock())
        if acc.has_usage:
            prompt_tokens = acc.prompt_tokens
            comp_tokens = acc.completion_tokens
        else:
            prompt_tokens = (acc.timings_cache_n or 0) + (acc.timings_prompt_n or 0)
            comp_tokens = acc.timings_predicted_n or 0

        thinking_tokens = acc.thinking_tokens
        if not acc.has_reasoning_tokens and acc.reasoning_parts:
            est = len(acc.reasoning_parts)
            thinking_tokens = min(comp_tokens, est) if comp_tokens > 0 else est

        text = "".join(acc.content_parts)
        reasoning = "".join(acc.reasoning_parts)
        leaked = int(
            acc.stripper.saw_think_tag
            or _THINK_CLOSE in text.translate(_ASCII_LOWER)
            or (not thinking and bool(reasoning.strip()))
        )
        calls = tuple(
            ToolCallRequest(call_id=b.call_id, name=b.name, arguments=b.arguments)
            for _, b in sorted(acc.tool_builders.items())
            if b.name
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            model_name=self._cfg.model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=comp_tokens,
            thinking_tokens=thinking_tokens,
            ttft_ms=ttft_ms,
            elapsed_ms=elapsed_ms,
            watchdog_tripped=watchdog_tripped,
            reasoning=reasoning,
            prompt_ms=acc.timings_prompt_ms,
            prompt_n=acc.timings_prompt_n,
            cache_n=acc.timings_cache_n,
            leaked_thoughts=leaked,
        )

    async def _consume_chunk(
        self,
        acc: _LlamaAccumulator,
        chunk: JsonMap,
        wd_cm: asyncio.Timeout,
        on_token: OnTokenCallback | None,
    ) -> None:
        if usage := _as_map(chunk.get("usage")):
            acc.has_usage = True
            if (pt := _as_int(usage.get("prompt_tokens"))) is not None:
                acc.prompt_tokens = pt
            if (ct := _as_int(usage.get("completion_tokens"))) is not None:
                acc.completion_tokens = ct
            details = _as_map(usage.get("completion_tokens_details"))
            if (rt := _as_int(details.get("reasoning_tokens"))) is not None:
                acc.thinking_tokens = rt
                acc.has_reasoning_tokens = True

        if timings := _as_map(chunk.get("timings")):
            if (pms := _as_float(timings.get("prompt_ms"))) is not None:
                acc.timings_prompt_ms = pms
            if (cn := _as_int(timings.get("cache_n"))) is not None:
                acc.timings_cache_n = cn
            if (pn := _as_int(timings.get("prompt_n"))) is not None:
                acc.timings_prompt_n = pn
            if (pred := _as_int(timings.get("predicted_n"))) is not None:
                acc.timings_predicted_n = pred

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        delta = _as_map(_as_map(choices[0]).get("delta"))

        if isinstance(reasoning := delta.get("reasoning_content"), str) and reasoning:
            acc.reasoning_parts.append(reasoning)

        if (
            isinstance(content := delta.get("content"), str)
            and content
            and (cleaned := acc.stripper.feed(content))
        ):
            acc.mark_first_token(self._clock)
            wd_cm.reschedule(None)
            acc.content_parts.append(cleaned)
            await _emit_token(on_token, cleaned)

        if isinstance(tool_deltas := delta.get("tool_calls"), list) and tool_deltas:
            acc.mark_first_token(self._clock)
            wd_cm.reschedule(None)
            _merge_llama_tool_deltas(acc.tool_builders, tool_deltas)


class GeminiClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        cfg: GeminiConfig,
        *,
        api_key: str | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._client = client
        self._cfg = cfg
        self._api_key = _resolve_gemini_api_key(api_key)
        self._clock = clock
        self._timeout = _build_timeout(cfg.connect_timeout_s, cfg.read_timeout_s)

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def stream_chat(
        self,
        system_prompt: str,
        contents: Sequence[JsonMap],
        function_declarations: Sequence[JsonMap] = (),
        *,
        on_token: OnTokenCallback | None = None,
    ) -> LLMResponse:
        if not self._api_key:
            raise LLMUnavailableError("Gemini API key is not configured.")

        payload: JsonMap = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": list(contents),
            "generationConfig": {
                "temperature": self._cfg.temperature,
                "maxOutputTokens": self._cfg.max_output_tokens,
                "thinkingConfig": _gemini_thinking_config(
                    self._cfg.model_name, self._cfg.thinking_level
                ),
            },
        }
        if function_declarations:
            payload["tools"] = [{"functionDeclarations": list(function_declarations)}]

        url = f"{_GEMINI_API_BASE}/{self._cfg.model_name}:streamGenerateContent"
        headers = {"x-goog-api-key": self._api_key, "content-type": "application/json"}
        start = self._clock()
        acc = _GeminiAccumulator()

        ttft_cm: asyncio.Timeout | None = None
        try:
            async with asyncio.timeout(self._cfg.ttft_timeout_s) as ttft_cm:
                async with self._client.stream(
                    "POST",
                    url,
                    params={"alt": "sse"},
                    headers=headers,
                    json=payload,
                    timeout=self._timeout,
                ) as resp:
                    if resp.is_error:
                        ttft_cm.reschedule(None)
                        body = await _read_error_body(resp)
                        _raise_http_error("Gemini", resp.status_code, body)

                    async for chunk in _iter_sse_json(resp):
                        _check_sse_error("Gemini", chunk)
                        await self._consume_chunk(acc, chunk, start, ttft_cm, on_token)
        except TimeoutError:
            if ttft_cm is None or not ttft_cm.expired():
                raise
            raise LLMUnavailableError("Gemini request timed out before first token.") from None
        except httpx.HTTPError:
            raise LLMUnavailableError("Gemini request failed or timed out.") from None

        elapsed_ms, ttft_ms = _timings_ms(start, acc.first_token_ts, self._clock())
        return LLMResponse(
            text="".join(acc.text_parts),
            tool_calls=tuple(acc.calls),
            model_name=self._cfg.model_name,
            prompt_tokens=acc.prompt_tokens,
            completion_tokens=acc.completion_tokens,
            thinking_tokens=acc.thinking_tokens,
            ttft_ms=ttft_ms,
            elapsed_ms=elapsed_ms,
            gemini_raw_parts=tuple(acc.raw_parts),
            leaked_thoughts=acc.leaked_thoughts,
        )

    def _disarm_ttft(
        self, acc: _GeminiAccumulator, start: float, ttft_cm: asyncio.Timeout
    ) -> None:
        if acc.first_token_ts is not None:
            return
        now = self._clock()
        if (now - start) >= self._cfg.ttft_timeout_s:
            raise LLMUnavailableError("Gemini request timed out before first token.")
        acc.first_token_ts = now
        ttft_cm.reschedule(None)

    async def _consume_chunk(
        self,
        acc: _GeminiAccumulator,
        chunk: JsonMap,
        start: float,
        ttft_cm: asyncio.Timeout,
        on_token: OnTokenCallback | None,
    ) -> None:
        usage = _as_map(chunk.get("usageMetadata"))
        if (pt := _as_int(usage.get("promptTokenCount"))) is not None:
            acc.prompt_tokens = pt
        if (ct := _as_int(usage.get("candidatesTokenCount"))) is not None:
            acc.completion_tokens = ct
        if (tt := _as_int(usage.get("thoughtsTokenCount"))) is not None:
            acc.thinking_tokens = tt

        candidates = chunk.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            return
        parts = _as_map(_as_map(candidates[0]).get("content")).get("parts")
        if not isinstance(parts, list):
            return

        for raw_part in parts:
            part = _as_map(raw_part)
            if not part or part == {"text": ""}:
                continue
            # Preserve every signed or non-empty part verbatim so thoughtSignature survives
            acc.raw_parts.append(part)
            if part.get("thought") is True:
                acc.leaked_thoughts += 1
                continue
            if isinstance(text := part.get("text"), str) and text:
                self._disarm_ttft(acc, start, ttft_cm)
                acc.text_parts.append(text)
                await _emit_token(on_token, text)
            fn_call = _as_map(part.get("functionCall"))
            if isinstance(call_name := fn_call.get("name"), str) and call_name:
                self._disarm_ttft(acc, start, ttft_cm)
                args = copy.deepcopy(_as_map(fn_call.get("args")))
                acc.calls.append(
                    ToolCallRequest(
                        call_id=f"gemini_{len(acc.calls)}", name=call_name, arguments=args
                    )
                )
