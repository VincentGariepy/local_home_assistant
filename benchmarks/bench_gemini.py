from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import get_args

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks._common import (
    TOOLS,
    JsonMap,
    as_int,
    as_map,
    build_system_prompt,
    clip_preview,
    iter_sse_json,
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

_GEMINI_API = "https://generativelanguage.googleapis.com/v1beta/models"
_BRAVE_API = "https://api.search.brave.com/res/v1/web/search"
_UNSUPPORTED_SCHEMA_KEYS = frozenset({"default", "additionalProperties"})
_THINKING_LEVELS: tuple[ThinkingLevel, ...] = get_args(ThinkingLevel)
_GEMINI_25_BUDGETS: dict[ThinkingLevel, int] = {
    "MINIMAL": 0, "LOW": 512, "MEDIUM": 2048, "HIGH": 4096,
}
_THINKING_PROMPTS: tuple[tuple[str, str], ...] = (
    ("winter_tires", "Briefly explain why winter tires grip better in freezing weather."),
    ("drive_eta", "I leave Montreal at 2:15 PM for 145 km at 90 km/h. Roughly when do I arrive?"),
)
_SEARCH_PROMPT = "Search the web for the latest Debian stable release codename and summarize it."
_SYNTHETIC_SEARCH = "Debian 13 (Trixie) is the current Debian stable release with Linux 6.12+ LTS."


@dataclass(frozen=True, slots=True)
class GeminiToolCall:
    name: str
    args: JsonMap


@dataclass(frozen=True, slots=True)
class GeminiResult:
    text: str
    raw_parts: tuple[JsonMap, ...]
    tool_calls: tuple[GeminiToolCall, ...]
    has_thought_signature: bool
    leaked_thoughts: int
    ttft_ms: float
    elapsed_ms: float
    out_tokens: int | None
    think_tokens: int | None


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


def _strip_unsupported_schema(obj: object) -> object:
    if isinstance(obj, dict):
        return {
            key: _strip_unsupported_schema(val)
            for key, val in obj.items()
            if key not in _UNSUPPORTED_SCHEMA_KEYS
        }
    return [_strip_unsupported_schema(item) for item in obj] if isinstance(obj, list) else obj


def _gemini_function_declarations() -> list[JsonMap]:
    declarations: list[JsonMap] = []
    for tool in TOOLS:
        fn = as_map(tool.get("function"))
        if not fn:
            continue
        decl: JsonMap = {"name": fn["name"], "description": fn["description"]}
        params = as_map(fn.get("parameters"))
        # Gemini v1beta rejects OBJECT parameters with empty properties (e.g. list_timers)
        if as_map(params.get("properties")):
            decl["parameters"] = _strip_unsupported_schema(params)
        declarations.append(decl)
    return declarations


def _thinking_config(model: str, level: ThinkingLevel) -> JsonMap:
    if model.startswith("gemini-2.5"):
        return {"thinkingBudget": _GEMINI_25_BUDGETS[level], "includeThoughts": False}
    return {"thinkingLevel": level, "includeThoughts": False}


def _preview_result(result: GeminiResult) -> str:
    if result.text:
        return clip_preview(result.text)
    if result.tool_calls:
        return clip_preview(f"tool:{','.join(call.name for call in result.tool_calls)}")
    return ""


@dataclass(slots=True)
class _StreamState:
    text_parts: list[str]
    raw_parts: list[JsonMap]
    calls: list[GeminiToolCall]
    first_token_ts: float | None = None
    has_signature: bool = False
    leaked_thoughts: int = 0
    out_tokens: int | None = None
    think_tokens: int | None = None

    def mark_first_token(self) -> None:
        if self.first_token_ts is None:
            self.first_token_ts = time.perf_counter()


def _consume_chunk(state: _StreamState, chunk: JsonMap) -> None:
    usage = as_map(chunk.get("usageMetadata"))
    if (cand_tok := as_int(usage.get("candidatesTokenCount"))) is not None:
        state.out_tokens = cand_tok
    if (thk_tok := as_int(usage.get("thoughtsTokenCount"))) is not None:
        state.think_tokens = thk_tok
    candidates = chunk.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return
    parts = as_map(as_map(candidates[0]).get("content")).get("parts")
    if not isinstance(parts, list):
        return
    for raw_part in parts:
        part = as_map(raw_part)
        if not part or part == {"text": ""}:
            continue
        # Preserve every signed or non-empty part verbatim so thoughtSignature survives
        state.raw_parts.append(part)
        if "thoughtSignature" in part:
            state.has_signature = True
        if part.get("thought") is True:
            state.leaked_thoughts += 1
            continue
        if isinstance(text := part.get("text"), str) and text:
            state.mark_first_token()
            state.text_parts.append(text)
        function_call = as_map(part.get("functionCall"))
        if isinstance(call_name := function_call.get("name"), str) and call_name:
            state.mark_first_token()
            state.calls.append(
                GeminiToolCall(name=call_name, args=as_map(function_call.get("args")))
            )


def _web_search_query(call: GeminiToolCall) -> str | None:
    raw = call.args.get("query")
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


@dataclass(slots=True)
class GeminiRunner:
    client: httpx.Client
    api_key: str
    cfg: AppConfig
    prompts: PromptsConfig
    model: str
    location_keys: tuple[str, ...] = ()
    last_brave_ts: float = 0.0

    def stream(
        self, contents: list[JsonMap], level: ThinkingLevel, *, with_tools: bool
    ) -> GeminiResult:
        system_text = build_system_prompt(
            self.prompts, "neutral", location_keys=self.location_keys
        )
        payload: JsonMap = {
            "systemInstruction": {"parts": [{"text": system_text}]},
            "contents": contents,
            "generationConfig": {
                "temperature": self.cfg.gemini.temperature,
                "maxOutputTokens": self.cfg.gemini.max_output_tokens,
                "thinkingConfig": _thinking_config(self.model, level),
            },
        }
        if with_tools:
            payload["tools"] = [{"functionDeclarations": _gemini_function_declarations()}]

        url = f"{_GEMINI_API}/{self.model}:streamGenerateContent"
        headers = {"x-goog-api-key": self.api_key, "content-type": "application/json"}
        start = time.perf_counter()
        state = _StreamState(text_parts=[], raw_parts=[], calls=[])
        with self.client.stream(
            "POST", url, params={"alt": "sse"}, headers=headers, json=payload
        ) as resp:
            if resp.is_error:
                resp.read()
            resp.raise_for_status()
            for chunk in iter_sse_json(resp):
                _consume_chunk(state, chunk)

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        ttft_ms = (
            (state.first_token_ts - start) * 1000.0
            if state.first_token_ts is not None
            else elapsed_ms
        )
        return GeminiResult(
            text="".join(state.text_parts).strip(), raw_parts=tuple(state.raw_parts),
            tool_calls=tuple(state.calls), has_thought_signature=state.has_signature,
            leaked_thoughts=state.leaked_thoughts, ttft_ms=ttft_ms, elapsed_ms=elapsed_ms,
            out_tokens=state.out_tokens, think_tokens=state.think_tokens,
        )

    def brave_search(self, query: str, brave_key: str) -> str:
        # Pace free-tier Brave requests to respect the 1 req/sec rate limit
        wait = self.cfg.search.rate_limit_seconds - (time.monotonic() - self.last_brave_ts)
        if self.last_brave_ts > 0.0 and wait > 0.0:
            time.sleep(wait)
        resp = self.client.get(
            _BRAVE_API,
            headers={"X-Subscription-Token": brave_key, "Accept": "application/json"},
            params={"q": query, "count": self.cfg.search.max_results, "text_decorations": "false"},
            timeout=self.cfg.search.timeout_s,
        )
        self.last_brave_ts = time.monotonic()
        resp.raise_for_status()
        results = as_map(as_map(resp.json()).get("web")).get("results")
        if not isinstance(results, list) or not results:
            return "No search results found."
        lines: list[str] = []
        for raw in results[: self.cfg.search.max_results]:
            item = as_map(raw)
            title = str(item.get("title", "")).strip()
            desc = str(item.get("description", "")).strip()[:160]
            if title or desc:
                lines.append(f"{title}: {desc}")
        return "\n".join(lines) or "No search results found."

    def _execute_tool_call(self, call: GeminiToolCall, brave_key: str | None) -> str:
        if call.name == "web_search":
            query = _web_search_query(call)
            if query is None:
                return "Error: missing required 'query' argument for web_search."
            return self.brave_search(query, brave_key) if brave_key else _SYNTHETIC_SEARCH
        return f"Synthetic result for {call.name}: ok."

    def run_level_sweep(self, levels: tuple[ThinkingLevel, ...]) -> list[LevelOutcome]:
        outcomes: list[LevelOutcome] = []
        for level in levels:
            for prompt_id, prompt in _THINKING_PROMPTS:
                contents: list[JsonMap] = [{"role": "user", "parts": [{"text": prompt}]}]
                try:
                    result = self.stream(contents, level, with_tools=False)
                except httpx.HTTPStatusError as exc:
                    if (
                        exc.response.status_code != 400
                        or "thinking" not in exc.response.text.lower()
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
                sentences = len([s for s in re.split(r"[.!?]+", result.text) if s.strip()])
                outcomes.append(
                    LevelOutcome(
                        level=level, prompt_id=prompt_id, ttft_ms=result.ttft_ms,
                        elapsed_ms=result.elapsed_ms, out_tokens=result.out_tokens,
                        think_tokens=result.think_tokens, words=len(result.text.split()),
                        sentences=sentences, leaked_thoughts=result.leaked_thoughts,
                        unsupported=False, preview=clip_preview(result.text, limit=50),
                    )
                )
        return outcomes

    def run_tool_loop(self, brave_key: str | None) -> ToolLoopOutcome:
        level = self.cfg.gemini.thinking_level
        source = "brave" if brave_key else "synthetic"
        contents: list[JsonMap] = [{"role": "user", "parts": [{"text": _SEARCH_PROMPT}]}]
        first = self.stream(contents, level, with_tools=True)
        if not first.tool_calls:
            return ToolLoopOutcome(
                source=source, called_tools=(), has_thought_signature=first.has_thought_signature,
                turn1_ttft_ms=first.ttft_ms, turn2_ttft_ms=0.0, passed=False,
                preview=_preview_result(first),
            )
        response_parts: list[JsonMap] = [
            {
                "functionResponse": {
                    "name": call.name,
                    "response": {"result": self._execute_tool_call(call, brave_key)},
                }
            }
            for call in first.tool_calls
        ]
        # Gemini REST requires raw model parts echoed verbatim and one functionResponse per call
        contents.append({"role": "model", "parts": list(first.raw_parts)})
        contents.append({"role": "user", "parts": response_parts})
        second = self.stream(contents, level, with_tools=True)
        called_names = tuple(call.name for call in first.tool_calls)
        has_valid_search = any(
            call.name == "web_search" and _web_search_query(call) is not None
            for call in first.tool_calls
        )
        passed = has_valid_search and bool(second.text) and second.leaked_thoughts == 0
        return ToolLoopOutcome(
            source=source, called_tools=called_names,
            has_thought_signature=first.has_thought_signature, turn1_ttft_ms=first.ttft_ms,
            turn2_ttft_ms=second.ttft_ms, passed=passed, preview=_preview_result(second),
        )

    def run_cross_backend(self) -> CrossBackendOutcome:
        level = self.cfg.gemini.thinking_level
        turn1_model: JsonMap = {"text": "It is four degrees and cloudy in Montreal right now."}
        history: list[JsonMap] = [
            {"role": "user", "parts": [{"text": "How is the weather in Montreal today?"}]},
            {"role": "model", "parts": [turn1_model]},
            {"role": "user", "parts": [{"text": "Should I wear a warm coat for a 20-min walk?"}]},
        ]
        try:
            first = self.stream(history, level, with_tools=True)
            clean_ok = bool(first.text or first.tool_calls) and first.leaked_thoughts == 0
            note = (
                "Clean text history accepted without thoughtSignature."
                if clean_ok
                else f"Empty reply or leaked thoughts ({first.leaked_thoughts})."
            )
            return CrossBackendOutcome(
                clean_ok=clean_ok, needs_skip_validator=False, skip_ok=None,
                ttft_ms=first.ttft_ms, note=note, preview=_preview_result(first),
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 400:
                raise
        turn1_model["thoughtSignature"] = "skip_thought_signature_validator"
        retry = self.stream(history, level, with_tools=True)
        skip_ok = bool(retry.text or retry.tool_calls) and retry.leaked_thoughts == 0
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


def main() -> None:
    cfg = load_config()
    prompts = load_prompts()
    args = _parse_args(cfg)
    api_key = os.environ.get("GOOGLE_AI_KEY", "").strip()
    if not api_key:
        sys.exit("Error: GOOGLE_AI_KEY environment variable is required.")
    brave_key = None if args.no_brave else (os.environ.get("BRAVE_API_KEY", "").strip() or None)
    timeout = httpx.Timeout(cfg.gemini.read_timeout_s, connect=cfg.gemini.connect_timeout_s)

    location_keys = saved_location_keys(cfg.addresses)
    with httpx.Client(timeout=timeout) as client:
        runner = GeminiRunner(
            client=client,
            api_key=api_key,
            cfg=cfg,
            prompts=prompts,
            model=args.model,
            location_keys=location_keys,
        )
        levels = runner.run_level_sweep(args.levels)
        loop = runner.run_tool_loop(brave_key)
        cross = runner.run_cross_backend()

    _print_report(args.model, levels, loop, cross)
    if args.json_out is not None:
        report = {
            "model": args.model,
            "levels": [asdict(outcome) for outcome in levels],
            "tool_loop": asdict(loop),
            "cross_backend": asdict(cross),
        }
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
