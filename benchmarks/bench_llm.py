from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, get_args

import httpx
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks._common import (
    TOOLS,
    JsonMap,
    as_float,
    as_int,
    as_map,
    build_system_prompt,
    clip_preview,
    iter_sse_json,
    parse_literal,
    tool_default_args,
)
from core.config import AppConfig, PromptsConfig, Tone, load_config, load_prompts

EvalGroup = Literal[
    "direct_tool", "abstention", "multi_turn", "error_recovery", "tone", "tier3_thinking"
]
_EVAL_GROUPS: tuple[EvalGroup, ...] = get_args(EvalGroup)
_TONES: tuple[Tone, ...] = get_args(Tone)
_ALLOWED_CASE_KEYS = frozenset({
    "id", "group", "prompt", "tone", "expected_tool", "thinking", "synthetic_tool_result",
    "followup_prompt", "followup_expected_tool", "followup_expected_arg", "followup_tone",
})


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    group: EvalGroup
    prompt: str
    tone: Tone
    expected_tool: str | None
    thinking: bool
    synthetic_tool_result: str | None
    followup_prompt: str | None
    followup_expected_tool: str | None
    followup_expected_arg: str | None
    followup_tone: Tone | None


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments: str


@dataclass(slots=True)
class _ToolCallBuilder:
    call_id: str
    name: str = ""
    arguments: str = ""


@dataclass(frozen=True, slots=True)
class StreamResult:
    content: str
    reasoning: str
    tool_calls: tuple[ToolCall, ...]
    ttft_ms: float
    elapsed_ms: float
    prompt_ms: float | None
    prompt_n: int | None
    cache_n: int | None
    leaked_think: bool
    watchdog_tripped: bool


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    case_id: str
    group: EvalGroup
    passed: bool
    detail: str
    ttft_ms: float
    elapsed_ms: float
    leaked_think: bool
    reasoning_chars: int
    preview: str


@dataclass(frozen=True, slots=True)
class KvCheck:
    turn1_prompt_ms: float | None
    turn2_prompt_ms: float | None
    turn1_prompt_n: int | None
    turn2_prompt_n: int | None
    turn2_cache_n: int | None
    cache_hit: bool


@dataclass(frozen=True, slots=True)
class HardwareStats:
    server_pid: int | None
    rss_mb: float | None
    soc_temp_c: float | None


@dataclass(frozen=True, slots=True)
class TempRun:
    temperature: float
    outcomes: tuple[CaseOutcome, ...]
    kv_check: KvCheck


@dataclass(frozen=True, slots=True)
class CliArgs:
    url: str
    server_pid: int | None
    temps: tuple[float, ...]
    eval_file: Path
    json_out: Path | None


def _optional_str(item: JsonMap, key: str, prefix: str) -> str | None:
    value = item.get(key)
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"{prefix}.{key} must be str or null, got {type(value).__name__}")


def _load_cases(path: Path) -> tuple[EvalCase, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list) or not raw["cases"]:
        raise ValueError(f"{path} must contain a non-empty top-level 'cases' list")
    cases: list[EvalCase] = []
    for index, entry in enumerate(raw["cases"]):
        prefix = f"cases[{index}]"
        item = as_map(entry)
        if not item:
            raise TypeError(f"{prefix} must be a mapping")
        if unknown := set(item) - _ALLOWED_CASE_KEYS:
            raise ValueError(f"{prefix} has unknown keys: {sorted(unknown)}")
        case_id = item.get("id")
        prompt = item.get("prompt")
        if not isinstance(case_id, str) or not isinstance(prompt, str):
            raise TypeError(f"{prefix}: 'id' and 'prompt' must be strings")
        thinking = item.get("thinking", False)
        if not isinstance(thinking, bool):
            raise TypeError(f"{prefix}.thinking must be a bool")
        raw_followup_tone = item.get("followup_tone")
        followup_tone = (
            parse_literal(raw_followup_tone, _TONES, f"{prefix}.followup_tone")
            if raw_followup_tone is not None
            else None
        )
        cases.append(
            EvalCase(
                case_id=case_id,
                group=parse_literal(item.get("group"), _EVAL_GROUPS, f"{prefix}.group"),
                prompt=prompt,
                tone=parse_literal(item.get("tone", "neutral"), _TONES, f"{prefix}.tone"),
                expected_tool=_optional_str(item, "expected_tool", prefix),
                thinking=thinking,
                synthetic_tool_result=_optional_str(item, "synthetic_tool_result", prefix),
                followup_prompt=_optional_str(item, "followup_prompt", prefix),
                followup_expected_tool=_optional_str(item, "followup_expected_tool", prefix),
                followup_expected_arg=_optional_str(item, "followup_expected_arg", prefix),
                followup_tone=followup_tone,
            )
        )
    return tuple(cases)


def _canonical_call_signature(call: ToolCall) -> tuple[str, str]:
    defaults = tool_default_args(call.name)
    try:
        parsed = json.loads(call.arguments)
    except json.JSONDecodeError:
        return (call.name, call.arguments.strip())
    if isinstance(parsed, dict):
        stripped = {k: v for k, v in parsed.items() if k not in defaults or defaults[k] != v}
        return (call.name, json.dumps(stripped, sort_keys=True))
    return (call.name, json.dumps(parsed, sort_keys=True))


def _merge_tool_call_deltas(
    tool_builders: dict[int, _ToolCallBuilder], raw_deltas: list[object]
) -> None:
    for delta_obj in raw_deltas:
        delta = as_map(delta_obj)
        index = as_int(delta.get("index")) or 0
        builder = tool_builders.setdefault(index, _ToolCallBuilder(call_id=f"call_{index}"))
        if isinstance(call_id := delta.get("id"), str) and call_id:
            builder.call_id = call_id
        function_delta = as_map(delta.get("function"))
        # llama-server emits cumulative prefixes for function.name rather than diffs
        if isinstance(name := function_delta.get("name"), str) and name:
            builder.name = (
                name if (not builder.name or name.startswith(builder.name)) else builder.name + name
            )
        if isinstance(arguments := function_delta.get("arguments"), str) and arguments:
            builder.arguments += arguments


@dataclass(slots=True)
class _LlamaStreamState:
    content_parts: list[str]
    reasoning_parts: list[str]
    tool_builders: dict[int, _ToolCallBuilder]
    first_token_ts: float | None = None
    prompt_ms: float | None = None
    prompt_n: int | None = None
    cache_n: int | None = None

    def mark_first_token(self) -> None:
        if self.first_token_ts is None:
            self.first_token_ts = time.perf_counter()


def _consume_llama_chunk(state: _LlamaStreamState, chunk: JsonMap) -> None:
    if timings := as_map(chunk.get("timings")):
        state.prompt_ms = as_float(timings.get("prompt_ms"))
        state.prompt_n = as_int(timings.get("prompt_n"))
        state.cache_n = as_int(timings.get("cache_n"))
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return
    delta = as_map(as_map(choices[0]).get("delta"))
    if isinstance(content := delta.get("content"), str) and content:
        state.mark_first_token()
        state.content_parts.append(content)
    if isinstance(reasoning := delta.get("reasoning_content"), str) and reasoning:
        state.mark_first_token()
        state.reasoning_parts.append(reasoning)
    if isinstance(tool_deltas := delta.get("tool_calls"), list) and tool_deltas:
        state.mark_first_token()
        _merge_tool_call_deltas(state.tool_builders, tool_deltas)


@dataclass(slots=True)
class LlamaRunner:
    client: httpx.Client
    url: str
    cfg: AppConfig
    prompts: PromptsConfig

    def base_messages(self, tone: Tone, suffix: str = "") -> list[JsonMap]:
        system_text = build_system_prompt(self.prompts, tone, suffix=suffix)
        messages: list[JsonMap] = [{"role": "system", "content": system_text}]
        if tone == "sassy":
            for example in self.prompts.sassy_few_shot:
                messages.append({"role": "user", "content": example.user})
                messages.append({"role": "assistant", "content": example.assistant})
        return messages

    def _build_payload(self, messages: list[JsonMap], temp: float, *, thinking: bool) -> JsonMap:
        llm = self.cfg.llm
        return {
            "model": llm.model_name, "messages": messages, "tools": list(TOOLS),
            "temperature": temp, "top_k": llm.top_k, "repeat_penalty": llm.repeat_penalty,
            "max_tokens": llm.tier3_max_tokens if thinking else llm.tier2_max_tokens,
            "stream": True, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "thinking_budget_tokens": llm.tier3_thinking_budget if thinking else 0,
        }

    def stream(self, messages: list[JsonMap], temp: float, *, thinking: bool) -> StreamResult:
        payload = self._build_payload(messages, temp, thinking=thinking)
        start = time.perf_counter()
        state = _LlamaStreamState(content_parts=[], reasoning_parts=[], tool_builders={})
        watchdog_tripped = False

        with self.client.stream("POST", f"{self.url}/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            for chunk in iter_sse_json(resp, stop_token="[DONE]"):
                _consume_llama_chunk(state, chunk)
                if (
                    thinking
                    and not state.content_parts
                    and not state.tool_builders
                    and (time.perf_counter() - start) > self.cfg.llm.tier3_watchdog_seconds
                ):
                    watchdog_tripped = True
                    break

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        ttft_ms = (
            (state.first_token_ts - start) * 1000.0
            if state.first_token_ts is not None
            else elapsed_ms
        )
        full_content = "".join(state.content_parts)
        full_reasoning = "".join(state.reasoning_parts)
        calls = tuple(
            ToolCall(call_id=b.call_id, name=b.name, arguments=b.arguments)
            for _, b in sorted(state.tool_builders.items())
            if b.name
        )
        leaked = ("<think>" in full_content or "</think>" in full_content) or (
            not thinking and bool(full_reasoning.strip())
        )
        return StreamResult(
            content=full_content, reasoning=full_reasoning, tool_calls=calls, ttft_ms=ttft_ms,
            elapsed_ms=elapsed_ms, prompt_ms=state.prompt_ms, prompt_n=state.prompt_n,
            cache_n=state.cache_n, leaked_think=leaked, watchdog_tripped=watchdog_tripped,
        )

    def _reply_after_tool(
        self, messages: list[JsonMap], call: ToolCall, output: str
    ) -> StreamResult:
        tool_call_obj: JsonMap = {
            "id": call.call_id, "type": "function",
            "function": {"name": call.name, "arguments": call.arguments},
        }
        messages.append({"role": "assistant", "content": None, "tool_calls": [tool_call_obj]})
        messages.append({
            "role": "tool", "tool_call_id": call.call_id, "name": call.name, "content": output,
        })
        return self.stream(messages, self.cfg.llm.post_tool_temperature, thinking=False)

    def _run_error_recovery(
        self, case: EvalCase, messages: list[JsonMap], first: StreamResult
    ) -> CaseOutcome:
        called1 = first.tool_calls[0].name if first.tool_calls else None
        if called1 != case.expected_tool or not first.tool_calls:
            return CaseOutcome(
                case_id=case.case_id, group=case.group, passed=False, detail=f"t1={called1}",
                ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms,
                leaked_think=first.leaked_think, reasoning_chars=0,
                preview=clip_preview(first.content or f"tool:{called1}"),
            )
        first_call = first.tool_calls[0]
        second = self._reply_after_tool(messages, first_call, case.synthetic_tool_result or "")
        leaked = first.leaked_think or second.leaked_think
        sig1 = _canonical_call_signature(first_call)
        repeated = any(_canonical_call_signature(call) == sig1 for call in second.tool_calls)
        has_output = bool(second.content.strip()) or bool(second.tool_calls)
        passed = not repeated and has_output and not leaked
        detail = (
            "repeated call" if repeated
            else "think leak" if leaked
            else "empty reply" if not has_output
            else "recovered"
        )
        preview_raw = (
            second.content if second.content.strip()
            else (f"tool:{second.tool_calls[0].name}" if second.tool_calls else "")
        )
        return CaseOutcome(
            case_id=case.case_id, group=case.group, passed=passed, detail=detail,
            ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms + second.elapsed_ms,
            leaked_think=leaked, reasoning_chars=0, preview=clip_preview(preview_raw),
        )

    def _run_followup(
        self,
        case: EvalCase,
        followup_prompt: str,
        messages: list[JsonMap],
        first: StreamResult,
        temp: float,
    ) -> CaseOutcome:
        called1 = first.tool_calls[0].name if first.tool_calls else None
        turn1_ok = (called1 == case.expected_tool) and (
            case.expected_tool is not None or bool(first.content.strip())
        )
        elapsed_ms = first.elapsed_ms
        leaked = first.leaked_think
        synth_ok = True

        if first.tool_calls and case.synthetic_tool_result is not None:
            synth = self._reply_after_tool(
                messages, first.tool_calls[0], case.synthetic_tool_result
            )
            elapsed_ms += synth.elapsed_ms
            leaked = leaked or synth.leaked_think
            synth_ok = (
                not synth.tool_calls and bool(synth.content.strip()) and not synth.leaked_think
            )
            messages.append({"role": "assistant", "content": synth.content})
        else:
            messages.append({"role": "assistant", "content": first.content})

        turn2_user = followup_prompt
        if case.followup_tone is not None:
            note = self.prompts.tone_switch_note.format(tone=case.followup_tone)
            turn2_user = f"{note}\n\n{turn2_user}"
        messages.append({"role": "user", "content": turn2_user})
        second = self.stream(messages, temp, thinking=False)
        elapsed_ms += second.elapsed_ms
        leaked = leaked or second.leaked_think
        called2 = second.tool_calls[0].name if second.tool_calls else None
        turn2_ok = (called2 == case.followup_expected_tool) and (
            case.followup_expected_tool is not None or bool(second.content.strip())
        )
        arg_ok = case.followup_expected_arg is None or (
            bool(second.tool_calls)
            and case.followup_expected_arg.lower() in second.tool_calls[0].arguments.lower()
        )
        passed = turn1_ok and synth_ok and turn2_ok and arg_ok and not leaked
        if not turn1_ok or not turn2_ok:
            detail = f"t1={called1} t2={called2}"
        elif not synth_ok:
            detail = "bad t1 synth"
        elif not arg_ok:
            detail = f"t2 arg!={case.followup_expected_arg}"
        elif leaked:
            detail = "think leak"
        else:
            detail = f"t1={called1} t2={called2}"
        return CaseOutcome(
            case_id=case.case_id, group=case.group, passed=passed, detail=detail,
            ttft_ms=first.ttft_ms, elapsed_ms=elapsed_ms, leaked_think=leaked,
            reasoning_chars=0, preview=clip_preview(second.content or f"tool:{called2}"),
        )

    def run_case(self, case: EvalCase, temp: float) -> CaseOutcome:
        messages = self.base_messages(case.tone)
        messages.append({"role": "user", "content": case.prompt})
        first = self.stream(messages, temp, thinking=case.thinking)
        if case.group == "error_recovery":
            return self._run_error_recovery(case, messages, first)
        if case.followup_prompt is not None:
            return self._run_followup(case, case.followup_prompt, messages, first, temp)

        called1 = first.tool_calls[0].name if first.tool_calls else None
        reasoning_chars = len(first.reasoning)
        if case.thinking:
            passed = (
                not first.watchdog_tripped and bool(first.reasoning.strip())
                and bool(first.content.strip()) and called1 == case.expected_tool
                and not first.leaked_think
            )
            detail = (
                "watchdog" if first.watchdog_tripped
                else "think leak" if first.leaked_think
                else "no reasoning" if not first.reasoning.strip()
                else "empty reply" if not first.content.strip()
                else f"reason={reasoning_chars}ch"
            )
        else:
            passed = (called1 == case.expected_tool) and not first.leaked_think
            if case.expected_tool is None:
                passed = passed and bool(first.content.strip())
            detail = f"got={called1 or 'text'}"
        return CaseOutcome(
            case_id=case.case_id, group=case.group, passed=passed, detail=detail,
            ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms, leaked_think=first.leaked_think,
            reasoning_chars=reasoning_chars,
            preview=clip_preview(first.content or f"tool:{called1}"),
        )

    def run_kv_check(self, temp: float) -> KvCheck:
        # Unique tag ensures a cold Turn 1 prefix so Turn 2 measures a real KV cache hit
        messages = self.base_messages("neutral", suffix=f"Bench tag: {time.monotonic_ns()}.")
        messages.append({"role": "user", "content": "What is the capital of Canada?"})
        turn1 = self.stream(messages, temp, thinking=False)
        messages.append({"role": "assistant", "content": turn1.content or "Ottawa."})
        messages.append({"role": "user", "content": "How far is it from Montreal?"})
        turn2 = self.stream(messages, temp, thinking=False)

        if turn2.cache_n is not None and turn2.prompt_n is not None and turn1.prompt_n is not None:
            cache_hit = turn2.cache_n > turn2.prompt_n and turn2.prompt_n < turn1.prompt_n
        else:
            cache_hit = (
                turn1.prompt_ms is not None and turn2.prompt_ms is not None
                and turn2.prompt_ms < turn1.prompt_ms
            )
        return KvCheck(
            turn1_prompt_ms=turn1.prompt_ms, turn2_prompt_ms=turn2.prompt_ms,
            turn1_prompt_n=turn1.prompt_n, turn2_prompt_n=turn2.prompt_n,
            turn2_cache_n=turn2.cache_n, cache_hit=cache_hit,
        )


def _read_hw(server_pid: int | None) -> HardwareStats:
    pid = server_pid
    if pid is None:
        try:
            out = subprocess.check_output(["pgrep", "-n", "-x", "llama-server"], text=True).strip()
            pid = int(out) if out else None
        except (OSError, subprocess.SubprocessError):
            pid = None
    rss_mb: float | None = None
    if pid is not None:
        try:
            lines = Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines()
            rss_line = next((line for line in lines if line.startswith("VmRSS:")), "")
            if rss_line:
                rss_mb = round(int(rss_line.split()[1]) / 1024.0, 1)
        except OSError:
            rss_mb = None
    soc_temp_c: float | None = None
    try:
        raw = Path("/sys/class/thermal/thermal_zone0/temp").read_text(encoding="utf-8").strip()
        soc_temp_c = round(int(raw) / 1000.0, 1)
    except OSError:
        soc_temp_c = None
    return HardwareStats(server_pid=pid, rss_mb=rss_mb, soc_temp_c=soc_temp_c)


def _group_status(outcomes: tuple[CaseOutcome, ...], group: EvalGroup) -> str:
    matched = [outcome for outcome in outcomes if outcome.group == group]
    return "N/A" if not matched else ("OK" if all(o.passed for o in matched) else "FAIL")


def _print_report(runs: list[TempRun], hw: HardwareStats) -> None:
    print(f"\nHardware: pid={hw.server_pid} RSS={hw.rss_mb} MB | SoC={hw.soc_temp_c} C")
    header = (
        f"{'Temp':>5} {'Tools':>6} {'Abst':>5} {'FUp':>4} {'ErrR':>4} "
        f"{'Leak':>4} {'Tier3':>14} {'KV Hit (t1->t2 ms)':>20} {'p50 TTFT':>9}"
    )
    print(f"{header}\n{'-' * len(header)}")
    for run in runs:
        outcomes = run.outcomes
        tools = [o for o in outcomes if o.group == "direct_tool"]
        abstain = [o for o in outcomes if o.group == "abstention"]
        tool_ratio = f"{sum(o.passed for o in tools)}/{len(tools)}"
        abstain_ratio = f"{sum(o.passed for o in abstain)}/{len(abstain)}"
        leaks = sum(o.leaked_think for o in outcomes)
        tier3 = next((o for o in outcomes if o.group == "tier3_thinking"), None)
        tier3_col = (
            f"{'OK' if tier3.passed else 'FAIL'} "
            f"{tier3.reasoning_chars}c/{tier3.elapsed_ms / 1000.0:.1f}s"
            if tier3 is not None
            else "N/A"
        )
        kv = run.kv_check
        t1 = "?" if kv.turn1_prompt_ms is None else f"{kv.turn1_prompt_ms:.0f}"
        t2 = "?" if kv.turn2_prompt_ms is None else f"{kv.turn2_prompt_ms:.0f}"
        kv_col = f"{'YES' if kv.cache_hit else 'NO'} ({t1}->{t2})"
        p50_ms = statistics.median(o.ttft_ms for o in outcomes)
        print(
            f"{run.temperature:5.2f} {tool_ratio:>6} {abstain_ratio:>5} "
            f"{_group_status(outcomes, 'multi_turn'):>4} "
            f"{_group_status(outcomes, 'error_recovery'):>4} {leaks:>4} "
            f"{tier3_col:>14} {kv_col:>20} {p50_ms:7.0f}ms"
        )
    for run in runs:
        print(f"\nCases (temp={run.temperature:.2f}):")
        for outcome in run.outcomes:
            mark = "PASS" if outcome.passed else "FAIL"
            print(
                f"  [{mark}] {outcome.case_id:<24} "
                f"{outcome.detail:<18} {outcome.ttft_ms:5.0f}ms  {outcome.preview}"
            )


def _parse_args(cfg: AppConfig) -> CliArgs:
    default_eval = Path(__file__).with_name("prompts_eval.yaml")
    parser = argparse.ArgumentParser(description="Benchmark local llama-server (LFM3-1.7B).")
    parser.add_argument("--url", default=cfg.llm.base_url)
    parser.add_argument("--server-pid", type=int, default=None)
    parser.add_argument("--temps", type=float, nargs="+", default=[0.1, 0.3])
    parser.add_argument("--eval-file", type=Path, default=default_eval)
    parser.add_argument("--json-out", type=Path, default=None)
    ns = parser.parse_args()
    return CliArgs(
        url=str(ns.url).rstrip("/"),
        server_pid=ns.server_pid if isinstance(ns.server_pid, int) else None,
        temps=tuple(float(temp) for temp in ns.temps),
        eval_file=Path(ns.eval_file),
        json_out=Path(ns.json_out) if ns.json_out is not None else None,
    )


def main() -> None:
    cfg = load_config()
    prompts = load_prompts()
    args = _parse_args(cfg)
    cases = _load_cases(args.eval_file)
    timeout = httpx.Timeout(cfg.llm.read_timeout_s, connect=cfg.llm.connect_timeout_s)
    with httpx.Client(timeout=timeout) as client:
        runner = LlamaRunner(client=client, url=args.url, cfg=cfg, prompts=prompts)
        runs = [
            TempRun(
                temperature=temp,
                outcomes=tuple(runner.run_case(case, temp) for case in cases),
                kv_check=runner.run_kv_check(temp),
            )
            for temp in args.temps
        ]
    hw = _read_hw(args.server_pid)
    _print_report(runs, hw)
    if args.json_out is not None:
        report = {"url": args.url, "hardware": asdict(hw), "runs": [asdict(run) for run in runs]}
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
