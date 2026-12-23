from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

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
    saved_location_keys,
)
from benchmarks._eval import (
    EMPTY_ARGS,
    EvalCase,
    EvalGroup,
    ExpectedArgValue,
    canonical_call_signature,
    check_tool_args,
    load_eval_cases,
)
from core.config import AppConfig, PromptsConfig, Tone, load_config, load_prompts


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


def _result_preview(result: StreamResult) -> str:
    if result.content.strip():
        return clip_preview(result.content)
    if result.tool_calls:
        call = result.tool_calls[0]
        return clip_preview(f"tool:{call.name}({call.arguments})")
    return ""


def _turn_error(
    result: StreamResult,
    expected_tool: str | None,
    expected_args: Mapping[str, ExpectedArgValue] = EMPTY_ARGS,
    expected_duration_seconds: int | None = None,
) -> str | None:
    if expected_tool is None:
        if result.tool_calls:
            return f"got={result.tool_calls[0].name}"
        if not result.content.strip():
            return "empty reply"
        return None
    if not result.tool_calls:
        return "got=text"
    if len(result.tool_calls) != 1:
        return f"multi_calls={len(result.tool_calls)}"
    call = result.tool_calls[0]
    if call.name != expected_tool:
        return f"got={call.name}"
    return check_tool_args(call.name, call.arguments, expected_args, expected_duration_seconds)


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
    location_keys: tuple[str, ...] = ()

    def base_messages(self, tone: Tone) -> list[JsonMap]:
        system_text = build_system_prompt(self.prompts, tone, location_keys=self.location_keys)
        messages: list[JsonMap] = [{"role": "system", "content": system_text}]
        if tone == "sassy":
            for example in self.prompts.sassy_few_shot:
                messages.append({"role": "user", "content": example.user})
                messages.append({"role": "assistant", "content": example.assistant})
        return messages

    def _build_payload(
        self,
        messages: list[JsonMap],
        temp: float,
        *,
        thinking: bool,
        tools: tuple[JsonMap, ...] = TOOLS,
    ) -> JsonMap:
        llm = self.cfg.llm
        return {
            "model": llm.model_name, "messages": messages, "tools": list(tools),
            "temperature": temp, "top_k": llm.top_k, "repeat_penalty": llm.repeat_penalty,
            "max_tokens": llm.tier3_max_tokens if thinking else llm.tier2_max_tokens,
            "stream": True, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": thinking},
            "thinking_budget_tokens": llm.tier3_thinking_budget if thinking else 0,
        }

    def stream(
        self,
        messages: list[JsonMap],
        temp: float,
        *,
        thinking: bool,
        tools: tuple[JsonMap, ...] = TOOLS,
    ) -> StreamResult:
        payload = self._build_payload(messages, temp, thinking=thinking, tools=tools)
        start = time.perf_counter()
        state = _LlamaStreamState(content_parts=[], reasoning_parts=[], tool_builders={})
        watchdog_tripped = False

        with self.client.stream("POST", f"{self.url}/v1/chat/completions", json=payload) as resp:
            if resp.is_error:
                resp.read()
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
        if (
            t1_err := _turn_error(
                first, case.expected_tool, case.expected_args, case.expected_duration_seconds
            )
        ) is not None:
            return CaseOutcome(
                case_id=case.case_id, group=case.group, passed=False, detail=f"t1 {t1_err}",
                ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms,
                leaked_think=first.leaked_think, reasoning_chars=0,
                preview=_result_preview(first),
            )
        first_call = first.tool_calls[0]
        second = self._reply_after_tool(messages, first_call, case.synthetic_tool_result or "")
        leaked = first.leaked_think or second.leaked_think
        sig1 = canonical_call_signature(first_call.name, first_call.arguments)
        repeated = any(
            canonical_call_signature(call.name, call.arguments) == sig1
            for call in second.tool_calls
        )
        has_output = bool(second.content.strip()) or bool(second.tool_calls)
        passed = not repeated and has_output and not leaked
        detail = (
            "repeated call" if repeated
            else "think leak" if leaked
            else "empty reply" if not has_output
            else "recovered"
        )
        return CaseOutcome(
            case_id=case.case_id, group=case.group, passed=passed, detail=detail,
            ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms + second.elapsed_ms,
            leaked_think=leaked, reasoning_chars=0, preview=_result_preview(second),
        )

    def _run_followup(
        self,
        case: EvalCase,
        followup_prompt: str,
        messages: list[JsonMap],
        first: StreamResult,
        temp: float,
    ) -> CaseOutcome:
        if (
            t1_err := _turn_error(
                first, case.expected_tool, case.expected_args, case.expected_duration_seconds
            )
        ) is not None:
            return CaseOutcome(
                case_id=case.case_id, group=case.group, passed=False, detail=f"t1 {t1_err}",
                ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms,
                leaked_think=first.leaked_think, reasoning_chars=0,
                preview=_result_preview(first),
            )
        elapsed_ms = first.elapsed_ms
        leaked = first.leaked_think

        if first.tool_calls and case.synthetic_tool_result is not None:
            synth = self._reply_after_tool(
                messages, first.tool_calls[0], case.synthetic_tool_result
            )
            elapsed_ms += synth.elapsed_ms
            leaked = leaked or synth.leaked_think
            if (synth_err := _turn_error(synth, expected_tool=None)) is not None:
                return CaseOutcome(
                    case_id=case.case_id, group=case.group, passed=False,
                    detail=f"t1 synth {synth_err}", ttft_ms=first.ttft_ms,
                    elapsed_ms=elapsed_ms, leaked_think=leaked, reasoning_chars=0,
                    preview=_result_preview(synth),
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
        t2_err = _turn_error(second, case.followup_expected_tool, case.followup_expected_args)

        passed = t2_err is None and not leaked
        detail = (
            f"t2 {t2_err}" if t2_err is not None
            else "think leak" if leaked
            else f"t1={case.expected_tool} t2={case.followup_expected_tool}"
        )
        return CaseOutcome(
            case_id=case.case_id, group=case.group, passed=passed, detail=detail,
            ttft_ms=first.ttft_ms, elapsed_ms=elapsed_ms, leaked_think=leaked,
            reasoning_chars=0, preview=_result_preview(second),
        )

    def run_case(self, case: EvalCase, temp: float) -> CaseOutcome:
        messages = self.base_messages(case.tone)
        messages.append({"role": "user", "content": case.prompt})
        first = self.stream(messages, temp, thinking=case.thinking)
        if case.group == "error_recovery":
            return self._run_error_recovery(case, messages, first)
        if case.followup_prompt is not None:
            return self._run_followup(case, case.followup_prompt, messages, first, temp)

        reasoning_chars = len(first.reasoning)
        turn_err = _turn_error(
            first, case.expected_tool, case.expected_args, case.expected_duration_seconds
        )
        if case.thinking:
            passed = (
                not first.watchdog_tripped and not first.leaked_think
                and bool(first.reasoning.strip()) and turn_err is None
            )
            detail = (
                "watchdog" if first.watchdog_tripped
                else "think leak" if first.leaked_think
                else "no reasoning" if not first.reasoning.strip()
                else turn_err if turn_err is not None
                else f"reason={reasoning_chars}ch"
            )
        else:
            passed = turn_err is None and not first.leaked_think
            detail = (
                turn_err if turn_err is not None
                else "think leak" if first.leaked_think
                else f"got={case.expected_tool or 'text'}"
            )
        return CaseOutcome(
            case_id=case.case_id, group=case.group, passed=passed, detail=detail,
            ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms, leaked_think=first.leaked_think,
            reasoning_chars=reasoning_chars, preview=_result_preview(first),
        )

    def run_kv_check(self, temp: float) -> KvCheck:
        # Prepend nonce at token prefix 0 (both tool block and system prompt) so Turn 1 is cold
        nonce = f"[kv:{time.monotonic_ns()}] "
        messages = self.base_messages("neutral")
        messages[0] = {"role": "system", "content": f"{nonce}{messages[0]['content']}"}
        fn0 = as_map(TOOLS[0].get("function"))
        busted_tool0: JsonMap = {
            **TOOLS[0],
            "function": {**fn0, "description": f"{nonce}{fn0.get('description', '')}"},
        }
        kv_tools: tuple[JsonMap, ...] = (busted_tool0, *TOOLS[1:])

        messages.append({"role": "user", "content": "What is the capital of Canada?"})
        turn1 = self.stream(messages, temp, thinking=False, tools=kv_tools)
        messages.append({"role": "assistant", "content": turn1.content or "Ottawa."})
        messages.append({"role": "user", "content": "How far is it from Montreal?"})
        turn2 = self.stream(messages, temp, thinking=False, tools=kv_tools)

        if turn2.cache_n is not None and turn2.prompt_n is not None and turn1.prompt_n is not None:
            cache_hit = (
                turn2.cache_n >= (turn1.cache_n or 0) + turn1.prompt_n - 16
                and turn2.cache_n > turn2.prompt_n
            )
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
                f"{outcome.detail:<26} {outcome.ttft_ms:5.0f}ms  {outcome.preview}"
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
    cases = load_eval_cases(args.eval_file)
    timeout = httpx.Timeout(cfg.llm.read_timeout_s, connect=cfg.llm.connect_timeout_s)
    location_keys = saved_location_keys(cfg.addresses)
    with httpx.Client(timeout=timeout) as client:
        runner = LlamaRunner(
            client=client, url=args.url, cfg=cfg, prompts=prompts, location_keys=location_keys
        )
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
