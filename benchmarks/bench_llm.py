from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks._common import (
    TOOLS,
    JsonMap,
    as_map,
    build_dynamic_system_prompt,
    build_static_system_prompt,
    clip_preview,
    read_memory_mb,
    read_soc_temp_c,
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
from core.llm_client import LLMResponse, LocalLlamaClient, ToolCallRequest
from core.session import build_openai_messages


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


def _args_as_str(arguments: str | JsonMap) -> str:
    return arguments if isinstance(arguments, str) else json.dumps(arguments, separators=(",", ":"))


def _result_preview(result: LLMResponse) -> str:
    if result.text.strip():
        return clip_preview(result.text)
    if result.tool_calls:
        call = result.tool_calls[0]
        return clip_preview(f"tool:{call.name}({_args_as_str(call.arguments)})")
    return ""


def _turn_error(
    result: LLMResponse,
    expected_tool: str | None,
    expected_args: Mapping[str, ExpectedArgValue] = EMPTY_ARGS,
    expected_duration_seconds: int | None = None,
) -> str | None:
    if expected_tool is None:
        if result.tool_calls:
            return f"got={result.tool_calls[0].name}"
        if not result.text.strip():
            return "empty reply"
        return None
    if not result.tool_calls:
        return "got=text"
    if len(result.tool_calls) != 1:
        return f"multi_calls={len(result.tool_calls)}"
    call = result.tool_calls[0]
    if call.name != expected_tool:
        return f"got={call.name}"
    return check_tool_args(
        call.name, _args_as_str(call.arguments), expected_args, expected_duration_seconds
    )


@dataclass(slots=True)
class LlamaRunner:
    llama: LocalLlamaClient
    cfg: AppConfig
    prompts: PromptsConfig
    location_keys: tuple[str, ...] = ()

    async def warmup_static_checkpoint(self) -> None:
        # Plant a recurrent checkpoint right after static_system + <tools> before timed cases
        static_system = build_static_system_prompt(self.prompts, location_keys=self.location_keys)
        await self.llama.stream_chat(
            build_openai_messages(static_system, (), "."),
            TOOLS,
            temperature=0.0,
            max_tokens=1,
            thinking=False,
            thinking_budget=0,
        )

    def base_messages(self, tone: Tone) -> list[JsonMap]:
        static_system = build_static_system_prompt(self.prompts, location_keys=self.location_keys)
        dynamic_system = build_dynamic_system_prompt(self.prompts, tone, today=date.today())
        few_shot = self.prompts.sassy_few_shot if tone == "sassy" else ()
        return build_openai_messages(
            static_system, (), "", dynamic_system=dynamic_system, few_shot=few_shot
        )[:-1]

    async def stream(
        self,
        messages: list[JsonMap],
        temp: float,
        *,
        thinking: bool,
        tools: tuple[JsonMap, ...] = TOOLS,
    ) -> LLMResponse:
        llm = self.cfg.llm
        return await self.llama.stream_chat(
            messages,
            tools,
            temperature=temp,
            max_tokens=llm.tier3_max_tokens if thinking else llm.tier2_max_tokens,
            thinking=thinking,
            thinking_budget=llm.tier3_thinking_budget if thinking else 0,
            watchdog_seconds=llm.tier3_watchdog_seconds if thinking else None,
        )

    async def _reply_after_tool(
        self, messages: list[JsonMap], call: ToolCallRequest, output: str
    ) -> LLMResponse:
        tool_call_obj: JsonMap = {
            "id": call.call_id,
            "type": "function",
            "function": {"name": call.name, "arguments": _args_as_str(call.arguments)},
        }
        messages.append({"role": "assistant", "content": None, "tool_calls": [tool_call_obj]})
        messages.append({
            "role": "tool", "tool_call_id": call.call_id, "name": call.name, "content": output,
        })
        return await self.stream(messages, self.cfg.llm.post_tool_temperature, thinking=False)

    async def _run_error_recovery(
        self, case: EvalCase, messages: list[JsonMap], first: LLMResponse
    ) -> CaseOutcome:
        first_call = first.tool_calls[0]
        second = await self._reply_after_tool(
            messages, first_call, case.synthetic_tool_result or ""
        )
        leaked = first.leaked_thoughts > 0 or second.leaked_thoughts > 0
        sig1 = canonical_call_signature(first_call.name, _args_as_str(first_call.arguments))
        repeated = any(
            canonical_call_signature(call.name, _args_as_str(call.arguments)) == sig1
            for call in second.tool_calls
        )
        has_output = bool(second.text.strip()) or bool(second.tool_calls)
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

    async def _run_followup(
        self,
        case: EvalCase,
        followup_prompt: str,
        messages: list[JsonMap],
        first: LLMResponse,
        temp: float,
    ) -> CaseOutcome:
        leaked = first.leaked_thoughts > 0
        elapsed_ms = first.elapsed_ms

        if first.tool_calls and case.synthetic_tool_result is not None:
            synth = await self._reply_after_tool(
                messages, first.tool_calls[0], case.synthetic_tool_result
            )
            elapsed_ms += synth.elapsed_ms
            leaked = leaked or synth.leaked_thoughts > 0
            if (synth_err := _turn_error(synth, expected_tool=None)) is not None:
                return CaseOutcome(
                    case_id=case.case_id, group=case.group, passed=False,
                    detail=f"t1 synth {synth_err}", ttft_ms=first.ttft_ms,
                    elapsed_ms=elapsed_ms, leaked_think=leaked, reasoning_chars=0,
                    preview=_result_preview(synth),
                )
            messages.append({"role": "assistant", "content": synth.text})
        else:
            messages.append({"role": "assistant", "content": first.text})

        turn2_user = followup_prompt
        if case.followup_tone is not None:
            note = self.prompts.tone_switch_note.format(tone=case.followup_tone)
            turn2_user = f"{note}\n\n{turn2_user}"
        messages.append({"role": "user", "content": turn2_user})
        second = await self.stream(messages, temp, thinking=False)
        elapsed_ms += second.elapsed_ms
        leaked = leaked or second.leaked_thoughts > 0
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

    async def run_case(self, case: EvalCase, temp: float) -> CaseOutcome:
        messages = self.base_messages(case.tone)
        messages.append({"role": "user", "content": case.prompt})
        first = await self.stream(messages, temp, thinking=case.thinking)
        t1_err = _turn_error(
            first, case.expected_tool, case.expected_args, case.expected_duration_seconds
        )
        leaked = first.leaked_thoughts > 0
        if case.group == "error_recovery" or case.followup_prompt is not None:
            if t1_err is not None:
                return CaseOutcome(
                    case_id=case.case_id, group=case.group, passed=False, detail=f"t1 {t1_err}",
                    ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms,
                    leaked_think=leaked, reasoning_chars=0,
                    preview=_result_preview(first),
                )
            if case.group == "error_recovery":
                return await self._run_error_recovery(case, messages, first)
            assert case.followup_prompt is not None
            return await self._run_followup(case, case.followup_prompt, messages, first, temp)

        reasoning_chars = len(first.reasoning)
        if case.thinking:
            passed = (
                not first.watchdog_tripped and not leaked
                and bool(first.reasoning.strip()) and t1_err is None
            )
            detail = (
                "watchdog" if first.watchdog_tripped
                else "think leak" if leaked
                else "no reasoning" if not first.reasoning.strip()
                else t1_err if t1_err is not None
                else f"reason={reasoning_chars}ch"
            )
        else:
            passed = t1_err is None and not leaked
            detail = (
                t1_err if t1_err is not None
                else "think leak" if leaked
                else f"got={case.expected_tool or 'text'}"
            )
        return CaseOutcome(
            case_id=case.case_id, group=case.group, passed=passed, detail=detail,
            ttft_ms=first.ttft_ms, elapsed_ms=first.elapsed_ms, leaked_think=leaked,
            reasoning_chars=reasoning_chars, preview=_result_preview(first),
        )

    async def run_kv_check(self, temp: float) -> KvCheck:
        # Prepend nonce at token prefix 0 (tool block + static system) so Turn 1 is cold, then
        # verify Turn 2 reuses Step 1's recurrent checkpoint across a tone switch and next day.
        nonce = f"[kv:{time.monotonic_ns()}] "
        static_system = (
            f"{nonce}{build_static_system_prompt(self.prompts, location_keys=self.location_keys)}"
        )
        fn0 = as_map(TOOLS[0].get("function"))
        busted_tool0: JsonMap = {
            **TOOLS[0],
            "function": {**fn0, "description": f"{nonce}{fn0.get('description', '')}"},
        }
        kv_tools: tuple[JsonMap, ...] = (busted_tool0, *TOOLS[1:])

        turn1_messages = build_openai_messages(static_system, (), ".")
        turn1 = await self.llama.stream_chat(
            turn1_messages,
            kv_tools,
            temperature=0.0,
            max_tokens=1,
            thinking=False,
            thinking_budget=0,
        )
        tomorrow_sassy = build_dynamic_system_prompt(
            self.prompts, "sassy", today=date.today() + timedelta(days=1)
        )
        turn2_messages = build_openai_messages(
            static_system,
            (),
            "What is the capital of Canada?",
            dynamic_system=tomorrow_sassy,
            few_shot=self.prompts.sassy_few_shot,
        )
        turn2 = await self.stream(turn2_messages, temp, thinking=False, tools=kv_tools)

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
        vm_rss, _ = read_memory_mb(pid)
        rss_mb = round(vm_rss, 1) if vm_rss > 0 else None
    temp = read_soc_temp_c()
    soc_temp_c = round(temp, 1) if temp is not None else None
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


async def _run_async(args: CliArgs, cfg: AppConfig, prompts: PromptsConfig) -> None:
    cases = load_eval_cases(args.eval_file)
    location_keys = saved_location_keys(cfg.addresses)
    llm_cfg = replace(cfg.llm, base_url=args.url)
    runs: list[TempRun] = []
    async with httpx.AsyncClient() as http:
        runner = LlamaRunner(
            llama=LocalLlamaClient(http, llm_cfg),
            cfg=cfg,
            prompts=prompts,
            location_keys=location_keys,
        )
        await runner.warmup_static_checkpoint()
        for temp in args.temps:
            outcomes = tuple([await runner.run_case(case, temp) for case in cases])
            kv_check = await runner.run_kv_check(temp)
            runs.append(TempRun(temperature=temp, outcomes=outcomes, kv_check=kv_check))
    hw = _read_hw(args.server_pid)
    _print_report(runs, hw)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        report = {"url": args.url, "hardware": asdict(hw), "runs": [asdict(run) for run in runs]}
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    cfg = load_config()
    prompts = load_prompts()
    args = _parse_args(cfg)
    asyncio.run(_run_async(args, cfg, prompts))


if __name__ == "__main__":
    main()
