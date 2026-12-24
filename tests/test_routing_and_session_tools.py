from __future__ import annotations

from datetime import UTC, datetime

import pytest

from core.routing import RouteTier, is_stop_command, parse_routing_cue
from tools.registry import ToolRegistry
from tools.session_tools import (
    END_CHAT_TOOL_SCHEMA,
    GET_TIME_TOOL_SCHEMA,
    end_chat_tool_spec,
    format_local_datetime,
    get_time_tool_spec,
    session_tool_specs,
)


@pytest.mark.parametrize(
    "utterance",
    [
        "stop",
        "Stop!",
        "Stop…",
        "Stop,",
        "Please stop.",
        "please, stop!",
        "stop please",
        "stop, please",
        "shut up",
        "SHUT UP!!",
        "please shut up",
        "shut up, please",
        "be quiet",
        "quiet",
        "quiet please",
        "quiet, please.",
        "  stop ...  ",
    ],
)
def test_is_stop_command_positive(utterance: str) -> None:
    assert is_stop_command(utterance) is True


@pytest.mark.parametrize(
    "utterance",
    [
        "",
        "   ",
        "...",
        "please",
        "stop the pasta timer",
        "don't stop",
        "what is a bus stop?",
        "please stop playing music",
        "quietly",
        "keep quiet about that",
        "goodbye",
    ],
)
def test_is_stop_command_negative(utterance: str) -> None:
    assert is_stop_command(utterance) is False


@pytest.mark.parametrize(
    ("utterance", "tier", "cue", "cleaned"),
    [
        ("Actually, ask Gemini that instead.", "gemini_replay", "ask gemini that instead", ""),
        ("try gemini", "gemini_replay", "try gemini", ""),
        ("send that to gemini", "gemini_replay", "send that to gemini", ""),
        ("please use gemini instead", "gemini_replay", "use gemini instead", ""),
        ("ask gemini.", "gemini_replay", "ask gemini", ""),
        ("Ask Gemini that.", "gemini_replay", "ask gemini that", ""),
        ("Ask Gemini about that.", "gemini_replay", "ask gemini about that", ""),
        ("Use Gemini for that", "gemini_replay", "use gemini for that", ""),
        ("Ask Gemini about black holes", "gemini", "ask gemini", "black holes"),
        ("Ask Gemini about it.", "gemini", "ask gemini", "about it."),
        ("Ask Gemini about-face meaning", "gemini", "ask gemini", "about-face meaning"),
        ("Ask Gemini to-do list ideas", "gemini", "ask gemini", "to-do list ideas"),
        (
            "Ask Gemini. How do heat pumps work?",
            "gemini",
            "ask gemini",
            "How do heat pumps work?",
        ),
        (
            "Use Gemini: Compare Quebec City and Montreal",
            "gemini",
            "use gemini",
            "Compare Quebec City and Montreal",
        ),
        (
            "Ask Gemini: -12 Celsius in Fahrenheit",
            "gemini",
            "ask gemini",
            "-12 Celsius in Fahrenheit",
        ),
        (
            "Ask Gemini -12 Celsius in Fahrenheit",
            "gemini",
            "ask gemini",
            "-12 Celsius in Fahrenheit",
        ),
        ("Ask Gemini .5 times 8", "gemini", "ask gemini", ".5 times 8"),
        (
            "-12 Celsius in Fahrenheit, ask Gemini.",
            "gemini",
            "ask gemini",
            "-12 Celsius in Fahrenheit",
        ),
        ("Explain quantum gravity, ask Gemini.", "gemini", "ask gemini", "Explain quantum gravity"),
        (
            "Explain quantum gravity, please ask Gemini.",
            "gemini",
            "ask gemini",
            "Explain quantum gravity",
        ),
        ("What is dark matter? Use Gemini.", "gemini", "use gemini", "What is dark matter?"),
        (
            "Think carefully, how many r's are in strawberry?",
            "local_quality",
            "think carefully",
            "how many r's are in strawberry?",
        ),
        (
            "Think carefully about how heat pumps work",
            "local_quality",
            "think carefully",
            "how heat pumps work",
        ),
        ("Think carefully, -5 + 3", "local_quality", "think carefully", "-5 + 3"),
        ("Think carefully .5 times 8", "local_quality", "think carefully", ".5 times 8"),
        (
            "Think carefully if I have a 3-liter jug",
            "local_quality",
            "think carefully",
            "if I have a 3-liter jug",
        ),
        (
            "Solve this riddle and take your time.",
            "local_quality",
            "take your time",
            "Solve this riddle",
        ),
    ],
)
def test_parse_routing_cue_matches(
    utterance: str,
    tier: RouteTier,
    cue: str,
    cleaned: str,
) -> None:
    res = parse_routing_cue(utterance)
    assert res.tier == tier
    assert res.cue_matched == cue
    assert res.cleaned_text == cleaned


@pytest.mark.parametrize(
    "utterance",
    [
        "",
        "   ",
        "What is Gemini?",
        "Tell me about Google Gemini.",
        "Did you ask Gemini?",
        "Ask Gemini what?",
        "Ask Gemini about",
        "Ask Gemini to",
        "Think carefully.",
        "Do you ever think carefully about food?",
        "Why should students pause and think carefully?",
        "Should I take your time seriously?",
        "Take your time into account when planning.",
        "Think hard drives are faster than tapes?",
    ],
)
def test_parse_routing_cue_anti_misfire(utterance: str) -> None:
    res = parse_routing_cue(utterance)
    assert res.tier == "local_balanced"
    assert res.cue_matched is None
    assert res.cleaned_text == utterance.strip()


async def test_session_tools_schemas_and_end_chat() -> None:
    reg = ToolRegistry(session_tool_specs())
    assert reg.names() == frozenset({"end_chat", "get_current_time"})
    assert END_CHAT_TOOL_SCHEMA.mutating is False
    assert GET_TIME_TOOL_SCHEMA.mutating is False
    assert reg.is_mutating("end_chat") is False
    assert reg.is_mutating("get_current_time") is False

    # Zero-arg tools must omit "parameters" for Gemini v1beta compatibility
    decls = {decl["name"]: decl for decl in reg.gemini_declarations()}
    assert "parameters" not in decls["end_chat"]
    assert "parameters" not in decls["get_current_time"]

    end_res = await reg.execute("end_chat", {})
    assert end_res.ok is True
    assert end_res.mutating is False
    assert end_res.output == "Chat ended. Say a brief goodbye."

    bad_args = await reg.execute("end_chat", {"reason": "done"})
    assert bad_args.ok is False

    standalone = ToolRegistry([end_chat_tool_spec()])
    assert (await standalone.execute("end_chat", "{}")).output == "Chat ended. Say a brief goodbye."


@pytest.mark.parametrize(
    ("dt", "expected"),
    [
        (datetime(2026, 12, 23, 15, 15), "Wednesday, December 23, 2026, 3:15 PM"),
        (datetime(2026, 12, 23, 15, 5), "Wednesday, December 23, 2026, 3:05 PM"),
        (datetime(2026, 12, 23, 23, 59), "Wednesday, December 23, 2026, 11:59 PM"),
        (datetime(2026, 7, 4, 12, 0), "Saturday, July 4, 2026, 12:00 PM"),
        (datetime(2026, 1, 5, 0, 0), "Monday, January 5, 2026, 12:00 AM"),
        (datetime(2026, 1, 5, 0, 7), "Monday, January 5, 2026, 12:07 AM"),
    ],
)
async def test_get_current_time_formatting(dt: datetime, expected: str) -> None:
    reg = ToolRegistry([get_time_tool_spec(now_fn=lambda: dt)])
    res = await reg.execute("get_current_time", {})
    assert res.ok is True
    assert res.mutating is False
    assert res.output == expected


def test_format_local_datetime_converts_aware_utc() -> None:
    utc_dt = datetime(2026, 12, 23, 20, 15, tzinfo=UTC)
    local_naive = utc_dt.astimezone().replace(tzinfo=None)
    assert format_local_datetime(utc_dt) == format_local_datetime(local_naive)
