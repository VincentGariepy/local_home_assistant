from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from tools.registry import ToolSchema, ToolSpec

__all__ = [
    "END_CHAT_TOOL_SCHEMA",
    "GET_TIME_TOOL_SCHEMA",
    "end_chat_tool_spec",
    "format_local_datetime",
    "get_time_tool_spec",
    "session_tool_specs",
]

_WEEKDAYS: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_MONTHS: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

END_CHAT_TOOL_SCHEMA = ToolSchema(
    name="end_chat",
    description=(
        "End the active voice session ONLY when the user explicitly says goodbye, "
        "thanks/all set, that's all, never mind, or asks to stop chatting. "
        "Never call this if the user asks a question or makes another request. "
        "After calling this, say a brief in-character goodbye."
    ),
    params=(),
    mutating=False,
)

GET_TIME_TOOL_SCHEMA = ToolSchema(
    name="get_current_time",
    description="Get the current local time, date, and day of the week.",
    params=(),
    mutating=False,
)


def format_local_datetime(now: datetime) -> str:
    if now.tzinfo is not None and now.tzinfo.utcoffset(now) is not None:
        now = now.astimezone()
    hour = now.hour % 12 or 12
    meridiem = "AM" if now.hour < 12 else "PM"
    weekday = _WEEKDAYS[now.weekday()]
    month = _MONTHS[now.month - 1]
    return f"{weekday}, {month} {now.day}, {now.year}, {hour}:{now.minute:02d} {meridiem}"


async def _handle_end_chat(_args: dict[str, object]) -> str:
    return "Chat ended. Say a brief goodbye."


def end_chat_tool_spec() -> ToolSpec:
    return END_CHAT_TOOL_SCHEMA.bind(_handle_end_chat)


def get_time_tool_spec(*, now_fn: Callable[[], datetime] = datetime.now) -> ToolSpec:
    async def _handle_get_time(_args: dict[str, object]) -> str:
        return format_local_datetime(now_fn())

    return GET_TIME_TOOL_SCHEMA.bind(_handle_get_time)


def session_tool_specs(*, now_fn: Callable[[], datetime] = datetime.now) -> tuple[ToolSpec, ...]:
    return (end_chat_tool_spec(), get_time_tool_spec(now_fn=now_fn))
