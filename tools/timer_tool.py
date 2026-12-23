from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

from tools.registry import ToolParam, ToolSchema, ToolSpec, require_int, require_str

MAX_TIMER_SECONDS = 7 * 86400
_DISAMBIG_RE = re.compile(r"\s+#\d+$")
_DURATION_UNITS: tuple[tuple[int, str, str], ...] = (
    (86400, "day", "days"),
    (3600, "hour", "hours"),
    (60, "minute", "minutes"),
    (1, "second", "seconds"),
)

TIMER_TOOL_SCHEMAS: tuple[ToolSchema, ...] = (
    ToolSchema(
        name="add_timer",
        description="Start a named local countdown timer.",
        mutating=True,
        params=(
            ToolParam("name", "string", required=True),
            ToolParam("seconds", "integer", default=0),
            ToolParam("minutes", "integer", default=0),
            ToolParam("hours", "integer", default=0),
        ),
    ),
    ToolSchema(
        name="list_timers",
        description="List active timers and remaining time.",
    ),
    ToolSchema(
        name="delete_timer",
        description="Cancel an active timer by name.",
        mutating=True,
        params=(
            ToolParam("name", "string", required=True),
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class TimerEntry:
    name: str
    total_seconds: int
    ends_at: float


def format_duration(seconds: int) -> str:
    if seconds < 0:
        raise ValueError(f"Duration must be non-negative, got {seconds}")
    if seconds == 0:
        return "0 seconds"
    rem = seconds
    parts: list[str] = []
    for unit_secs, singular, plural in _DURATION_UNITS:
        count, rem = divmod(rem, unit_secs)
        if count:
            parts.append(f"{count} {singular if count == 1 else plural}")
    if len(parts) <= 2:
        return " and ".join(parts)
    return f"{', '.join(parts[:-1])}, and {parts[-1]}"


def _strip_timer_suffix(normalized: str) -> str:
    return normalized.removesuffix(" timer").strip()


class TimerManager:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._timers: list[TimerEntry] = []

    def add(self, name: str, seconds: int = 0, minutes: int = 0, hours: int = 0) -> TimerEntry:
        clean_name = " ".join(name.split())
        if not clean_name:
            raise ValueError("Timer name must be non-empty.")
        if seconds < 0 or minutes < 0 or hours < 0:
            raise ValueError("Timer duration values must be non-negative.")
        total = hours * 3600 + minutes * 60 + seconds
        if total <= 0 or total > MAX_TIMER_SECONDS:
            raise ValueError("Timer duration must be between 1 second and 7 days.")
        now = self._clock()
        # Preserve expired entries for pop_expired(); disambiguate against active timers only
        active_names = {t.name.casefold() for t in self._timers if t.ends_at > now}
        final_name = clean_name
        if final_name.casefold() in active_names:
            idx = 2
            while f"{clean_name} #{idx}".casefold() in active_names:
                idx += 1
            final_name = f"{clean_name} #{idx}"
        entry = TimerEntry(name=final_name, total_seconds=total, ends_at=now + total)
        self._timers.append(entry)
        return entry

    def list_active(self) -> list[tuple[TimerEntry, int]]:
        now = self._clock()
        active = [(e, max(1, math.ceil(e.ends_at - now))) for e in self._timers if e.ends_at > now]
        return sorted(active, key=lambda item: item[0].ends_at)

    def _find_delete_matches(self, name: str) -> list[tuple[int, TimerEntry]]:
        query = " ".join(name.split()).casefold()
        if not query:
            return []
        now = self._clock()
        active = [(i, t) for i, t in enumerate(self._timers) if t.ends_at > now]
        base = _strip_timer_suffix(query)
        matchers: tuple[Callable[[TimerEntry], bool], ...] = (
            lambda t: t.name.casefold() == query,
            lambda t: _strip_timer_suffix(t.name.casefold()) == base,
            lambda t: _strip_timer_suffix(_DISAMBIG_RE.sub("", t.name.casefold()).strip()) == base,
        )
        for step, matches in enumerate(matchers):
            hits = [(i, t) for i, t in active if matches(t)]
            if hits:
                # Exact match accepts immediately; fuzzy tiers return all hits to avoid guessing
                return hits[:1] if step == 0 else hits
        return []

    def delete(self, name: str) -> TimerEntry | None:
        hits = self._find_delete_matches(name)
        # Refuse to guess on ambiguous fuzzy deletes; only single matches are removed
        if len(hits) != 1:
            return None
        return self._timers.pop(hits[0][0])

    def pop_expired(self) -> list[TimerEntry]:
        now = self._clock()
        expired = sorted((t for t in self._timers if t.ends_at <= now), key=lambda t: t.ends_at)
        self._timers = [t for t in self._timers if t.ends_at > now]
        return expired

    async def _handle_add(self, args: dict[str, object]) -> str:
        entry = self.add(
            name=require_str(args, "name"),
            seconds=require_int(args, "seconds", default=0),
            minutes=require_int(args, "minutes", default=0),
            hours=require_int(args, "hours", default=0),
        )
        return f"Started timer '{entry.name}' for {format_duration(entry.total_seconds)}."

    async def _handle_list(self, _args: dict[str, object]) -> str:
        active = self.list_active()
        if not active:
            return "No active timers."
        summary = ", ".join(f"{e.name} ({format_duration(rem)} left)" for e, rem in active)
        return f"Active timers: {summary}."

    async def _handle_delete(self, args: dict[str, object]) -> str:
        name = require_str(args, "name")
        hits = self._find_delete_matches(name)
        if len(hits) == 1:
            deleted = self._timers.pop(hits[0][0])
            return f"Deleted timer '{deleted.name}'."
        if len(hits) > 1:
            matches = ", ".join(entry.name for _, entry in hits)
            raise ValueError(
                f"Multiple active timers match '{name}': {matches}. "
                "Ask the user which one to cancel."
            )
        active = self.list_active()
        if not active:
            raise ValueError("No active timers.")
        names = ", ".join(entry.name for entry, _ in active)
        raise ValueError(f"No active timer named '{name}'. Active timers: {names}.")

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        handlers = (self._handle_add, self._handle_list, self._handle_delete)
        return tuple(s.bind(h) for s, h in zip(TIMER_TOOL_SCHEMAS, handlers, strict=True))
