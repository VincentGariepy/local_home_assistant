from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from core.config import FewShotExample, NoticesConfig, PromptsConfig, SessionConfig, Tone
from tools.registry import JsonMap

type BackendName = Literal["local", "gemini"]

_CHARS_PER_TOKEN = 3
_MESSAGE_OVERHEAD_TOKENS = 8


def _require_int(name: str, value: int, *, min_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


def _normalize_session_id(session_id: str) -> str:
    cleaned = session_id.strip()
    if not cleaned:
        raise ValueError("session_id must be non-empty.")
    return cleaned


@dataclass(frozen=True, slots=True)
class TurnRecord:
    user_text: str
    assistant_text: str
    tone: Tone
    backend: BackendName
    mutated: bool = False
    tone_note: str | None = None
    gemini_model_parts: tuple[JsonMap, ...] = ()

    def __post_init__(self) -> None:
        if not self.gemini_model_parts:
            return
        copied: list[JsonMap] = []
        for part in self.gemini_model_parts:
            # Persisting tool calls without paired functionResponse turns breaks Gemini REST history
            if "functionCall" in part:
                raise ValueError("TurnRecord.gemini_model_parts must not contain functionCall.")
            copied.append(copy.deepcopy(part))
        object.__setattr__(self, "gemini_model_parts", tuple(copied))


@dataclass(frozen=True, slots=True)
class ReplayPlan:
    ok: bool
    user_text: str = ""
    prior_turns: tuple[TurnRecord, ...] = ()
    error_message: str = ""
    target_turn: TurnRecord | None = None


@dataclass(slots=True)
class _SessionState:
    turns: list[TurnRecord]
    active_tone: Tone
    last_activity_at: float


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / _CHARS_PER_TOKEN))


def _apply_tone_note(user_text: str, tone_note: str | None) -> str:
    if tone_note is None:
        return user_text
    cleaned = tone_note.strip()
    if not cleaned:
        return user_text
    return f"{cleaned}\n\n{user_text}"


def estimate_turn_tokens(turn: TurnRecord) -> int:
    rendered_user = _apply_tone_note(turn.user_text, turn.tone_note)
    return (
        estimate_tokens(rendered_user)
        + estimate_tokens(turn.assistant_text)
        + 2 * _MESSAGE_OVERHEAD_TOKENS
    )


def _total_turns_tokens(turns: Sequence[TurnRecord]) -> int:
    return sum(estimate_turn_tokens(turn) for turn in turns)


class SessionStore:
    def __init__(
        self,
        cfg: SessionConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_sessions: int = 128,
        static_prefix_tokens: int = 0,
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._max_sessions = _require_int("max_sessions", max_sessions, min_value=1)
        self._static_prefix_tokens = _require_int(
            "static_prefix_tokens",
            static_prefix_tokens,
            min_value=0,
        )
        self._sessions: OrderedDict[str, _SessionState] = OrderedDict()

    @property
    def static_prefix_tokens(self) -> int:
        return self._static_prefix_tokens

    @static_prefix_tokens.setter
    def static_prefix_tokens(self, value: int) -> None:
        self._static_prefix_tokens = _require_int("static_prefix_tokens", value, min_value=0)

    def _is_expired(self, state: _SessionState, now: float) -> bool:
        return (now - state.last_activity_at) > self._cfg.memory_timeframe_seconds

    def _get_active(self, sid: str, *, now: float | None = None) -> _SessionState | None:
        state = self._sessions.get(sid)
        if state is None:
            return None
        current_now = self._clock() if now is None else now
        if self._is_expired(state, current_now):
            del self._sessions[sid]
            return None
        return state

    def _enforce_budget(self, turns: list[TurnRecord]) -> int:
        evicted = 0
        chunk = self._cfg.evict_turn_chunk
        # Evict in fixed chunks so the remaining prefix stays stable for llama-server KV reuse
        while len(turns) > 1 and (
            len(turns) > self._cfg.max_history_turns
            or _total_turns_tokens(turns) > self._cfg.max_history_tokens
        ):
            drop = min(chunk, len(turns) - 1)
            del turns[:drop]
            evicted += drop
        return evicted

    def _prune_sessions(self, now: float) -> None:
        if len(self._sessions) <= self._max_sessions:
            return
        expired = [sid for sid, st in self._sessions.items() if self._is_expired(st, now)]
        for sid in expired:
            del self._sessions[sid]
        while len(self._sessions) > self._max_sessions:
            self._sessions.popitem(last=False)

    def get_turns(self, session_id: str) -> tuple[TurnRecord, ...]:
        state = self._get_active(_normalize_session_id(session_id))
        if state is None:
            return ()
        return tuple(state.turns)

    def active_tone(self, session_id: str) -> Tone | None:
        state = self._get_active(_normalize_session_id(session_id))
        if state is None or not state.turns:
            return None
        return state.active_tone

    def tone_switch_note(
        self,
        session_id: str,
        requested_tone: Tone,
        prompts: PromptsConfig,
    ) -> str | None:
        current = self.active_tone(session_id)
        if current is None or current == requested_tone:
            return None
        return prompts.tone_switch_note.format(tone=requested_tone)

    def record_turn(self, session_id: str, turn: TurnRecord) -> int:
        sid = _normalize_session_id(session_id)
        now = self._clock()
        state = self._get_active(sid, now=now)
        if state is None:
            state = _SessionState(turns=[turn], active_tone=turn.tone, last_activity_at=now)
            self._sessions[sid] = state
        else:
            state.turns.append(turn)
            state.active_tone = turn.tone
            state.last_activity_at = now
        self._sessions.move_to_end(sid)
        evicted = self._enforce_budget(state.turns)
        self._prune_sessions(now)
        return evicted

    def evict_oldest_chunk(self, session_id: str) -> int:
        sid = _normalize_session_id(session_id)
        state = self._get_active(sid)
        if state is None or not state.turns:
            return 0
        drop = min(len(state.turns), self._cfg.evict_turn_chunk)
        del state.turns[:drop]
        if not state.turns:
            del self._sessions[sid]
        return drop

    def prepare_gemini_replay(self, session_id: str, notices: NoticesConfig) -> ReplayPlan:
        state = self._get_active(_normalize_session_id(session_id))
        if state is None or not state.turns:
            return ReplayPlan(ok=False, error_message=notices.gemini_replay_missing)
        last = state.turns[-1]
        if last.mutated:
            return ReplayPlan(ok=False, error_message=notices.gemini_replay_blocked)
        return ReplayPlan(
            ok=True,
            user_text=last.user_text,
            prior_turns=tuple(state.turns[:-1]),
            target_turn=last,
        )

    def commit_gemini_replay(
        self,
        session_id: str,
        replacement: TurnRecord,
        *,
        expected_turn: TurnRecord | None = None,
    ) -> int:
        sid = _normalize_session_id(session_id)
        # Skip TTL expiration here so an in-flight replay crossing the TTL boundary still commits
        state = self._sessions.get(sid)
        if state is None or not state.turns:
            raise ValueError(f"No active turn to replace for session '{sid}'.")
        if state.turns[-1].mutated:
            raise ValueError(f"Cannot replace mutated turn for session '{sid}'.")
        if expected_turn is not None and state.turns[-1] != expected_turn:
            raise ValueError(f"Session '{sid}' changed before replay commit.")
        now = self._clock()
        state.turns[-1] = replacement
        state.active_tone = replacement.tone
        state.last_activity_at = now
        self._sessions.move_to_end(sid)
        evicted = self._enforce_budget(state.turns)
        self._prune_sessions(now)
        return evicted

    def reset(self, session_id: str) -> None:
        self._sessions.pop(_normalize_session_id(session_id), None)

    def estimated_history_tokens(self, session_id: str) -> int:
        state = self._get_active(_normalize_session_id(session_id))
        if state is None:
            return 0
        return _total_turns_tokens(state.turns)

    def would_overflow(
        self,
        session_id: str,
        user_text: str,
        *,
        context_limit: int,
        reserve_tokens: int,
    ) -> bool:
        _require_int("context_limit", context_limit, min_value=1)
        _require_int("reserve_tokens", reserve_tokens, min_value=0)
        projected = (
            self._static_prefix_tokens
            + self.estimated_history_tokens(session_id)
            + estimate_tokens(user_text)
            + _MESSAGE_OVERHEAD_TOKENS
            + reserve_tokens
        )
        return projected > context_limit


def build_openai_messages(
    system_prompt: str,
    turns: Sequence[TurnRecord],
    user_text: str,
    *,
    dynamic_system: str | None = None,
    tone_note: str | None = None,
    few_shot: Sequence[FewShotExample] = (),
) -> list[JsonMap]:
    messages: list[JsonMap] = [{"role": "system", "content": system_prompt}]
    if dynamic_system and dynamic_system.strip():
        messages.append({"role": "system", "content": dynamic_system})
    for ex in few_shot:
        messages.append({"role": "user", "content": ex.user})
        messages.append({"role": "assistant", "content": ex.assistant})
    for turn in turns:
        messages.append(
            {"role": "user", "content": _apply_tone_note(turn.user_text, turn.tone_note)}
        )
        messages.append({"role": "assistant", "content": turn.assistant_text})
    messages.append({"role": "user", "content": _apply_tone_note(user_text, tone_note)})
    return messages


def build_gemini_contents(
    turns: Sequence[TurnRecord],
    user_text: str,
    *,
    tone_note: str | None = None,
    few_shot: Sequence[FewShotExample] = (),
) -> list[JsonMap]:
    contents: list[JsonMap] = []
    for ex in few_shot:
        contents.append({"role": "user", "parts": [{"text": ex.user}]})
        contents.append({"role": "model", "parts": [{"text": ex.assistant}]})
    for turn in turns:
        rendered = _apply_tone_note(turn.user_text, turn.tone_note)
        contents.append({"role": "user", "parts": [{"text": rendered}]})
        # Deep-copy raw Gemini model parts so thoughtSignature stays intact and caller-isolated
        model_parts: list[JsonMap] = (
            [copy.deepcopy(part) for part in turn.gemini_model_parts]
            if turn.gemini_model_parts
            else [{"text": turn.assistant_text}]
        )
        contents.append({"role": "model", "parts": model_parts})
    contents.append({"role": "user", "parts": [{"text": _apply_tone_note(user_text, tone_note)}]})
    return contents
