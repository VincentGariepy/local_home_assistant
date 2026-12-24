from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "RouteTier",
    "RoutingCueResult",
    "is_stop_command",
    "parse_routing_cue",
]

type RouteTier = Literal["local_balanced", "local_quality", "gemini", "gemini_replay"]

_INCOMPLETE_REMAINDERS = frozenset(
    {"what", "who", "why", "how", "when", "where", "which", "about", "to"}
)
_STOP_EDGE_PUNCT_RE = re.compile(r"^[.!?…,;:\-\u2013\u2014'\"\s]+|[.!?…,;:\-\u2013\u2014'\"\s]+$")
_STOP_SEP_RE = re.compile(r"[,\s]+")
_STOP_COMMAND_RE = re.compile(r"^(?:please\s+)?(?:stop|shut up|be quiet|quiet)(?:\s+please)?$")

_REPLAY_RE = re.compile(
    r"^(?:(?:actually|please|hey)[,\s]+)?"
    r"(?P<cue>ask gemini that instead|try gemini(?: instead)?|ask gemini instead"
    r"|use gemini instead|send that to gemini|ask gemini again"
    r"|ask gemini (?:about )?that|use gemini (?:for|on) that)[.!?]*$",
    re.IGNORECASE,
)
_GEMINI_LEAD_RE = re.compile(
    r"^(?:please[,\s]+)?(?P<cue>(?:ask|use)\s+gemini)"
    r"(?:(?:\s*[,;:.!?]+\s+|\s+[-\u2013\u2014]\s+|\s+)"
    r"(?:(?:about|to)\s+(?!(?:it|this|that)\b[.!?]*$))?|[.!?]*$)",
    re.IGNORECASE,
)
# Require a boundary before trailing cues so questions like "did you ask gemini?" stay local
_GEMINI_TRAIL_RE = re.compile(
    r"(?:(?<=[?!])\s+|[,;:.]+\s*|\s+[-\u2013\u2014]\s+)"
    r"(?:please\s+)?(?P<cue>(?:ask|use)\s+gemini)[.!?]*$",
    re.IGNORECASE,
)
_QUALITY_PHRASES = r"think carefully|take your time|think hard"
_QUALITY_STARTERS = (
    r"what|who|why|how|when|where|which|can|could|would|should|is|are|do|does|did|will"
    r"|if|i|suppose|imagine|assuming|given"
    r"|explain|solve|compare|calculate|help|tell|figure|check|find|give|write|list|plan|design"
)
_QUALITY_LEAD_RE = re.compile(
    rf"^(?:please[,\s]+)?(?P<cue>{_QUALITY_PHRASES})"
    rf"(?:(?:\s*[,;:.!?]+\s+|\s+[-\u2013\u2014]\s+)(?:(?:and|then)\s+)?|\s+(?:and|then|about)\s+"
    rf"|\s+(?=(?:{_QUALITY_STARTERS})\b|[-+]?\d|\.\d))",
    re.IGNORECASE,
)
# Restrict unpunctuated "and <cue>" to non-questions so "pause and think carefully?" stays local
_QUALITY_TRAIL_RE = re.compile(
    rf"(?:(?<=[?!])\s+|[,;:.]+\s*|\s+[-\u2013\u2014]\s+|\s+and\s+(?=[^?]*$))"
    rf"(?:please\s+)?(?P<cue>{_QUALITY_PHRASES})[.!?]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RoutingCueResult:
    tier: RouteTier
    cue_matched: str | None
    cleaned_text: str


def is_stop_command(text: str) -> bool:
    stripped = _STOP_EDGE_PUNCT_RE.sub("", text)
    norm = _STOP_SEP_RE.sub(" ", stripped.lower())
    return _STOP_COMMAND_RE.match(norm) is not None


def _extract_anchored_cue(
    text: str,
    lead_re: re.Pattern[str],
    trail_re: re.Pattern[str],
) -> tuple[str, str] | None:
    lead = lead_re.match(text)
    if lead is not None:
        return lead.group("cue").lower(), text[lead.end() :].lstrip()
    trail = trail_re.search(text)
    if trail is not None:
        return trail.group("cue").lower(), text[: trail.start()].rstrip(" ,;:-\u2013\u2014")
    return None


def parse_routing_cue(text: str) -> RoutingCueResult:
    stripped = " ".join(text.split())
    if not stripped:
        return RoutingCueResult(tier="local_balanced", cue_matched=None, cleaned_text="")

    replay = _REPLAY_RE.match(stripped)
    if replay is not None:
        return RoutingCueResult(
            tier="gemini_replay",
            cue_matched=replay.group("cue").lower(),
            cleaned_text="",
        )

    gem_hit = _extract_anchored_cue(stripped, _GEMINI_LEAD_RE, _GEMINI_TRAIL_RE)
    if gem_hit is not None:
        cue, remainder = gem_hit
        core = remainder.strip(" .!?")
        if not core:
            return RoutingCueResult(tier="gemini_replay", cue_matched=cue, cleaned_text="")
        if core.casefold() in _INCOMPLETE_REMAINDERS:
            return RoutingCueResult(tier="local_balanced", cue_matched=None, cleaned_text=stripped)
        return RoutingCueResult(tier="gemini", cue_matched=cue, cleaned_text=remainder)

    qual_hit = _extract_anchored_cue(stripped, _QUALITY_LEAD_RE, _QUALITY_TRAIL_RE)
    if qual_hit is not None:
        cue, remainder = qual_hit
        if remainder.strip(" .!?"):
            return RoutingCueResult(tier="local_quality", cue_matched=cue, cleaned_text=remainder)
        return RoutingCueResult(tier="local_balanced", cue_matched=None, cleaned_text=stripped)

    return RoutingCueResult(tier="local_balanced", cue_matched=None, cleaned_text=stripped)
