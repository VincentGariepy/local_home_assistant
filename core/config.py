from __future__ import annotations

import math
import os
import re
import string
import unicodedata
from collections.abc import Mapping
from dataclasses import Field, dataclass, fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Literal, Protocol, get_args, get_origin, get_type_hints

import yaml

Tone = Literal["neutral", "sassy"]
STTModelArch = Literal["SMALL_STREAMING", "TINY_STREAMING", "MEDIUM_STREAMING"]
ThinkingLevel = Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"]
TTSEngineName = Literal["ptts", "kokoro", "piper"]
SearchProvider = Literal["brave"]

_REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_SESSION_ID_RE = re.compile(r"\A[A-Za-z0-9_.:-]{1,64}\Z")


class _DataclassInstance(Protocol):
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _req_non_empty(**values: str) -> None:
    for name, value in values.items():
        _check(bool(value.strip()), f"{name} must be non-empty")


def _req_pos(**values: int | float) -> None:
    for name, value in values.items():
        _check(value > 0, f"{name} must be > 0, got {value}")


def _req_non_neg(**values: int | float) -> None:
    for name, value in values.items():
        _check(value >= 0, f"{name} must be >= 0, got {value}")


def _check_tone_map(mapping: Mapping[Tone, str], label: str) -> None:
    _check(set(mapping) == set(get_args(Tone)), f"{label} must define exact Tone keys")
    for tone, text in mapping.items():
        _check(bool(text.strip()), f"{label}[{tone!r}] must be non-empty")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _norm_key(text: str) -> str:
    return "_".join(_nfc(text).lower().split())


@dataclass(frozen=True, slots=True)
class AudioConfig:
    device_name_match: str
    sample_rate: int
    channels: int
    capture_channel: int
    chunk_samples: int
    drain_silence_ms: int
    follow_up_seconds: float
    wake_speech_check_seconds: float
    pre_trigger_buffer_ms: int
    alarm_max_seconds: float
    alarm_sound_path: str
    fillers_dir: str

    def __post_init__(self) -> None:
        _req_non_empty(device_name_match=self.device_name_match, fillers_dir=self.fillers_dir)
        _req_non_empty(alarm_sound_path=self.alarm_sound_path)
        _req_pos(chunk_samples=self.chunk_samples, follow_up_seconds=self.follow_up_seconds)
        _req_pos(wake_speech_check_seconds=self.wake_speech_check_seconds)
        _req_pos(alarm_max_seconds=self.alarm_max_seconds)
        _req_non_neg(drain_silence_ms=self.drain_silence_ms)
        _req_non_neg(pre_trigger_buffer_ms=self.pre_trigger_buffer_ms)
        # ReSpeaker Lite hardware rate is fixed at 16 kHz; OWW expects 1280-sample (80 ms) multiples
        _check(self.sample_rate == 16000, "sample_rate must be 16000 for ReSpeaker Lite")
        _check(self.chunk_samples % 1280 == 0, "chunk_samples must be a multiple of 1280")
        _check(0 <= self.capture_channel < self.channels, "capture_channel out of range")


@dataclass(frozen=True, slots=True)
class WakeWordEntry:
    name: str
    tone: Tone
    threshold: float
    model_path: str

    def __post_init__(self) -> None:
        _req_non_empty(name=self.name, model_path=self.model_path)
        _check(self.tone in get_args(Tone), f"invalid tone: {self.tone!r}")
        _check(0.0 < self.threshold <= 1.0, "threshold must be in (0, 1]")
        _check(Path(self.model_path).suffix == ".onnx", "wake word model_path must end with .onnx")


@dataclass(frozen=True, slots=True)
class WakeWordsConfig:
    models_dir: str
    entries: tuple[WakeWordEntry, ...]

    def __post_init__(self) -> None:
        _req_non_empty(models_dir=self.models_dir)
        _check(len(self.entries) > 0, "at least one wake word entry is required")
        _check(len({e.name for e in self.entries}) == len(self.entries), "duplicate wake word name")
        stems = {Path(e.model_path).stem for e in self.entries}
        _check(len(stems) == len(self.entries), "duplicate wake word model_path stem")


@dataclass(frozen=True, slots=True)
class STTConfig:
    model_arch: STTModelArch
    language: str
    update_interval: float
    max_utterance_seconds: float
    follow_up_rms_threshold: float
    follow_up_min_duration_seconds: float

    def __post_init__(self) -> None:
        _check(self.model_arch in get_args(STTModelArch), f"invalid arch: {self.model_arch!r}")
        _req_non_empty(language=self.language)
        _req_pos(update_interval=self.update_interval)
        _req_non_neg(follow_up_rms_threshold=self.follow_up_rms_threshold)
        # <= 15 s bounds ONNX Runtime BFCArena memory growth on 4 GB Pi 5
        _check(
            0 < self.follow_up_min_duration_seconds <= self.max_utterance_seconds <= 15.0,
            "invalid STT duration bounds (must satisfy 0 < min_duration <= max_utterance <= 15.0)",
        )


@dataclass(frozen=True, slots=True)
class LLMConfig:
    base_url: str
    model_name: str
    context_limit: int
    turn1_temperature: float
    post_tool_temperature: float
    top_k: int
    repeat_penalty: float
    tier2_max_tokens: int
    tier3_max_tokens: int
    tier3_thinking_budget: int
    tier3_watchdog_seconds: float
    connect_timeout_s: float
    read_timeout_s: float

    def __post_init__(self) -> None:
        _req_non_empty(base_url=self.base_url, model_name=self.model_name)
        _req_pos(top_k=self.top_k, repeat_penalty=self.repeat_penalty)
        _req_pos(tier3_watchdog_seconds=self.tier3_watchdog_seconds)
        _req_pos(connect_timeout_s=self.connect_timeout_s, read_timeout_s=self.read_timeout_s)
        _check(0.0 <= self.turn1_temperature <= 2.0, "turn1_temperature must be in [0, 2]")
        _check(0.0 <= self.post_tool_temperature <= 2.0, "post_tool_temperature must be in [0, 2]")
        _check(0 < self.tier2_max_tokens < self.context_limit, "invalid tier2_max_tokens")
        _check(
            0 <= self.tier3_thinking_budget < self.tier3_max_tokens < self.context_limit,
            "invalid tier3 token/thinking budget",
        )


@dataclass(frozen=True, slots=True)
class GeminiConfig:
    model_name: str
    thinking_level: ThinkingLevel
    max_output_tokens: int
    temperature: float
    connect_timeout_s: float
    ttft_timeout_s: float
    read_timeout_s: float

    def __post_init__(self) -> None:
        _req_non_empty(model_name=self.model_name)
        _check(self.thinking_level in get_args(ThinkingLevel), f"bad level: {self.thinking_level}")
        _req_pos(max_output_tokens=self.max_output_tokens, connect_timeout_s=self.connect_timeout_s)
        _req_pos(ttft_timeout_s=self.ttft_timeout_s, read_timeout_s=self.read_timeout_s)
        _check(0.0 <= self.temperature <= 2.0, "temperature must be in [0, 2]")


@dataclass(frozen=True, slots=True)
class SessionConfig:
    memory_timeframe_seconds: float
    max_history_tokens: int
    max_history_turns: int
    evict_turn_chunk: int
    tool_output_max_tokens: int
    max_tool_retries: int

    def __post_init__(self) -> None:
        _req_pos(memory_timeframe_seconds=self.memory_timeframe_seconds)
        _req_pos(max_history_tokens=self.max_history_tokens, max_tool_retries=self.max_tool_retries)
        _req_pos(tool_output_max_tokens=self.tool_output_max_tokens)
        _check(self.max_history_turns >= 2, "max_history_turns must be >= 2")
        _check(0 < self.evict_turn_chunk < self.max_history_turns, "invalid evict_turn_chunk")


@dataclass(frozen=True, slots=True)
class TTSConfig:
    engine: TTSEngineName
    max_clause_chars: int
    num_threads: int
    output_sample_rate: int
    voices: Mapping[Tone, str]

    def __post_init__(self) -> None:
        _check(self.engine in get_args(TTSEngineName), f"invalid tts engine: {self.engine!r}")
        _req_pos(num_threads=self.num_threads, output_sample_rate=self.output_sample_rate)
        _check(0 < self.max_clause_chars <= 150, "max_clause_chars must be in (0, 150]")
        _check_tone_map(self.voices, "voices")


@dataclass(frozen=True, slots=True)
class SearchConfig:
    provider: SearchProvider
    max_results: int
    rate_limit_seconds: float
    timeout_s: float

    def __post_init__(self) -> None:
        _check(self.provider in get_args(SearchProvider), f"invalid provider: {self.provider!r}")
        _req_pos(max_results=self.max_results, timeout_s=self.timeout_s)
        _req_non_neg(rate_limit_seconds=self.rate_limit_seconds)


@dataclass(frozen=True, slots=True)
class TelemetryConfig:
    logs_dir: str
    tmpfs_dir: str
    flush_interval_seconds: float
    email_from: str
    email_to: str

    def __post_init__(self) -> None:
        _req_non_empty(logs_dir=self.logs_dir, tmpfs_dir=self.tmpfs_dir)
        _req_pos(flush_interval_seconds=self.flush_interval_seconds)
        _check("@" in self.email_from and "@" in self.email_to, "invalid telemetry email")


@dataclass(frozen=True, slots=True)
class AddressesSettingsConfig:
    env_prefix: str
    env_suffix: str
    shared_aliases: Mapping[str, str] = MappingProxyType({})

    def __post_init__(self) -> None:
        _req_non_empty(env_prefix=self.env_prefix, env_suffix=self.env_suffix)
        for alias, target in self.shared_aliases.items():
            _check(bool(alias.strip()) and bool(target.strip()), "shared_aliases must be set")


@dataclass(frozen=True, slots=True)
class WebConfig:
    enabled: bool
    host: str
    port: int
    session_id: str
    max_message_chars: int

    def __post_init__(self) -> None:
        _check(isinstance(self.enabled, bool), "enabled must be a bool")
        _req_non_empty(host=self.host, session_id=self.session_id)
        _check(
            WEB_SESSION_ID_RE.match(self.session_id) is not None,
            f"session_id must match [A-Za-z0-9_.:-]{{1,64}}, got {self.session_id!r}",
        )
        _check(
            not isinstance(self.port, bool)
            and isinstance(self.port, int)
            and 1 <= self.port <= 65535,
            f"port must be an int in [1, 65535], got {self.port!r}",
        )
        _check(
            not isinstance(self.max_message_chars, bool)
            and isinstance(self.max_message_chars, int)
            and self.max_message_chars > 0,
            f"max_message_chars must be an int > 0, got {self.max_message_chars!r}",
        )


@dataclass(frozen=True, slots=True)
class AppConfig:
    audio: AudioConfig
    wake_words: WakeWordsConfig
    stt: STTConfig
    llm: LLMConfig
    gemini: GeminiConfig
    session: SessionConfig
    tts: TTSConfig
    search: SearchConfig
    telemetry: TelemetryConfig
    addresses: AddressesSettingsConfig
    web: WebConfig

    def __post_init__(self) -> None:
        max_gen = max(self.llm.tier2_max_tokens, self.llm.tier3_max_tokens)
        budget = self.session.max_history_tokens + max_gen + self.session.tool_output_max_tokens
        _check(budget < self.llm.context_limit, "history + generation + tool tokens exceed context")


@dataclass(frozen=True, slots=True)
class FewShotExample:
    user: str
    assistant: str

    def __post_init__(self) -> None:
        _req_non_empty(user=self.user, assistant=self.assistant)


@dataclass(frozen=True, slots=True)
class TonePhrases:
    neutral: tuple[str, ...]
    sassy: tuple[str, ...]

    def __post_init__(self) -> None:
        _check(bool(self.neutral) and all(p.strip() for p in self.neutral), "empty neutral phrases")
        _check(bool(self.sassy) and all(p.strip() for p in self.sassy), "empty sassy phrases")

    def for_tone(self, tone: Tone) -> tuple[str, ...]:
        return self.neutral if tone == "neutral" else self.sassy


@dataclass(frozen=True, slots=True)
class NoticesConfig:
    gemini_offline: str
    memory_overflow: str
    gemini_replay_missing: str
    gemini_replay_blocked: str

    def __post_init__(self) -> None:
        _req_non_empty(gemini_offline=self.gemini_offline, memory_overflow=self.memory_overflow)
        _req_non_empty(gemini_replay_missing=self.gemini_replay_missing)
        _req_non_empty(gemini_replay_blocked=self.gemini_replay_blocked)


@dataclass(frozen=True, slots=True)
class PromptsConfig:
    base_system: str
    system: Mapping[Tone, str]
    sassy_few_shot: tuple[FewShotExample, ...]
    greetings: TonePhrases
    tier3_fillers: TonePhrases
    tier4_fillers: TonePhrases
    tool_fillers: TonePhrases
    notices: NoticesConfig
    tone_switch_note: str

    def __post_init__(self) -> None:
        _req_non_empty(base_system=self.base_system)
        _check_tone_map(self.system, "system")
        _check(len(self.sassy_few_shot) > 0, "sassy_few_shot must be non-empty")
        fmt_fields = [
            name
            for _, name, _, _ in string.Formatter().parse(self.tone_switch_note)
            if name is not None
        ]
        _check(fmt_fields == ["tone"], "tone_switch_note must use only '{tone}' format field")

    def system_prompt(self, tone: Tone) -> str:
        return f"{self.base_system}\n{self.system[tone]}"


@dataclass(frozen=True, slots=True)
class AddressesConfig:
    locations: Mapping[str, str]

    def __post_init__(self) -> None:
        for key, value in self.locations.items():
            _check(bool(key.strip()) and bool(value.strip()), "address entries must be set")

    def resolve(self, query: str) -> str:
        cleaned = _nfc(query).strip()
        if not cleaned:
            return ""
        key = _norm_key(cleaned)
        for name, address in self.locations.items():
            if _norm_key(name) == key:
                return _nfc(address).strip()
        if base := key.removesuffix("_address"):
            for name, address in self.locations.items():
                if _norm_key(name).removesuffix("_address") == base:
                    return _nfc(address).strip()
        return cleaned


def _as_str_map(raw: object, label: str) -> dict[str, object]:
    if not isinstance(raw, dict) or not all(isinstance(k, str) for k in raw):
        raise TypeError(f"{label} must be a mapping with string keys")
    return dict(raw)


def _load_yaml_mapping(path: Path) -> dict[str, object]:
    return _as_str_map(yaml.safe_load(path.read_text(encoding="utf-8")), str(path))


def _coerce_value(label: str, value: object, expected: object) -> object:
    if isinstance(expected, type) and is_dataclass(expected):
        return _from_mapping(expected, _as_str_map(value, label))
    origin = get_origin(expected)
    if origin is Literal:
        allowed = get_args(expected)
        if value not in allowed:
            raise ValueError(f"{label} must be one of {allowed}, got {value!r}")
        return value
    if origin is tuple:
        elem_type, ellipsis = get_args(expected)
        if ellipsis is not Ellipsis or not isinstance(value, list):
            raise TypeError(f"{label} must be a list")
        return tuple(_coerce_value(f"{label}[{i}]", v, elem_type) for i, v in enumerate(value))
    if origin is Mapping:
        key_type, val_type = get_args(expected)
        raw_map = _as_str_map(value, label)
        return MappingProxyType(
            {
                _coerce_value(f"{label} key", k, key_type): _coerce_value(
                    f"{label}.{k}", v, val_type
                )
                for k, v in raw_map.items()
            }
        )
    if expected is bool:
        if not isinstance(value, bool):
            raise TypeError(f"{label} must be a bool")
        return value
    if expected is str:
        if not isinstance(value, str):
            raise TypeError(f"{label} must be a str")
        return value
    if expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{label} must be an int")
        return value
    if expected is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{label} must be a float")
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"{label} must be finite, got {value!r}")
        return fval
    raise TypeError(f"Unsupported type for {label}: {expected!r}")


def _from_mapping[T: _DataclassInstance](
    cls: type[T],
    data: Mapping[str, object],
    overrides: Mapping[str, object] | None = None,
) -> T:
    hints = get_type_hints(cls)
    expected = {f.name for f in fields(cls)}
    provided = set(data) | (set(overrides) if overrides else set())
    if unknown := provided - expected:
        raise ValueError(f"Unexpected keys for {cls.__name__}: {sorted(unknown)}")
    if missing := expected - provided:
        raise KeyError(f"Missing keys for {cls.__name__}: {sorted(missing)}")
    kwargs: dict[str, Any] = {
        name: overrides[name]
        if overrides and name in overrides
        else _coerce_value(f"{cls.__name__}.{name}", data[name], hints[name])
        for name in expected
    }
    return cls(**kwargs)


def load_config(path: Path = _REPO_ROOT / "config/settings.yaml") -> AppConfig:
    raw = _load_yaml_mapping(path)
    overrides: dict[str, object] = {}
    if "wake_words" in raw:
        ww_raw = _as_str_map(raw["wake_words"], "wake_words")
        ww_overrides: dict[str, object] = {}
        if "entries" in ww_raw:
            entries: list[WakeWordEntry] = []
            for name, entry_obj in _as_str_map(ww_raw["entries"], "wake_words.entries").items():
                entry_map = _as_str_map(entry_obj, f"wake_words.entries.{name}")
                _check("name" not in entry_map, f"Unexpected key 'name' in wake_words.{name}")
                entries.append(_from_mapping(WakeWordEntry, {"name": name, **entry_map}))
            ww_overrides["entries"] = tuple(entries)
        overrides["wake_words"] = _from_mapping(WakeWordsConfig, ww_raw, ww_overrides)
    return _from_mapping(AppConfig, raw, overrides)


def load_prompts(path: Path = _REPO_ROOT / "config/prompts.yaml") -> PromptsConfig:
    return _from_mapping(PromptsConfig, _load_yaml_mapping(path))


def load_addresses(
    settings: AddressesSettingsConfig,
    environ: Mapping[str, str] | None = None,
) -> AddressesConfig:
    env = os.environ if environ is None else environ
    pattern = re.compile(
        rf"\A{re.escape(settings.env_prefix)}(.+){re.escape(settings.env_suffix)}\Z"
    )
    locations: dict[str, str] = {}
    for key, raw_value in env.items():
        match = pattern.match(key)
        if match is None:
            continue
        name = _norm_key(match.group(1))
        value = _nfc(raw_value).strip()
        if name and value:
            locations[f"{name}_address"] = value
    for alias, target in settings.shared_aliases.items():
        alias_key = _norm_key(alias)
        target_key = _norm_key(target)
        target_val = locations.get(target_key)
        if target_val is None and (base := target_key.removesuffix("_address")):
            target_val = locations.get(f"{base}_address")
        if target_val is not None:
            locations.setdefault(alias_key, target_val)
    return AddressesConfig(locations=MappingProxyType(locations))
