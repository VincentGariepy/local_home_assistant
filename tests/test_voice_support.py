from __future__ import annotations

import itertools
import logging
import os
import random
import socket
import threading
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
from numpy.typing import NDArray

from audio.output import AudioOutputArbitrator
from audio.tts import filler_wav_path, notice_wav_path
from core.config import FewShotExample, NoticesConfig, PromptsConfig, Tone, TonePhrases
from transports.voice_support import FillerArbitratorProtocol, FillerPlayer, SystemdNotifier


def _check_protocols(arbitrator: AudioOutputArbitrator) -> FillerArbitratorProtocol:
    return arbitrator


class _FakeArbitrator:
    def __init__(
        self,
        *,
        missing_wav: bool = False,
        raise_mid_stream: bool = False,
    ) -> None:
        self._missing_wav = missing_wav
        self._raise_mid_stream = raise_mid_stream
        self.wav_calls: list[tuple[Path, bool, threading.Event | None]] = []
        self.stream_calls: list[tuple[int, bool, threading.Event | None, int]] = []
        self.last_chunks: AsyncIterator[NDArray[np.float32]] | None = None

    async def play_wav(
        self,
        path: Path,
        *,
        gate_capture: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        self.wav_calls.append((path, gate_capture, cancel_event))
        if self._missing_wav:
            raise FileNotFoundError(path)
        return True

    async def play_async_f32_stream(
        self,
        chunks: AsyncIterator[NDArray[np.float32]],
        src_rate: int,
        *,
        gate_capture: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        self.last_chunks = chunks
        if self._raise_mid_stream:
            await anext(chunks)
            raise RuntimeError("stream boom")
        count = 0
        async for chunk in chunks:
            if chunk.size > 0:
                count += 1
        self.stream_calls.append((src_rate, gate_capture, cancel_event, count))
        return True


class _FakeTTS:
    def __init__(self, sample_rate: int = 24000, *, chunks_per_call: int = 1) -> None:
        self.sample_rate = sample_rate
        self._chunks_per_call = chunks_per_call
        self.calls: list[tuple[str, Tone]] = []

    def synthesize(
        self,
        text: str,
        tone: Tone,
        on_chunk: Callable[[NDArray[np.float32]], None] | None = None,
    ) -> NDArray[np.float32]:
        self.calls.append((text, tone))
        arr = np.ones(16, dtype=np.float32) * 0.25
        if on_chunk is not None:
            for _ in range(self._chunks_per_call):
                on_chunk(arr)
        return arr

    def warmup(self, text: str = "Ready.") -> None:
        self.synthesize(text, "neutral")


def _make_prompts() -> PromptsConfig:
    return PromptsConfig(
        base_system="Base.",
        system=MappingProxyType({"neutral": "Neutral.", "sassy": "Sassy."}),
        sassy_few_shot=(FewShotExample(user="Hi?", assistant="Hey."),),
        greetings=TonePhrases(neutral=("Yes?", "Go ahead.", "Listening."), sassy=("What?",)),
        tier3_fillers=TonePhrases(neutral=("Thinking.",), sassy=("Hold on.",)),
        tier4_fillers=TonePhrases(neutral=("Asking Gemini.",), sassy=("Calling Gemini.",)),
        tool_fillers=TonePhrases(neutral=("Checking.",), sassy=("On it.",)),
        notices=NoticesConfig(
            gemini_offline="Gemini is\n  offline right now.",
            memory_overflow="Memory is full.",
            gemini_replay_missing="Ask Gemini what?",
            gemini_replay_blocked="Already changed something.",
        ),
        tone_switch_note="Switch to {tone}.",
    )


@pytest.mark.parametrize("raw_socket", ["", "@", "/", "/tmp/bad\0sock", "relative/notify.sock"])
def test_notifier_disabled_for_empty_or_invalid_socket(
    monkeypatch: pytest.MonkeyPatch, raw_socket: str
) -> None:
    monkeypatch.setenv("NOTIFY_SOCKET", "/run/systemd/notify")
    notifier = SystemdNotifier(
        notify_socket=raw_socket, watchdog_usec="60000000", watchdog_pid=""
    )
    assert not notifier.enabled
    assert not notifier.notify_ready()
    assert notifier.watchdog_interval_seconds is None


def test_notifier_sends_datagrams_over_filesystem_socket(tmp_path: Path) -> None:
    sock_path = tmp_path / "notify.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as server:
        server.bind(str(sock_path))
        server.settimeout(1.0)
        notifier = SystemdNotifier(notify_socket=str(sock_path), watchdog_usec="", watchdog_pid="")
        assert notifier.enabled
        assert notifier.notify_ready()
        assert server.recv(64) == b"READY=1"
        assert notifier.notify_watchdog()
        assert server.recv(64) == b"WATCHDOG=1"
        assert notifier.notify_stopping()
        assert server.recv(64) == b"STOPPING=1"
        assert notifier.notify("STATUS=Listening")
        assert server.recv(64) == b"STATUS=Listening"
        assert not notifier.notify("")


def test_notifier_sends_datagram_over_abstract_socket() -> None:
    name = f"lha_test_{os.getpid()}_{uuid.uuid4().hex}"
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as server:
        server.bind("\0" + name)
        server.settimeout(1.0)
        notifier = SystemdNotifier(notify_socket=f"@{name}", watchdog_usec="", watchdog_pid="")
        assert notifier.enabled
        assert notifier.notify_ready()
        assert server.recv(64) == b"READY=1"


def test_notifier_logs_warning_and_returns_false_on_oserror(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    notifier = SystemdNotifier(
        notify_socket=str(tmp_path / "missing.sock"), watchdog_usec="", watchdog_pid=""
    )
    with caplog.at_level(logging.WARNING):
        ok = notifier.notify_ready()
    assert not ok
    assert any("READY=1" in rec.message for rec in caplog.records)


def test_notifier_reads_defaults_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOTIFY_SOCKET", "/run/systemd/notify")
    monkeypatch.setenv("WATCHDOG_USEC", "60000000")
    monkeypatch.setenv("WATCHDOG_PID", str(os.getpid()))
    notifier = SystemdNotifier()
    assert notifier.enabled
    assert notifier.watchdog_interval_seconds == pytest.approx(30.0)


@pytest.mark.parametrize(
    ("usec", "wd_pid", "expected"),
    [
        ("60000000", None, 30.0),
        ("60000000", "", 30.0),
        ("1000000", "4242", 0.5),
        ("60000000", "9999", None),
        ("60000000", "not-a-pid", None),
        ("+60000000", "4242", None),
        ("60_000_000", "4242", None),
        ("0", "4242", None),
        ("-500", "4242", None),
        ("not-an-int", "4242", None),
        ("", "4242", None),
    ],
)
def test_notifier_watchdog_interval_parsing(
    monkeypatch: pytest.MonkeyPatch, usec: str, wd_pid: str | None, expected: float | None
) -> None:
    monkeypatch.delenv("WATCHDOG_PID", raising=False)
    notifier = SystemdNotifier(
        notify_socket="/run/systemd/notify", watchdog_usec=usec, watchdog_pid=wd_pid, pid=4242
    )
    assert notifier.watchdog_interval_seconds == pytest.approx(expected)


def test_notifier_watchdog_disabled_without_socket() -> None:
    notifier = SystemdNotifier(notify_socket="", watchdog_usec="60000000", watchdog_pid="")
    assert not notifier.enabled
    assert notifier.watchdog_interval_seconds is None


@pytest.mark.parametrize("bad_pid", [0, -1, True])
def test_notifier_rejects_invalid_pid(bad_pid: int) -> None:
    with pytest.raises(ValueError, match="pid"):
        SystemdNotifier(notify_socket="", pid=bad_pid)


@pytest.mark.parametrize("bad_chars", [0, -10, True])
def test_filler_player_rejects_invalid_max_clause_chars(tmp_path: Path, bad_chars: int) -> None:
    with pytest.raises(ValueError, match="max_clause_chars"):
        FillerPlayer(
            _FakeArbitrator(), _FakeTTS(), _make_prompts(), tmp_path, max_clause_chars=bad_chars
        )


async def test_play_filler_plays_cached_wav_when_present(tmp_path: Path) -> None:
    prompts = _make_prompts()
    for idx in range(len(prompts.greetings.neutral)):
        filler_wav_path(tmp_path, "greetings", "neutral", idx).write_bytes(b"wav")
    arb = _FakeArbitrator()
    tts = _FakeTTS()
    cancel = threading.Event()
    player = FillerPlayer(arb, tts, prompts, tmp_path, rng=random.Random(7))

    assert await player.play_filler("greetings", "neutral", gate_capture=False, cancel_event=cancel)
    assert len(arb.wav_calls) == 1
    path, gate_capture, seen_cancel = arb.wav_calls[0]
    assert path.is_file()
    assert not gate_capture
    assert seen_cancel is cancel
    assert arb.stream_calls == []
    assert tts.calls == []


async def test_play_filler_falls_back_to_live_tts_when_wav_missing(tmp_path: Path) -> None:
    arb = _FakeArbitrator()
    tts = _FakeTTS(sample_rate=22050)
    cancel = threading.Event()
    player = FillerPlayer(arb, tts, _make_prompts(), tmp_path, rng=random.Random(3))

    assert await player.play_filler("greetings", "sassy", gate_capture=False, cancel_event=cancel)
    assert arb.wav_calls == []
    assert arb.stream_calls == [(22050, False, cancel, 1)]
    assert tts.calls == [("What?", "sassy")]


async def test_play_filler_falls_back_to_live_tts_on_wav_toctou(tmp_path: Path) -> None:
    wav = filler_wav_path(tmp_path, "greetings", "sassy", 0)
    wav.write_bytes(b"wav")
    arb = _FakeArbitrator(missing_wav=True)
    tts = _FakeTTS()
    player = FillerPlayer(arb, tts, _make_prompts(), tmp_path)

    assert await player.play_filler("greetings", "sassy")
    assert arb.wav_calls == [(wav, True, None)]
    assert arb.stream_calls == [(24000, True, None, 1)]
    assert tts.calls == [("What?", "sassy")]


async def test_play_filler_never_repeats_consecutive_indices(tmp_path: Path) -> None:
    prompts = _make_prompts()
    for idx in range(len(prompts.greetings.neutral)):
        filler_wav_path(tmp_path, "greetings", "neutral", idx).write_bytes(b"wav")
    filler_wav_path(tmp_path, "greetings", "sassy", 0).write_bytes(b"wav")
    arb = _FakeArbitrator()
    player = FillerPlayer(arb, _FakeTTS(), prompts, tmp_path, rng=random.Random(42))

    for _ in range(20):
        await player.play_filler("greetings", "neutral")
    neutral_names = [call[0].name for call in arb.wav_calls]
    assert all(a != b for a, b in itertools.pairwise(neutral_names))

    arb.wav_calls.clear()
    await player.play_filler("greetings", "sassy")
    await player.play_filler("greetings", "sassy")
    assert [call[0].name for call in arb.wav_calls] == [
        "greetings_sassy_0.wav",
        "greetings_sassy_0.wav",
    ]


async def test_play_notice_matches_folded_whitespace_to_cached_wav(tmp_path: Path) -> None:
    expected = notice_wav_path(tmp_path, "gemini_offline", "sassy")
    expected.write_bytes(b"wav")
    arb = _FakeArbitrator()
    tts = _FakeTTS()
    player = FillerPlayer(arb, tts, _make_prompts(), tmp_path)

    assert await player.play_notice("  Gemini   is offline\tright now. ", "sassy")
    assert arb.wav_calls == [(expected, True, None)]
    assert tts.calls == []


async def test_play_notice_falls_back_to_live_tts_for_missing_or_unknown(tmp_path: Path) -> None:
    arb = _FakeArbitrator()
    tts = _FakeTTS()
    player = FillerPlayer(arb, tts, _make_prompts(), tmp_path)

    assert await player.play_notice("Memory   is\nfull.", "neutral")
    assert await player.play_notice("  Timer   done. ", "sassy")
    assert arb.wav_calls == []
    assert tts.calls == [("Memory is full.", "neutral"), ("Timer done.", "sassy")]


@pytest.mark.parametrize("message", ["", "  \n\t ", "...", " *** "])
async def test_play_notice_empty_or_unspoken_message_returns_false(
    tmp_path: Path, message: str
) -> None:
    arb = _FakeArbitrator()
    tts = _FakeTTS()
    player = FillerPlayer(arb, tts, _make_prompts(), tmp_path)

    assert not await player.play_notice(message, "neutral")
    assert arb.wav_calls == []
    assert arb.stream_calls == []
    assert tts.calls == []


async def test_play_notice_closes_stream_generator_when_arbitrator_raises(tmp_path: Path) -> None:
    arb = _FakeArbitrator(raise_mid_stream=True)
    tts = _FakeTTS(chunks_per_call=2)
    player = FillerPlayer(arb, tts, _make_prompts(), tmp_path)

    with pytest.raises(RuntimeError, match="stream boom"):
        await player.play_notice("Timer done.", "neutral")
    assert arb.last_chunks is not None
    with pytest.raises(StopAsyncIteration):
        await anext(arb.last_chunks)


async def test_preset_cancel_event_skips_playback(tmp_path: Path) -> None:
    arb = _FakeArbitrator()
    tts = _FakeTTS()
    cancel = threading.Event()
    cancel.set()
    player = FillerPlayer(arb, tts, _make_prompts(), tmp_path)

    assert not await player.play_filler("greetings", "neutral", cancel_event=cancel)
    assert not await player.play_notice("Memory is full.", "neutral", cancel_event=cancel)
    assert arb.wav_calls == []
    assert arb.stream_calls == []
    assert tts.calls == []
