from __future__ import annotations

import pytest

from core.config import (
    FewShotExample,
    NoticesConfig,
    PromptsConfig,
    SessionConfig,
    Tone,
    TonePhrases,
)
from core.session import (
    SessionStore,
    TurnRecord,
    build_gemini_contents,
    build_openai_messages,
    estimate_tokens,
    estimate_turn_tokens,
)
from tools.registry import JsonMap


def _session_cfg(
    *,
    ttl: float = 300.0,
    max_tokens: int = 1200,
    max_turns: int = 6,
    evict_chunk: int = 3,
) -> SessionConfig:
    return SessionConfig(
        memory_timeframe_seconds=ttl,
        max_history_tokens=max_tokens,
        max_history_turns=max_turns,
        evict_turn_chunk=evict_chunk,
        tool_output_max_tokens=250,
        max_tool_retries=2,
    )


def _prompts_cfg() -> PromptsConfig:
    phrases = TonePhrases(neutral=("ok",), sassy=("fine",))
    notices = NoticesConfig(
        gemini_offline="offline",
        memory_overflow="overflow",
        gemini_replay_missing="Ask Gemini what?",
        gemini_replay_blocked="Already changed something.",
    )
    return PromptsConfig(
        base_system="Base system.",
        system={"neutral": "Neutral system.", "sassy": "Sassy system."},
        sassy_few_shot=(FewShotExample(user="hi", assistant="hello"),),
        greetings=phrases,
        tier3_fillers=phrases,
        tier4_fillers=phrases,
        tool_fillers=phrases,
        notices=notices,
        tone_switch_note="Switch immediately to {tone} tone.",
    )


def _turn(
    idx: int,
    *,
    tone: Tone = "neutral",
    mutated: bool = False,
    text_len: int = 0,
    tone_note: str | None = None,
) -> TurnRecord:
    user = f"q{idx}" if text_len == 0 else "u" * text_len
    assistant = f"a{idx}" if text_len == 0 else "a" * text_len
    return TurnRecord(
        user_text=user,
        assistant_text=assistant,
        tone=tone,
        backend="local",
        mutated=mutated,
        tone_note=tone_note,
    )


def test_token_estimation_and_store_validation() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("abcdef") == 2
    assert estimate_tokens("abcdefg") == 3

    plain = _turn(1)
    assert estimate_turn_tokens(plain) == estimate_tokens("q1") + estimate_tokens("a1") + 16
    noted = _turn(1, tone_note="Switch immediately to sassy tone.")
    assert estimate_turn_tokens(noted) > estimate_turn_tokens(plain)

    cfg = _session_cfg()
    for bad_val in (0, -1):
        with pytest.raises(ValueError):
            SessionStore(cfg, max_sessions=bad_val)
    with pytest.raises(ValueError):
        SessionStore(cfg, static_prefix_tokens=-1)
    with pytest.raises(TypeError):
        SessionStore(cfg, max_sessions=True)
    with pytest.raises(TypeError):
        SessionStore(cfg, static_prefix_tokens=False)

    store = SessionStore(cfg)
    with pytest.raises(ValueError):
        store.static_prefix_tokens = -5
    with pytest.raises(TypeError):
        store.static_prefix_tokens = True
    with pytest.raises(ValueError):
        store.would_overflow("local", "hi", context_limit=0, reserve_tokens=10)
    with pytest.raises(ValueError):
        store.would_overflow("local", "hi", context_limit=100, reserve_tokens=-1)
    with pytest.raises(TypeError):
        store.would_overflow("local", "hi", context_limit=True, reserve_tokens=10)
    with pytest.raises(TypeError):
        store.would_overflow("local", "hi", context_limit=100, reserve_tokens=False)


def test_session_id_normalization_and_blank_rejection() -> None:
    prompts = _prompts_cfg()
    store = SessionStore(_session_cfg())
    store.record_turn(" local ", _turn(1, tone="neutral"))

    assert len(store.get_turns("local")) == 1
    assert store.active_tone(" local") == "neutral"
    assert store.estimated_history_tokens("local ") > 0

    for blank in ("", "   "):
        with pytest.raises(ValueError):
            store.get_turns(blank)
        with pytest.raises(ValueError):
            store.active_tone(blank)
        with pytest.raises(ValueError):
            store.tone_switch_note(blank, "sassy", prompts)
        with pytest.raises(ValueError):
            store.record_turn(blank, _turn(1))
        with pytest.raises(ValueError):
            store.evict_oldest_chunk(blank)
        with pytest.raises(ValueError):
            store.prepare_gemini_replay(blank, prompts.notices)
        with pytest.raises(ValueError):
            store.commit_gemini_replay(blank, _turn(1))
        with pytest.raises(ValueError):
            store.reset(blank)
        with pytest.raises(ValueError):
            store.estimated_history_tokens(blank)
        with pytest.raises(ValueError):
            store.would_overflow(blank, "hi", context_limit=100, reserve_tokens=10)


def test_multi_session_isolation_ttl_and_reset() -> None:
    now = [10.0]
    store = SessionStore(_session_cfg(ttl=300.0), clock=lambda: now[0])

    store.record_turn("local", _turn(1, tone="neutral"))
    store.record_turn("discord:123", _turn(2, tone="sassy"))

    assert len(store.get_turns("local")) == 1
    assert store.get_turns("local")[0].user_text == "q1"
    assert store.active_tone("local") == "neutral"

    assert len(store.get_turns("discord:123")) == 1
    assert store.get_turns("discord:123")[0].user_text == "q2"
    assert store.active_tone("discord:123") == "sassy"

    # Reading near TTL must not extend expiration
    now[0] = 310.0
    assert len(store.get_turns("local")) == 1

    now[0] = 310.1
    assert store.get_turns("local") == ()
    assert store.active_tone("local") is None

    store.record_turn("discord:123", _turn(3, tone="sassy"))
    assert len(store.get_turns("discord:123")) == 1
    store.reset("discord:123")
    assert store.get_turns("discord:123") == ()


def test_chunked_kv_eviction_by_turns_and_tokens() -> None:
    store = SessionStore(_session_cfg(max_turns=6, evict_chunk=3, max_tokens=1200))
    for i in range(1, 7):
        assert store.record_turn("local", _turn(i)) == 0
    assert len(store.get_turns("local")) == 6

    # 7th turn exceeds max_turns=6 -> evicts chunk of 3 (7 -> 4)
    assert store.record_turn("local", _turn(7)) == 3
    assert [t.user_text for t in store.get_turns("local")] == ["q4", "q5", "q6", "q7"]

    # Token-budget eviction: 6 turns at 36 tokens each = 216 > 200 -> 6 -> 3
    tok_store = SessionStore(_session_cfg(max_turns=6, evict_chunk=3, max_tokens=200))
    for i in range(1, 6):
        assert tok_store.record_turn("local", _turn(i, text_len=30)) == 0
    assert tok_store.record_turn("local", _turn(6, text_len=30)) == 3
    assert len(tok_store.get_turns("local")) == 3

    # A single oversized turn stays retained until explicit overflow recovery
    tiny_store = SessionStore(_session_cfg(max_turns=4, evict_chunk=2, max_tokens=50))
    tiny_store.record_turn("local", _turn(1, text_len=150))
    assert len(tiny_store.get_turns("local")) == 1
    assert tiny_store.record_turn("local", _turn(2, text_len=150)) == 1
    assert len(tiny_store.get_turns("local")) == 1
    assert tiny_store.get_turns("local")[0].user_text == "u" * 150


def test_evict_oldest_chunk_and_overflow_helper() -> None:
    store = SessionStore(_session_cfg(max_turns=6, evict_chunk=3))
    store.static_prefix_tokens = 200
    assert store.static_prefix_tokens == 200
    assert store.evict_oldest_chunk("missing") == 0

    for i in range(1, 7):
        store.record_turn("local", _turn(i, text_len=30))
    assert store.estimated_history_tokens("local") == 6 * 36

    # 200 prefix + 216 history + 2 user + 8 overhead + 100 reserve = 526
    assert store.would_overflow("local", "hello", context_limit=525, reserve_tokens=100) is True
    assert store.would_overflow("local", "hello", context_limit=526, reserve_tokens=100) is False

    assert store.evict_oldest_chunk("local") == 3
    assert len(store.get_turns("local")) == 3
    assert store.evict_oldest_chunk("local") == 3
    assert store.get_turns("local") == ()
    assert store.evict_oldest_chunk("local") == 0


def test_gemini_replay_plan_ttl_crossover_and_clobber_guard() -> None:
    prompts = _prompts_cfg()
    notices = prompts.notices
    now = [0.0]
    store = SessionStore(_session_cfg(ttl=300.0, max_tokens=180), clock=lambda: now[0])

    missing = store.prepare_gemini_replay("local", notices)
    assert missing.ok is False
    assert missing.error_message == notices.gemini_replay_missing

    store.record_turn("local", _turn(1, mutated=False))
    store.record_turn("local", _turn(2, mutated=True))
    blocked = store.prepare_gemini_replay("local", notices)
    assert blocked.ok is False
    assert blocked.error_message == notices.gemini_replay_blocked

    store.record_turn("local", _turn(3, mutated=False))
    now[0] = 297.0
    plan = store.prepare_gemini_replay("local", notices)
    assert plan.ok is True
    assert plan.user_text == "q3"
    assert plan.target_turn is not None
    assert plan.target_turn.user_text == "q3"
    assert [t.user_text for t in plan.prior_turns] == ["q1", "q2"]

    # Replay crossing the 300s TTL boundary mid-stream still commits cleanly
    now[0] = 301.0
    replacement = TurnRecord(
        user_text="q3",
        assistant_text="a" * 450,
        tone="sassy",
        backend="gemini",
        gemini_model_parts=({"text": "better answer", "thoughtSignature": "sig-1"},),
    )
    evicted = store.commit_gemini_replay("local", replacement, expected_turn=plan.target_turn)
    assert evicted == 2
    turns = store.get_turns("local")
    assert len(turns) == 1
    assert turns[-1].backend == "gemini"
    assert store.active_tone("local") == "sassy"

    # Concurrent turn arriving before commit must fail fast instead of clobbering
    stale_plan = store.prepare_gemini_replay("local", notices)
    store.record_turn("local", _turn(4, mutated=False))
    with pytest.raises(ValueError):
        store.commit_gemini_replay("local", _turn(3), expected_turn=stale_plan.target_turn)

    # Mutated last turn or reset session cannot be overwritten
    store.record_turn("local", _turn(5, mutated=True))
    with pytest.raises(ValueError):
        store.commit_gemini_replay("local", _turn(5))
    store.reset("local")
    with pytest.raises(ValueError):
        store.commit_gemini_replay("local", _turn(5))


def test_tone_switch_note_and_lru_session_cap() -> None:
    prompts = _prompts_cfg()
    now = [0.0]
    store = SessionStore(_session_cfg(ttl=100.0), clock=lambda: now[0], max_sessions=2)

    assert store.tone_switch_note("s1", "sassy", prompts) is None
    store.record_turn("s1", _turn(1, tone="neutral"))
    assert store.tone_switch_note("s1", "neutral", prompts) is None
    assert store.tone_switch_note("s1", "sassy", prompts) == "Switch immediately to sassy tone."

    now[0] = 10.0
    store.record_turn("s2", _turn(2, tone="neutral"))
    # Touch s1 so s2 becomes least recently used
    now[0] = 20.0
    store.record_turn("s1", _turn(3, tone="sassy"))
    now[0] = 30.0
    store.record_turn("s3", _turn(4, tone="neutral"))

    assert len(store.get_turns("s1")) == 2
    assert store.get_turns("s2") == ()
    assert len(store.get_turns("s3")) == 1


def test_message_builders_preserve_tone_note_and_isolate_gemini_parts() -> None:
    with pytest.raises(ValueError):
        TurnRecord(
            user_text="u",
            assistant_text="a",
            tone="neutral",
            backend="gemini",
            gemini_model_parts=({"functionCall": {"name": "add_timer", "args": {}}},),
        )

    few_shot = (FewShotExample(user="ex u", assistant="ex a"),)
    input_part: JsonMap = {
        "text": "gem reply",
        "thoughtSignature": "abc123",
        "meta": {"nested": "orig"},
    }
    switched_turn = TurnRecord(
        user_text="u2",
        assistant_text="gem reply",
        tone="sassy",
        backend="gemini",
        tone_note="Switch immediately to sassy tone.",
        gemini_model_parts=(input_part,),
    )
    # Ingest deep-copy: mutating caller dict after TurnRecord creation must not leak in
    input_meta = input_part["meta"]
    assert isinstance(input_meta, dict)
    input_meta["nested"] = "corrupted"

    turns = (
        TurnRecord(user_text="u1", assistant_text="a1", tone="neutral", backend="local"),
        switched_turn,
    )

    # Turn 3 renders Turn 2's tone_note identically so KV prefix stays warm
    openai_msgs = build_openai_messages(
        "Static sys.",
        turns,
        "turn 3 question",
        few_shot=few_shot,
    )
    assert openai_msgs[0] == {"role": "system", "content": "Static sys."}
    assert openai_msgs[1] == {"role": "user", "content": "ex u"}
    assert openai_msgs[2] == {"role": "assistant", "content": "ex a"}
    assert openai_msgs[3] == {"role": "user", "content": "u1"}
    assert openai_msgs[4] == {"role": "assistant", "content": "a1"}
    assert openai_msgs[5] == {
        "role": "user",
        "content": "Switch immediately to sassy tone.\n\nu2",
    }
    assert openai_msgs[6] == {"role": "assistant", "content": "gem reply"}
    assert openai_msgs[7] == {"role": "user", "content": "turn 3 question"}

    # Dynamic system message sits at index 1 (after static system, before few_shot & turns)
    split_msgs = build_openai_messages(
        "Static sys.",
        turns,
        "turn 3 question",
        dynamic_system="Today's date is 2026-12-24.\nPersona: concise.",
        few_shot=few_shot,
    )
    assert split_msgs[0] == {"role": "system", "content": "Static sys."}
    assert split_msgs[1] == {
        "role": "system",
        "content": "Today's date is 2026-12-24.\nPersona: concise.",
    }
    assert split_msgs[2] == {"role": "user", "content": "ex u"}
    assert split_msgs[3] == {"role": "assistant", "content": "ex a"}
    assert split_msgs[4] == {"role": "user", "content": "u1"}
    assert len(split_msgs) == 9
    assert (
        build_openai_messages("Static sys.", (), "hi", dynamic_system="   ")
        == [{"role": "system", "content": "Static sys."}, {"role": "user", "content": "hi"}]
    )

    gemini_contents = build_gemini_contents(
        turns,
        "turn 3 question",
        tone_note="Switch to neutral.",
        few_shot=few_shot,
    )
    assert gemini_contents[4] == {
        "role": "user",
        "parts": [{"text": "Switch immediately to sassy tone.\n\nu2"}],
    }
    assert gemini_contents[6] == {
        "role": "user",
        "parts": [{"text": "Switch to neutral.\n\nturn 3 question"}],
    }

    parts = gemini_contents[5]["parts"]
    assert isinstance(parts, list)
    out_part = parts[0]
    assert isinstance(out_part, dict)
    out_meta = out_part["meta"]
    assert isinstance(out_meta, dict)
    assert out_meta["nested"] == "orig"

    # Egress deep-copy: mutating returned nested dict must not affect subsequent builds
    out_meta["nested"] = "mutated_out"
    second_build = build_gemini_contents(turns, "turn 4")
    second_parts = second_build[3]["parts"]
    assert isinstance(second_parts, list)
    second_part = second_parts[0]
    assert isinstance(second_part, dict)
    second_meta = second_part["meta"]
    assert isinstance(second_meta, dict)
    assert second_meta["nested"] == "orig"
