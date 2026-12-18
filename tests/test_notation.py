"""Tests for inline prosodic notation (specification v0.1)."""

from __future__ import annotations

import pytest

from prosodic_transcription.model import AudioInfo, Pause, ProsodicEvent, Transcript, Word
from prosodic_transcription.notation import pause_symbol, to_notation

_AUDIO = AudioInfo(duration=5.0, sample_rate=16000)
_WORDS = (
    Word("You're", 0.10, 0.30),
    Word("leaving", 0.30, 0.70),
    Word("now", 0.70, 1.00),
)


def _transcript(events=(), pauses=(), words=_WORDS) -> Transcript:
    return Transcript(audio=_AUDIO, words=words, events=events, pauses=pauses)


def test_empty_transcript_renders_empty_string() -> None:
    assert to_notation(Transcript(audio=_AUDIO)) == ""


def test_plain_words_without_events() -> None:
    assert to_notation(_transcript()) == "You're leaving now"


def test_statement_and_question_differ_only_in_tone() -> None:
    common = (
        ProsodicEvent("accent", "accent", 0.30, 0.70),
        ProsodicEvent("accent", "accent", 0.70, 1.00),
        ProsodicEvent("boundary", "major", 1.00, 1.00),
    )
    statement = _transcript(common + (ProsodicEvent("tone", "fall", 0.70, 1.00),))
    question = _transcript(common + (ProsodicEvent("tone", "rise", 0.70, 1.00),))

    assert to_notation(statement) == "You're ˈleaving ↘now ‖"
    assert to_notation(question) == "You're ˈleaving ↗now ‖"
    assert to_notation(statement, fallback=True) == "You're 'leaving \\now ||"
    assert to_notation(question, fallback=True) == "You're 'leaving /now ||"


def test_emphasis_comes_before_tone() -> None:
    transcript = _transcript(
        (
            ProsodicEvent("accent", "emphasis", 0.10, 0.30),
            ProsodicEvent("tone", "fall", 0.10, 0.30),
        )
    )
    assert to_notation(transcript) == "\"↘You're leaving now"


def test_emphasis_wins_over_plain_accent_on_same_word() -> None:
    transcript = _transcript(
        (
            ProsodicEvent("accent", "emphasis", 0.30, 0.70),
            ProsodicEvent("accent", "accent", 0.35, 0.65),
        )
    )
    assert to_notation(transcript) == "You're \"leaving now"


@pytest.mark.parametrize(
    ("label", "symbol", "fallback"),
    [
        ("fall-rise", "↘↗", "\\/"),
        ("rise-fall", "↗↘", "/\\"),
        ("level", "→", "-"),
    ],
)
def test_complex_tones(label: str, symbol: str, fallback: str) -> None:
    transcript = _transcript((ProsodicEvent("tone", label, 0.70, 1.00),))
    assert to_notation(transcript) == f"You're leaving {symbol}now"
    assert to_notation(transcript, fallback=True) == f"You're leaving {fallback}now"


def test_boundaries_and_pauses_between_words() -> None:
    words = (
        Word("If", 0.0, 0.2),
        Word("it", 0.2, 0.3),
        Word("rains", 0.3, 0.8),
        Word("we", 1.4, 1.6),
        Word("stay", 1.6, 2.0),
    )
    transcript = _transcript(
        events=(
            ProsodicEvent("tone", "fall-rise", 0.3, 0.8),
            ProsodicEvent("boundary", "minor", 0.8, 0.8),
            ProsodicEvent("tone", "fall", 1.6, 2.0),
            ProsodicEvent("boundary", "major", 2.0, 2.0),
        ),
        pauses=(Pause(0.8, 1.4),),
        words=words,
    )
    assert to_notation(transcript) == "If it ↘↗rains | (..) we ↘stay ‖"
    assert to_notation(transcript, timed_pauses=True) == ("If it ↘↗rains | (0.6s) we ↘stay ‖")


def test_leading_and_trailing_silence_not_written() -> None:
    transcript = _transcript(pauses=(Pause(0.0, 0.1), Pause(1.0, 2.0)))
    assert to_notation(transcript) == "You're leaving now"


def test_major_boundary_wins_over_minor() -> None:
    transcript = _transcript(
        (
            ProsodicEvent("boundary", "minor", 1.0, 1.0),
            ProsodicEvent("boundary", "major", 1.0, 1.0),
        )
    )
    assert to_notation(transcript) == "You're leaving now ‖"


def test_unknown_kind_ignored_and_unknown_label_rejected() -> None:
    assert to_notation(_transcript((ProsodicEvent("voice", "creak", 0.7, 1.0),))) == (
        "You're leaving now"
    )
    with pytest.raises(ValueError, match="Unknown tone label"):
        to_notation(_transcript((ProsodicEvent("tone", "H*", 0.7, 1.0),)))


@pytest.mark.parametrize(
    ("duration", "expected"),
    [(0.1, "(.)"), (0.3, "(..)"), (0.8, "(..)"), (0.81, "(...)")],
)
def test_pause_symbol_thresholds(duration: float, expected: str) -> None:
    assert pause_symbol(duration) == expected


def test_event_between_words_attaches_to_nearest_word() -> None:
    words = (Word("a", 0.0, 0.2), Word("b", 0.5, 0.7))
    transcript = _transcript((ProsodicEvent("accent", "accent", 0.45, 0.48),), words=words)
    assert to_notation(transcript) == "a ˈb"


def test_punctuation_is_not_written() -> None:
    words = (Word("Really?", 0.0, 0.4), Word("I'm", 0.5, 0.7), Word("well-known.", 0.7, 1.2))
    transcript = _transcript((ProsodicEvent("tone", "rise", 0.0, 0.4),), words=words)
    assert to_notation(transcript) == "\u2197Really I'm well-known"
