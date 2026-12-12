"""Tests for ElevenLabs v3-style tagged text export."""

from __future__ import annotations

import math

import pytest

from prosodic_transcription.model import (
    AudioInfo,
    Pause,
    PitchPoint,
    ProsodicEvent,
    Transcript,
    Word,
)
from prosodic_transcription.tags import to_tagged_text

_AUDIO = AudioInfo(duration=10.0, sample_rate=16000)


def test_empty_transcript() -> None:
    transcript = Transcript(audio=_AUDIO)
    assert to_tagged_text(transcript) == ""


def test_pause_only_transcript() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        pauses=[Pause(start=0.2, end=0.8), Pause(start=1.0, end=2.5)],
    )
    assert to_tagged_text(transcript) == ""


def test_plain_words() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="hello", start=0.1, end=0.5),
            Word(text="bright", start=0.6, end=1.0),
            Word(text="world", start=1.1, end=1.5),
        ],
    )
    assert to_tagged_text(transcript) == "hello bright world"


def test_words_sorted_by_start_time() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="third", start=1.2, end=1.6),
            Word(text="first", start=0.1, end=0.4),
            Word(text="second", start=0.5, end=1.0),
        ],
    )
    assert to_tagged_text(transcript) == "first second third"


def test_pause_tags_and_exact_limits() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="one", start=0.0, end=0.1),
            Word(text="two", start=0.4, end=0.5),
            Word(text="three", start=1.0, end=1.2),
            Word(text="four", start=2.4, end=2.8),
            Word(text="five", start=3.6, end=4.0),
            Word(text="six", start=6.0, end=6.5),
        ],
        pauses=[
            # 0.3s < 0.5 -> [short pause]
            Pause(start=0.1, end=0.4),
            # 0.5s == short_below -> [pause]
            Pause(start=0.5, end=1.0),
            # 1.2s == long_from -> [long pause]
            Pause(start=1.2, end=2.4),
            # 0.8s between 0.5 and 1.2 -> [pause]
            Pause(start=2.8, end=3.6),
            # 2.0s > 1.2 -> [long pause]
            Pause(start=4.0, end=6.0),
        ],
    )
    # Verify the two boundary durations are exact in IEEE 754 arithmetic.
    assert transcript.pauses[1].duration == 0.5
    assert transcript.pauses[2].duration == 1.2

    assert (
        to_tagged_text(transcript)
        == "one [short pause] two [pause] three [long pause] four [pause] five [long pause] six"
    )


def test_custom_limits_including_equal_limits() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="a", start=0.0, end=0.25),
            Word(text="b", start=0.5, end=0.75),
            Word(text="c", start=1.25, end=1.5),
        ],
        pauses=[
            Pause(start=0.25, end=0.5),  # 0.25s
            Pause(start=0.75, end=1.25),  # 0.5s
        ],
    )
    assert to_tagged_text(transcript, short_below=0.5, long_from=0.5) == (
        "a [short pause] b [long pause] c"
    )


def test_leading_and_trailing_pauses_omitted() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="hello", start=0.8, end=1.2),
            Word(text="world", start=1.8, end=2.2),
        ],
        pauses=[
            # Midpoint 0.4 < 0.8 -> before first word (omitted)
            Pause(start=0.0, end=0.8),
            # Midpoint 0.8 == first word start -> before first word (omitted)
            Pause(start=0.6, end=1.0),
            # Midpoint 1.5 between words -> included
            Pause(start=1.2, end=1.8),
            # Midpoint 2.8 > 1.8 -> after last word (omitted)
            Pause(start=2.2, end=3.4),
        ],
    )
    assert to_tagged_text(transcript) == "hello [pause] world"


def test_pause_midpoint_equal_to_word_start_placed_before_word() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="one", start=0.0, end=0.4),
            Word(text="two", start=1.0, end=1.5),
        ],
        # Midpoint is 1.0 == start of "two", duration is 0.4s -> [short pause] before "two".
        pauses=[Pause(start=0.8, end=1.2)],
    )
    assert to_tagged_text(transcript) == "one [short pause] two"


def test_multiple_pauses_between_two_words_in_chronological_order() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="start", start=0.0, end=0.3),
            Word(text="end", start=3.0, end=3.4),
        ],
        pauses=[
            Pause(start=1.2, end=2.6),  # 1.4s -> [long pause], midpoint 1.9
            Pause(start=0.4, end=0.7),  # 0.3s -> [short pause], midpoint 0.55
        ],
    )
    assert to_tagged_text(transcript) == "start [short pause] [long pause] end"


def test_accented_word() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="really", start=0.0, end=0.5),
            Word(text="good", start=0.6, end=1.0),
            Word(text="café", start=1.1, end=1.5),
        ],
        events=[
            ProsodicEvent(kind="accent", label="H*", start=0.1, end=0.4),
            ProsodicEvent(kind="accent", label="L+H*", start=1.2, end=1.4),
        ],
    )
    assert to_tagged_text(transcript) == "REALLY good CAFÉ"


def test_accent_midpoint_boundaries() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="start_hit", start=1.0, end=1.5),
            Word(text="end_miss", start=2.0, end=2.5),
        ],
        events=[
            # Midpoint is 1.0 == start of "start_hit" (included).
            ProsodicEvent(kind="accent", label="H*", start=0.9, end=1.1),
            # Midpoint is 2.5 == end of "end_miss" (excluded).
            ProsodicEvent(kind="accent", label="H*", start=2.4, end=2.6),
        ],
    )
    assert to_tagged_text(transcript) == "START_HIT end_miss"


def test_other_events_and_pitch_are_ignored() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="hello", start=0.0, end=0.5),
            Word(text="world", start=0.6, end=1.0),
        ],
        pitch=[
            PitchPoint(time=0.1, hz=150.0),
            PitchPoint(time=0.2, hz=None),
            PitchPoint(time=0.7, hz=210.5),
        ],
        events=[
            ProsodicEvent(kind="boundary", label="H%", start=0.8, end=1.0),
            ProsodicEvent(kind="tone", label="rise", start=0.1, end=0.4),
        ],
    )
    assert to_tagged_text(transcript) == "hello world"


def test_brackets_in_word_replaced_with_parentheses() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="[pause]", start=0.0, end=0.4),
            Word(text="item[1]", start=0.5, end=0.9),
            Word(text="[[sigh]]", start=1.0, end=1.4),
        ],
        events=[ProsodicEvent(kind="accent", label="H*", start=1.1, end=1.3)],
    )
    assert to_tagged_text(transcript) == "(pause) item(1) ((SIGH))"


@pytest.mark.parametrize("short_below", [0.0, -0.1, -5.0, math.nan, math.inf])
def test_invalid_short_below_raises_value_error(short_below: float) -> None:
    transcript = Transcript(audio=_AUDIO)
    with pytest.raises(ValueError):
        to_tagged_text(transcript, short_below=short_below)


@pytest.mark.parametrize(
    ("short_below", "long_from"),
    [
        (0.5, 0.4),
        (1.0, 0.99),
        (0.5, -0.2),
        (0.5, math.nan),
        (0.5, math.inf),
    ],
)
def test_invalid_long_from_raises_value_error(short_below: float, long_from: float) -> None:
    transcript = Transcript(audio=_AUDIO)
    with pytest.raises(ValueError):
        to_tagged_text(transcript, short_below=short_below, long_from=long_from)


def test_docstring_notes_limitations_and_defaults() -> None:
    doc = (to_tagged_text.__doc__ or "").lower()
    assert "pitch" in doc
    assert "lost" in doc
    assert "elevenlabs" in doc
    assert "default" in doc
    assert "capital" in doc
    assert "suggest" in doc
