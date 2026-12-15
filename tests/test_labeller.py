"""Tests for the rule-based prosody labeller using hand-made pitch tracks."""

from __future__ import annotations

import numpy as np
import pytest

from prosodic_transcription.labeller import LabellerSettings, classify_tone, label_prosody
from prosodic_transcription.model import (
    AudioInfo,
    Pause,
    PitchPoint,
    ProsodicEvent,
    Transcript,
    Word,
)
from prosodic_transcription.notation import to_notation

_AUDIO = AudioInfo(duration=2.0, sample_rate=16000)
_STEP = 0.01


def _segment(start: float, end: float, hz_from: float, hz_to: float) -> list[PitchPoint]:
    times = np.arange(start, end, _STEP)
    values = np.linspace(hz_from, hz_to, times.size)
    return [PitchPoint(float(t), float(v)) for t, v in zip(times, values, strict=True)]


def _leaving_now(final_from: float, final_to: float) -> Transcript:
    words = (Word("You're", 0.1, 0.3), Word("leaving", 0.3, 0.7), Word("now", 0.7, 1.0))
    pitch = (
        _segment(0.1, 0.3, 120, 120)
        + _segment(0.3, 0.5, 120, 150)
        + _segment(0.5, 0.7, 150, 125)
        + _segment(0.7, 1.0, final_from, final_to)
    )
    return Transcript(audio=_AUDIO, words=words, pitch=pitch)


def test_statement_gets_final_fall() -> None:
    labelled = label_prosody(_leaving_now(140, 100))
    assert to_notation(labelled) == "You're ˈleaving ↘now ‖"


def test_declarative_question_gets_final_rise() -> None:
    labelled = label_prosody(_leaving_now(110, 170))
    assert to_notation(labelled) == "You're ˈleaving ↗now ‖"


def test_pause_creates_minor_and_major_boundaries() -> None:
    words = (
        Word("rains", 0.0, 0.4),
        Word("tomorrow", 0.45, 1.2),
        Word("home", 2.0, 2.4),
    )
    pitch = (
        _segment(0.0, 0.4, 130, 130)
        + _segment(0.45, 0.85, 140, 110)
        + _segment(0.85, 1.2, 110, 140)
        + _segment(2.0, 2.4, 140, 100)
    )
    transcript = Transcript(
        audio=AudioInfo(duration=3.0, sample_rate=16000),
        words=words,
        pitch=pitch,
        pauses=(Pause(1.2, 2.0),),
    )
    labelled = label_prosody(transcript)
    boundaries = [(e.label, e.start) for e in labelled.events if e.kind == "boundary"]
    assert boundaries == [("major", 1.2), ("major", 2.4)]

    tones = {e.start: e.label for e in labelled.events if e.kind == "tone"}
    assert tones[0.45] == "fall-rise"
    assert tones[2.0] == "fall"

    short = label_prosody(transcript, LabellerSettings(major_pause=1.0))
    assert [e.label for e in short.events if e.kind == "boundary"] == ["minor", "major"]


def test_function_words_are_not_accented_without_strong_peak() -> None:
    words = (Word("the", 0.0, 0.2), Word("cat", 0.2, 0.6))
    pitch = _segment(0.0, 0.2, 140, 140) + _segment(0.2, 0.6, 125, 100)
    labelled = label_prosody(Transcript(audio=_AUDIO, words=words, pitch=pitch))
    accented = [e for e in labelled.events if e.kind == "accent"]
    assert all(e.start != 0.0 for e in accented)


def test_strong_outlier_becomes_emphasis() -> None:
    words = (Word("I", 0.0, 0.2), Word("didn't", 0.2, 0.5), Word("take", 0.5, 0.8))
    pitch = (
        _segment(0.0, 0.2, 220, 220) + _segment(0.2, 0.5, 115, 110) + _segment(0.5, 0.8, 110, 95)
    )
    labelled = label_prosody(Transcript(audio=_AUDIO, words=words, pitch=pitch))
    assert ProsodicEvent("accent", "emphasis", 0.0, 0.2) in labelled.events


def test_no_pitch_gives_only_boundaries() -> None:
    words = (Word("hello", 0.0, 0.5),)
    labelled = label_prosody(Transcript(audio=_AUDIO, words=words))
    assert [(e.kind, e.label) for e in labelled.events] == [("boundary", "major")]


def test_empty_transcript_and_other_events_kept() -> None:
    other = ProsodicEvent("voice", "creak", 0.0, 0.1)
    stale = ProsodicEvent("tone", "rise", 0.0, 0.1)
    labelled = label_prosody(Transcript(audio=_AUDIO, events=(other, stale)))
    assert labelled.events == (other,)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0, -1, -2, -3, -4, -5], "fall"),
        ([0, 1, 2, 3, 4, 5], "rise"),
        ([0, -2, -4, -2, 0, 1], "fall-rise"),
        ([0, 2, 4, 2, 0, -1], "rise-fall"),
        ([0, 0.2, -0.1, 0.3, 0, 0.1], "level"),
        ([0, 5], "level"),
    ],
)
def test_classify_tone(values: list[float], expected: str) -> None:
    assert classify_tone(values) == expected
