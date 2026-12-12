"""Tests for prosodic_transcription data model and serialization."""

from __future__ import annotations

import dataclasses
import math

import pytest

import prosodic_transcription
from prosodic_transcription import (
    AudioInfo,
    Pause,
    PitchPoint,
    ProsodicEvent,
    Transcript,
    Word,
)


def _sample_transcript() -> Transcript:
    """Build a full transcript exercising every model class and non-ASCII text."""
    return Transcript(
        audio=AudioInfo(duration=3.25, sample_rate=16000, source="café_日本語.wav"),
        words=[
            Word(text="café", start=0.1, end=0.65, confidence=0.98),
            Word(text="naïve", start=0.9, end=1.4, confidence=None),
            Word(text="こんにちは", start=1.8, end=2.6, confidence=1.0),
        ],
        pitch=[
            PitchPoint(time=0.0, hz=None),
            PitchPoint(time=0.25, hz=182.5),
            PitchPoint(time=1.0, hz=210.0),
        ],
        pauses=[
            Pause(start=0.65, end=0.9),
            Pause(start=1.4, end=1.8),
        ],
        events=[
            ProsodicEvent(kind="accent", label="emphasis", start=0.1, end=0.65, confidence=0.85),
            ProsodicEvent(kind="boundary", label="final", start=2.4, end=2.6, confidence=None),
        ],
        language="fr",
        version="0.1-draft",
    )


def test_package_exports() -> None:
    assert prosodic_transcription.__version__ == "0.1.0.dev0"
    for cls in (AudioInfo, Word, PitchPoint, Pause, ProsodicEvent, Transcript):
        assert hasattr(prosodic_transcription, cls.__name__)


def test_frozen_dataclasses() -> None:
    audio = AudioInfo(duration=1.0, sample_rate=16000)
    word = Word(text="hello", start=0.0, end=0.5)
    pitch = PitchPoint(time=0.1, hz=150.0)
    pause = Pause(start=0.5, end=0.8)
    event = ProsodicEvent(kind="tone", label="rise", start=0.0, end=0.5)
    transcript = Transcript(audio=audio)

    with pytest.raises(dataclasses.FrozenInstanceError):
        audio.duration = 2.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        word.text = "world"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        pitch.hz = None  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        pause.end = 1.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        event.label = "fall"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        transcript.language = "de"  # type: ignore[misc]


def test_transcript_defaults_and_iterable_coercion() -> None:
    audio = AudioInfo(duration=2.0, sample_rate=16000)
    minimal = Transcript(audio=audio)
    assert minimal.words == ()
    assert minimal.pitch == ()
    assert minimal.pauses == ()
    assert minimal.events == ()
    assert minimal.language == "en"
    assert minimal.version == "0.1-draft"

    from_generators = Transcript(
        audio=audio,
        words=(Word(text="hi", start=0.0, end=0.4) for _ in range(1)),
        pitch=(PitchPoint(time=0.1, hz=140.0) for _ in range(1)),
        pauses=(Pause(start=0.4, end=0.6) for _ in range(1)),
        events=(ProsodicEvent(kind="k", label="l", start=0.0, end=0.4) for _ in range(1)),
    )
    assert isinstance(from_generators.words, tuple)
    assert isinstance(from_generators.pitch, tuple)
    assert isinstance(from_generators.pauses, tuple)
    assert isinstance(from_generators.events, tuple)
    assert len(from_generators.words) == 1
    assert len(from_generators.pitch) == 1
    assert len(from_generators.pauses) == 1
    assert len(from_generators.events) == 1


def test_pause_duration_property() -> None:
    pause = Pause(start=0.5, end=1.25)
    assert pause.duration == pytest.approx(0.75)
    assert Pause(start=1.0, end=1.0).duration == 0.0

    with pytest.raises(AttributeError):
        pause.duration = 1.0  # type: ignore[misc]


def test_json_roundtrip_all_classes_and_non_ascii() -> None:
    transcript = _sample_transcript()
    encoded = transcript.to_json()

    # Non-ASCII characters are kept unescaped (ensure_ascii=False).
    assert "café" in encoded
    assert "こんにちは" in encoded
    assert "café_日本語.wav" in encoded

    assert Transcript.from_json(encoded) == transcript
    assert Transcript.from_json(transcript.to_json(indent=None)) == transcript


def test_to_dict_key_order_keeps_none_and_omits_pause_duration() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=1.5, sample_rate=16000, source=None),
        words=[Word(text="hello", start=0.0, end=0.5, confidence=None)],
        pitch=[PitchPoint(time=0.0, hz=None)],
        pauses=[Pause(start=0.5, end=0.8)],
        events=[ProsodicEvent(kind="k", label="l", start=0.0, end=0.5, confidence=None)],
    )
    data = transcript.to_dict()

    assert list(data.keys()) == [
        "version",
        "language",
        "audio",
        "words",
        "pitch",
        "pauses",
        "events",
    ]
    assert list(data["audio"].keys()) == ["duration", "sample_rate", "source"]
    assert data["audio"]["source"] is None

    assert list(data["words"][0].keys()) == ["text", "start", "end", "confidence"]
    assert data["words"][0]["confidence"] is None

    assert list(data["pitch"][0].keys()) == ["time", "hz"]
    assert data["pitch"][0]["hz"] is None

    assert list(data["pauses"][0].keys()) == ["start", "end"]
    assert "duration" not in data["pauses"][0]

    assert list(data["events"][0].keys()) == ["kind", "label", "start", "end", "confidence"]
    assert data["events"][0]["confidence"] is None

    assert Transcript.from_dict(data) == transcript


@pytest.mark.parametrize("bad_duration", [-0.1, float("nan"), float("inf"), float("-inf")])
def test_validation_audio_duration(bad_duration: float) -> None:
    with pytest.raises(ValueError) as exc_info:
        AudioInfo(duration=bad_duration, sample_rate=16000)
    message = str(exc_info.value)
    assert "duration" in message
    assert repr(bad_duration) in message


@pytest.mark.parametrize("bad_rate", [0, -16000, False])
def test_validation_sample_rate(bad_rate: int) -> None:
    with pytest.raises(ValueError) as exc_info:
        AudioInfo(duration=1.0, sample_rate=bad_rate)
    message = str(exc_info.value)
    assert "sample_rate" in message
    assert repr(bad_rate) in message


@pytest.mark.parametrize("bad_time", [-0.01, float("nan"), float("inf"), float("-inf")])
def test_validation_non_negative_finite_times(bad_time: float) -> None:
    cases = [
        ("start", lambda: Word(text="a", start=bad_time, end=1.0)),
        ("end", lambda: Word(text="a", start=0.0, end=bad_time)),
        ("time", lambda: PitchPoint(time=bad_time, hz=100.0)),
        ("start", lambda: Pause(start=bad_time, end=1.0)),
        ("end", lambda: Pause(start=0.0, end=bad_time)),
        ("start", lambda: ProsodicEvent(kind="k", label="l", start=bad_time, end=1.0)),
        ("end", lambda: ProsodicEvent(kind="k", label="l", start=0.0, end=bad_time)),
    ]
    for field_name, factory in cases:
        with pytest.raises(ValueError) as exc_info:
            factory()
        message = str(exc_info.value)
        assert field_name in message
        assert repr(bad_time) in message


def test_validation_end_before_start() -> None:
    cases = [
        lambda: Word(text="a", start=1.5, end=1.0),
        lambda: Pause(start=2.0, end=1.5),
        lambda: ProsodicEvent(kind="k", label="l", start=0.8, end=0.4),
    ]
    for factory in cases:
        with pytest.raises(ValueError) as exc_info:
            factory()
        message = str(exc_info.value)
        assert "end" in message
        assert "start" in message


@pytest.mark.parametrize("bad_confidence", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_validation_confidence(bad_confidence: float) -> None:
    for factory in (
        lambda: Word(text="a", start=0.0, end=0.5, confidence=bad_confidence),
        lambda: ProsodicEvent(kind="k", label="l", start=0.0, end=0.5, confidence=bad_confidence),
    ):
        with pytest.raises(ValueError) as exc_info:
            factory()
        message = str(exc_info.value)
        assert "confidence" in message
        assert repr(bad_confidence) in message


def test_validation_confidence_boundaries() -> None:
    assert Word(text="a", start=0.0, end=0.5, confidence=0.0).confidence == 0.0
    assert Word(text="a", start=0.0, end=0.5, confidence=1.0).confidence == 1.0
    assert ProsodicEvent(kind="k", label="l", start=0.0, end=0.5, confidence=0.0).confidence == 0.0
    assert ProsodicEvent(kind="k", label="l", start=0.0, end=0.5, confidence=1.0).confidence == 1.0


@pytest.mark.parametrize("bad_hz", [0.0, -50.0, math.nan, math.inf, -math.inf])
def test_validation_pitch_hz(bad_hz: float) -> None:
    with pytest.raises(ValueError) as exc_info:
        PitchPoint(time=0.1, hz=bad_hz)
    message = str(exc_info.value)
    assert "hz" in message
    assert repr(bad_hz) in message


def test_from_dict_unknown_keys_raise_value_error() -> None:
    base = _sample_transcript().to_dict()

    with pytest.raises(ValueError, match="extra_top"):
        Transcript.from_dict({**base, "extra_top": 1})

    bad_audio = {**base, "audio": {**base["audio"], "channels": 1}}
    with pytest.raises(ValueError, match="channels"):
        Transcript.from_dict(bad_audio)

    bad_word = {**base, "words": [{**base["words"][0], "speaker": "A"}]}
    with pytest.raises(ValueError, match="speaker"):
        Transcript.from_dict(bad_word)

    bad_pitch = {**base, "pitch": [{**base["pitch"][0], "voiced": False}]}
    with pytest.raises(ValueError, match="voiced"):
        Transcript.from_dict(bad_pitch)

    bad_pause = {**base, "pauses": [{**base["pauses"][0], "duration": 0.25}]}
    with pytest.raises(ValueError, match="duration"):
        Transcript.from_dict(bad_pause)

    bad_event = {**base, "events": [{**base["events"][0], "tier": 1}]}
    with pytest.raises(ValueError, match="tier"):
        Transcript.from_dict(bad_event)
