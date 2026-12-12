"""Shared data model for prosodic transcripts."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_AUDIO_INFO_ALLOWED = frozenset({"duration", "sample_rate", "source"})
_AUDIO_INFO_REQUIRED = frozenset({"duration", "sample_rate"})

_WORD_ALLOWED = frozenset({"text", "start", "end", "confidence"})
_WORD_REQUIRED = frozenset({"text", "start", "end"})

_PITCH_POINT_ALLOWED = frozenset({"time", "hz"})
_PITCH_POINT_REQUIRED = frozenset({"time", "hz"})

_PAUSE_ALLOWED = frozenset({"start", "end"})
_PAUSE_REQUIRED = frozenset({"start", "end"})

_EVENT_ALLOWED = frozenset({"kind", "label", "start", "end", "confidence"})
_EVENT_REQUIRED = frozenset({"kind", "label", "start", "end"})

_TRANSCRIPT_ALLOWED = frozenset(
    {"version", "language", "audio", "words", "pitch", "pauses", "events"}
)
_TRANSCRIPT_REQUIRED = frozenset({"audio"})


def _validate_time(field: str, value: float) -> float:
    """Validate a non-negative finite timestamp or duration in seconds."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field} must be finite and >= 0, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and >= 0, got {value!r}")
    return float(value)


def _validate_span(start: float, end: float) -> None:
    """Validate that an interval end is not earlier than its start."""
    if end < start:
        raise ValueError(f"end ({end!r}) must be >= start ({start!r})")


def _validate_confidence(value: float | None) -> float | None:
    """Validate an optional confidence score in [0, 1]."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"confidence must be between 0 and 1, got {value!r}")
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {value!r}")
    return float(value)


def _validate_hz(value: float | None) -> float | None:
    """Validate an optional fundamental frequency in Hz (strictly positive)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"hz must be finite and > 0, got {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"hz must be finite and > 0, got {value!r}")
    return float(value)


def _validate_sample_rate(value: int) -> int:
    """Validate a strictly positive integer sample rate in Hz."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"sample_rate must be > 0, got {value!r}")
    return value


def _check_mapping(
    data: Any,
    *,
    allowed: frozenset[str],
    required: frozenset[str],
    context: str,
) -> Mapping[str, Any]:
    """Validate that a deserialized object is a mapping with only known keys."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    unknown = keys - allowed
    if unknown:
        formatted = ", ".join(sorted(repr(k) for k in unknown))
        raise ValueError(f"Unknown key(s) in {context}: {formatted}")
    missing = required - keys
    if missing:
        formatted = ", ".join(sorted(repr(k) for k in missing))
        raise ValueError(f"Missing required key(s) in {context}: {formatted}")
    return data


def _check_sequence(value: Any, *, field: str) -> list[Any] | tuple[Any, ...]:
    """Validate that a deserialized sequence field is a list or tuple."""
    if not isinstance(value, list | tuple):
        raise ValueError(f"{field} must be a list, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class AudioInfo:
    """Metadata describing the source audio recording."""

    duration: float
    sample_rate: int
    source: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "duration", _validate_time("duration", self.duration))
        object.__setattr__(self, "sample_rate", _validate_sample_rate(self.sample_rate))


@dataclass(frozen=True)
class Word:
    """A single recognized word aligned to an audio time span."""

    text: str
    start: float
    end: float
    confidence: float | None = None

    def __post_init__(self) -> None:
        start = _validate_time("start", self.start)
        end = _validate_time("end", self.end)
        _validate_span(start, end)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "confidence", _validate_confidence(self.confidence))


@dataclass(frozen=True)
class PitchPoint:
    """A phonetic pitch sample at a point in time; ``hz=None`` denotes unvoiced."""

    time: float
    hz: float | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "time", _validate_time("time", self.time))
        object.__setattr__(self, "hz", _validate_hz(self.hz))


@dataclass(frozen=True)
class Pause:
    """A silent interval between speech segments."""

    start: float
    end: float

    def __post_init__(self) -> None:
        start = _validate_time("start", self.start)
        end = _validate_time("end", self.end)
        _validate_span(start, end)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    @property
    def duration(self) -> float:
        """Return the length of the pause in seconds."""
        return self.end - self.start


@dataclass(frozen=True)
class ProsodicEvent:
    """A phonological prosodic annotation over a time span."""

    kind: str
    label: str
    start: float
    end: float
    confidence: float | None = None

    def __post_init__(self) -> None:
        start = _validate_time("start", self.start)
        end = _validate_time("end", self.end)
        _validate_span(start, end)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "confidence", _validate_confidence(self.confidence))


@dataclass(frozen=True)
class Transcript:
    """Prosodic transcript combining audio metadata, words, pitch, pauses, and events."""

    audio: AudioInfo
    words: tuple[Word, ...] = ()
    pitch: tuple[PitchPoint, ...] = ()
    pauses: tuple[Pause, ...] = ()
    events: tuple[ProsodicEvent, ...] = ()
    language: str = "en"
    version: str = "0.1-draft"

    def __init__(
        self,
        audio: AudioInfo,
        words: Iterable[Word] = (),
        pitch: Iterable[PitchPoint] = (),
        pauses: Iterable[Pause] = (),
        events: Iterable[ProsodicEvent] = (),
        language: str = "en",
        version: str = "0.1-draft",
    ) -> None:
        object.__setattr__(self, "audio", audio)
        object.__setattr__(self, "words", words)
        object.__setattr__(self, "pitch", pitch)
        object.__setattr__(self, "pauses", pauses)
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "language", language)
        object.__setattr__(self, "version", version)
        self.__post_init__()

    def __post_init__(self) -> None:
        object.__setattr__(self, "words", tuple(self.words))
        object.__setattr__(self, "pitch", tuple(self.pitch))
        object.__setattr__(self, "pauses", tuple(self.pauses))
        object.__setattr__(self, "events", tuple(self.events))

    def to_dict(self) -> dict[str, Any]:
        """Convert this transcript to plain JSON-compatible dictionaries and lists."""
        return {
            "version": self.version,
            "language": self.language,
            "audio": {
                "duration": self.audio.duration,
                "sample_rate": self.audio.sample_rate,
                "source": self.audio.source,
            },
            "words": [
                {
                    "text": word.text,
                    "start": word.start,
                    "end": word.end,
                    "confidence": word.confidence,
                }
                for word in self.words
            ],
            "pitch": [
                {
                    "time": point.time,
                    "hz": point.hz,
                }
                for point in self.pitch
            ],
            "pauses": [
                {
                    "start": pause.start,
                    "end": pause.end,
                }
                for pause in self.pauses
            ],
            "events": [
                {
                    "kind": event.kind,
                    "label": event.label,
                    "start": event.start,
                    "end": event.end,
                    "confidence": event.confidence,
                }
                for event in self.events
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transcript:
        """Construct a validated transcript from a dictionary."""
        top = _check_mapping(
            data,
            allowed=_TRANSCRIPT_ALLOWED,
            required=_TRANSCRIPT_REQUIRED,
            context="Transcript",
        )
        audio_raw = _check_mapping(
            top["audio"],
            allowed=_AUDIO_INFO_ALLOWED,
            required=_AUDIO_INFO_REQUIRED,
            context="AudioInfo",
        )
        audio = AudioInfo(**audio_raw)

        words_raw = _check_sequence(top.get("words", ()), field="words")
        words = tuple(
            Word(
                **_check_mapping(
                    item,
                    allowed=_WORD_ALLOWED,
                    required=_WORD_REQUIRED,
                    context="Word",
                )
            )
            for item in words_raw
        )

        pitch_raw = _check_sequence(top.get("pitch", ()), field="pitch")
        pitch = tuple(
            PitchPoint(
                **_check_mapping(
                    item,
                    allowed=_PITCH_POINT_ALLOWED,
                    required=_PITCH_POINT_REQUIRED,
                    context="PitchPoint",
                )
            )
            for item in pitch_raw
        )

        pauses_raw = _check_sequence(top.get("pauses", ()), field="pauses")
        pauses = tuple(
            Pause(
                **_check_mapping(
                    item,
                    allowed=_PAUSE_ALLOWED,
                    required=_PAUSE_REQUIRED,
                    context="Pause",
                )
            )
            for item in pauses_raw
        )

        events_raw = _check_sequence(top.get("events", ()), field="events")
        events = tuple(
            ProsodicEvent(
                **_check_mapping(
                    item,
                    allowed=_EVENT_ALLOWED,
                    required=_EVENT_REQUIRED,
                    context="ProsodicEvent",
                )
            )
            for item in events_raw
        )

        kwargs: dict[str, Any] = {
            "audio": audio,
            "words": words,
            "pitch": pitch,
            "pauses": pauses,
            "events": events,
        }
        if "language" in top:
            kwargs["language"] = top["language"]
        if "version" in top:
            kwargs["version"] = top["version"]
        return cls(**kwargs)

    def to_json(self, indent: int | None = 2) -> str:
        """Serialize this transcript to a UTF-8 JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> Transcript:
        """Deserialize a validated transcript from a JSON string."""
        data = json.loads(text)
        return cls.from_dict(data)
