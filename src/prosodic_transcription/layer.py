"""A prosody layer aligned to ordinary text, one row per property.

The words stay as ordinary text. Stress, pitch height, pitch movement, length,
loudness and pauses are written beside each word, together with the measurements
they were derived from. Pitch, loudness and length are relative to a
:class:`SpeakerReference`; without one, the recording itself is the reference,
which hides how the whole recording differs from the speaker's usual voice.

The category limits are fixed, hand-chosen values. They are not fitted to data.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from prosodic_transcription.features import word_features
from prosodic_transcription.labeller import classify_tone, label_prosody
from prosodic_transcription.model import Transcript
from prosodic_transcription.notation import TONE_LABELS, strip_punctuation

__all__ = ["ProsodyLayer", "SpeakerReference", "WordProsody", "build_layer", "count_syllables"]

HEIGHTS = ("very low", "low", "mid", "high", "very high")
LOUDNESS = ("very soft", "soft", "normal", "loud", "very loud")
LENGTHS = ("short", "normal", "long")
STRESS = ("none", "accent", "emphasis")

_HEIGHT_LIMITS = (-4.0, -1.5, 1.5, 4.0)  # semitones from the reference pitch
_LOUDNESS_LIMITS = (-9.0, -3.0, 3.0, 9.0)  # decibels from the reference level
_LENGTH_LIMITS = (0.75, 1.33)  # ratio to the reference syllable duration
_MIN_PAUSE = 0.15  # seconds

_HEIGHT_SYMBOLS = dict(zip(HEIGHTS, ("__", "_", "-", "^", "^^"), strict=True))
_LOUDNESS_SYMBOLS = dict(zip(LOUDNESS, ("pp", "p", "-", "f", "ff"), strict=True))
_LENGTH_SYMBOLS = dict(zip(LENGTHS, ("<", "-", ">"), strict=True))
_STRESS_SYMBOLS = dict(zip(STRESS, ("-", "ˈ", "ˈˈ"), strict=True))


@dataclass(frozen=True)
class SpeakerReference:
    """A speaker's usual pitch, level and syllable duration."""

    pitch_hz: float
    level_db: float
    syllable_seconds: float

    @classmethod
    def average(cls, references: Iterable[SpeakerReference]) -> SpeakerReference:
        """Return the median of references taken from several recordings of one speaker."""
        items = list(references)
        if not items:
            raise ValueError("at least one reference is needed")
        return cls(
            pitch_hz=float(np.median([r.pitch_hz for r in items])),
            level_db=float(np.median([r.level_db for r in items])),
            syllable_seconds=float(np.median([r.syllable_seconds for r in items])),
        )

    @classmethod
    def measure(cls, transcript: Transcript, samples: ArrayLike) -> SpeakerReference | None:
        """Measure a reference from one recording, or ``None`` without words or voiced pitch."""
        words = transcript.words
        if not words:
            return None
        rate = transcript.audio.sample_rate
        signal = np.asarray(samples, dtype=np.float64)
        voiced = [
            p.hz
            for p in transcript.pitch
            if p.hz is not None and any(w.start <= p.time <= w.end for w in words)
        ]
        spoken = np.concatenate([signal[int(w.start * rate) : int(w.end * rate)] for w in words])
        level = _level_db(spoken)
        if not voiced or level is None:
            return None
        syllables = sum(count_syllables(w.text) for w in words)
        return cls(
            pitch_hz=float(np.median(voiced)),
            level_db=level,
            syllable_seconds=sum(w.end - w.start for w in words) / syllables,
        )


@dataclass(frozen=True)
class WordProsody:
    """One word with its prosodic categories and the measurements behind them.

    ``height``, ``movement`` and ``loudness`` are ``None`` where they cannot be measured.
    """

    text: str
    start: float
    end: float
    stress: str
    height: str | None
    movement: str | None
    length: str
    loudness: str | None
    pause_after: float
    pitch_st: float | None
    pitch_range_st: float | None
    level_db: float | None
    length_ratio: float


@dataclass(frozen=True)
class ProsodyLayer:
    """The text of a recording with the prosody of each word."""

    words: tuple[WordProsody, ...]
    reference: SpeakerReference

    @property
    def text(self) -> str:
        """The plain text, unchanged by the prosody layer."""
        return " ".join(word.text for word in self.words)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary with categories and raw measurements."""
        return {"text": self.text, **asdict(self)}

    def to_table(self) -> str:
        """Render aligned rows: the words, then one row of symbols per property."""
        rows = [
            ("text", [w.text for w in self.words]),
            ("stress", [_STRESS_SYMBOLS[w.stress] for w in self.words]),
            ("height", [_symbol(_HEIGHT_SYMBOLS, w.height) for w in self.words]),
            ("movement", [TONE_LABELS[w.movement][0] if w.movement else "?" for w in self.words]),
            ("length", [_LENGTH_SYMBOLS[w.length] for w in self.words]),
            ("loudness", [_symbol(_LOUDNESS_SYMBOLS, w.loudness) for w in self.words]),
            ("pause", [f"{w.pause_after:.1f}s" if w.pause_after else "-" for w in self.words]),
        ]
        widths = [max(len(cells[i]) for _, cells in rows) for i in range(len(self.words))]
        lines = [
            f"{name:<10}" + "  ".join(c.ljust(n) for c, n in zip(cells, widths, strict=True))
            for name, cells in rows
        ]
        return "\n".join(line.rstrip() for line in lines)


def count_syllables(word: str) -> int:
    """Estimate the syllables of an English word from its spelling (at least one)."""
    text = re.sub(r"[^a-z]", "", word.lower())
    groups = len(re.findall(r"[aeiouy]+", text))
    if text.endswith("e") and not text.endswith("le") and groups > 1:
        groups -= 1
    if re.search(r"[^aeioutd]ed$", text) and groups > 1:
        groups -= 1
    return max(1, groups)


def _symbol(table: dict[str, str], label: str | None) -> str:
    return "?" if label is None else table[label]


def _level_db(segment: np.ndarray) -> float | None:
    if segment.size == 0:
        return None
    power = float(np.mean(np.square(segment)))
    return 10.0 * math.log10(power) if power > 0.0 else None


def _category(value: float | None, limits: Sequence[float], labels: Sequence[str]) -> str | None:
    return None if value is None else labels[bisect_right(limits, value)]


def build_layer(
    transcript: Transcript,
    samples: ArrayLike,
    *,
    reference: SpeakerReference | None = None,
) -> ProsodyLayer | None:
    """Build the prosody layer for ``transcript``, or ``None`` if nothing can be measured.

    ``samples`` is the mono audio the transcript was made from. Pass ``reference``
    to describe the recording relative to the speaker's usual voice.
    """
    ref = reference or SpeakerReference.measure(transcript, samples)
    if ref is None:
        return None
    rate = transcript.audio.sample_rate
    signal = np.asarray(samples, dtype=np.float64)
    labelled = label_prosody(transcript)
    stress = {e.start: e.label for e in labelled.events if e.kind == "accent"}
    features = word_features(labelled.words, labelled.pitch, signal, rate)

    result: list[WordProsody] = []
    for index, (word, feature) in enumerate(zip(labelled.words, features, strict=True)):
        semitones = [
            12.0 * math.log2(p.hz / ref.pitch_hz)
            for p in labelled.pitch
            if p.hz is not None and word.start <= p.time <= word.end
        ]
        height = float(np.median(semitones)) if semitones else None
        spread = (
            float(np.percentile(semitones, 95) - np.percentile(semitones, 5)) if semitones else None
        )
        level = _level_db(signal[int(word.start * rate) : int(word.end * rate)])
        relative_level = None if level is None else level - ref.level_db
        ratio = feature.duration / (count_syllables(word.text) * ref.syllable_seconds)
        is_last = index == len(features) - 1
        pause = 0.0 if is_last or feature.pause_after < _MIN_PAUSE else feature.pause_after
        result.append(
            WordProsody(
                text=strip_punctuation(word.text) or word.text,
                start=word.start,
                end=word.end,
                stress=stress.get(word.start, "none"),
                height=_category(height, _HEIGHT_LIMITS, HEIGHTS),
                movement=classify_tone(semitones) if len(semitones) >= 3 else None,
                length=LENGTHS[bisect_right(_LENGTH_LIMITS, ratio)],
                loudness=_category(relative_level, _LOUDNESS_LIMITS, LOUDNESS),
                pause_after=pause,
                pitch_st=height,
                pitch_range_st=spread,
                level_db=relative_level,
                length_ratio=ratio,
            )
        )
    return ProsodyLayer(words=tuple(result), reference=ref)
