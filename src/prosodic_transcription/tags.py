"""Export prosodic transcripts to ElevenLabs v3-style tagged text."""

from __future__ import annotations

import math
from bisect import bisect_left

from prosodic_transcription.model import Pause, Transcript, Word

__all__ = ["to_tagged_text"]

_SHORT_PAUSE_TAG = "[short pause]"
_PAUSE_TAG = "[pause]"
_LONG_PAUSE_TAG = "[long pause]"


def _midpoint(start: float, end: float) -> float:
    """Return the midpoint of a time interval in seconds."""
    return (start + end) / 2.0


def _is_accented(word: Word, accent_midpoints: list[float]) -> bool:
    """Return True when any accent midpoint falls inside ``[word.start, word.end)``."""
    index = bisect_left(accent_midpoints, word.start)
    return index < len(accent_midpoints) and accent_midpoints[index] < word.end


def _sanitize_word(text: str) -> str:
    """Replace square brackets with parentheses so word text cannot be read as a tag."""
    return text.replace("[", "(").replace("]", ")")


def _pause_tag(duration: float, short_below: float, long_from: float) -> str:
    """Map a pause duration in seconds to an ElevenLabs v3 pause tag."""
    if duration < short_below:
        return _SHORT_PAUSE_TAG
    if duration >= long_from:
        return _LONG_PAUSE_TAG
    return _PAUSE_TAG


def to_tagged_text(
    transcript: Transcript,
    *,
    short_below: float = 0.5,
    long_from: float = 1.2,
) -> str:
    """Export a transcript as text with ElevenLabs v3-style expressive tags.

    Words appear in order of start time separated by single spaces, with square
    brackets replaced by round parentheses so word text cannot be read as a
    tag. Internal pauses are inserted before the first word starting at or
    after the pause midpoint using ``[short pause]`` (``< short_below``),
    ``[pause]``, or ``[long pause]`` (``>= long_from``); pauses before the
    first word or after the last word are omitted as recording margins. Words
    containing the midpoint of an ``accent`` event (start included, end
    excluded) are written in capitals via :meth:`str.upper`.

    This export is lossy: the pitch curve and all other prosodic events (as
    well as timing and confidence metadata) are lost. The ``short_below`` and
    ``long_from`` limits are our own defaults, not values specified by
    ElevenLabs, and capitals only suggest emphasis rather than guaranteeing it.

    Raises:
        ValueError: If ``short_below <= 0`` or ``long_from < short_below`` (or
            either limit is non-finite).
    """
    if isinstance(short_below, bool) or not math.isfinite(short_below) or short_below <= 0:
        raise ValueError(f"short_below must be finite and > 0, got {short_below!r}")
    if isinstance(long_from, bool) or not math.isfinite(long_from) or long_from < short_below:
        raise ValueError(
            f"long_from must be finite and >= short_below ({short_below!r}), got {long_from!r}"
        )

    words = sorted(transcript.words, key=lambda word: word.start)
    if not words:
        return ""

    word_starts = [word.start for word in words]
    accent_midpoints = sorted(
        _midpoint(event.start, event.end) for event in transcript.events if event.kind == "accent"
    )

    pauses_before: list[list[Pause]] = [[] for _ in range(len(words))]
    sorted_pauses = sorted(
        transcript.pauses,
        key=lambda pause: (_midpoint(pause.start, pause.end), pause.start),
    )
    for pause in sorted_pauses:
        slot = bisect_left(word_starts, _midpoint(pause.start, pause.end))
        if 0 < slot < len(words):
            pauses_before[slot].append(pause)

    tokens: list[str] = []
    for index, word in enumerate(words):
        for pause in pauses_before[index]:
            tokens.append(_pause_tag(pause.duration, short_below, long_from))
        text = _sanitize_word(word.text)
        if _is_accented(word, accent_midpoints):
            text = text.upper()
        tokens.append(text)

    return " ".join(tokens)
