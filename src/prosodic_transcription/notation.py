"""Render a transcript as inline prosodic notation (specification v0.1)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from prosodic_transcription.model import Pause, ProsodicEvent, Transcript, Word

__all__ = [
    "ACCENT_LABELS",
    "BOUNDARY_LABELS",
    "TONE_LABELS",
    "pause_symbol",
    "strip_punctuation",
    "to_notation",
]

ACCENT_LABELS: dict[str, tuple[str, str]] = {
    "accent": ("ˈ", "'"),
    "emphasis": ('"', '"'),
}
TONE_LABELS: dict[str, tuple[str, str]] = {
    "fall": ("↘", "\\"),
    "rise": ("↗", "/"),
    "fall-rise": ("↘↗", "\\/"),
    "rise-fall": ("↗↘", "/\\"),
    "level": ("→", "-"),
}
BOUNDARY_LABELS: dict[str, tuple[str, str]] = {
    "minor": ("|", "|"),
    "major": ("‖", "||"),
}

_EDGE_PUNCTUATION = re.compile(r"^[^\w']+|[^\w']+$")

SHORT_PAUSE_MAX = 0.3
MEDIUM_PAUSE_MAX = 0.8


def strip_punctuation(text: str) -> str:
    """Remove punctuation at the edges of a word, keeping inner apostrophes and hyphens."""
    return _EDGE_PUNCTUATION.sub("", text.strip())


def pause_symbol(duration: float, *, timed: bool = False) -> str:
    """Return the notation for a silent pause of ``duration`` seconds."""
    if timed:
        return f"({duration:.1f}s)"
    if duration < SHORT_PAUSE_MAX:
        return "(.)"
    if duration <= MEDIUM_PAUSE_MAX:
        return "(..)"
    return "(...)"


def _check_label(event: ProsodicEvent, table: dict[str, tuple[str, str]]) -> None:
    if event.label not in table:
        allowed = ", ".join(sorted(table))
        raise ValueError(f"Unknown {event.kind} label {event.label!r}; expected one of: {allowed}")


def _word_index_for_span(words: Sequence[Word], start: float, end: float) -> int:
    """Index of the word with the greatest overlap, or the nearest word if none overlaps."""
    best_index = 0
    best_overlap = -1.0
    for index, word in enumerate(words):
        overlap = min(end, word.end) - max(start, word.start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_index = index
    if best_overlap > 0:
        return best_index
    midpoint = (start + end) / 2
    return min(
        range(len(words)),
        key=lambda i: min(abs(midpoint - words[i].start), abs(midpoint - words[i].end)),
    )


def _word_index_before(words: Sequence[Word], time: float) -> int:
    """Index of the last word that starts before ``time`` (the first word if none does)."""
    index = 0
    for i, word in enumerate(words):
        if word.start < time:
            index = i
    return index


def to_notation(
    transcript: Transcript,
    *,
    fallback: bool = False,
    timed_pauses: bool = False,
) -> str:
    """Render ``transcript`` as a single line of specification v0.1 notation.

    Words are taken from ``transcript.words`` in time order. Events of kind ``accent``,
    ``tone`` and ``boundary`` are attached to words as defined in the specification;
    events of other kinds are ignored. Pauses between the first and last word are
    rendered after the word they follow. Punctuation at the edges of words is
    dropped (specification rule 7), since sentence type is carried by the
    notation. With ``fallback=True`` the plain-text
    fallback symbols are used; with ``timed_pauses=True`` pauses show their duration.
    """
    words = sorted(transcript.words, key=lambda w: (w.start, w.end))
    if not words:
        return ""

    column = 1 if fallback else 0
    accents: dict[int, str] = {}
    tones: dict[int, str] = {}
    boundaries: dict[int, str] = {}

    for event in transcript.events:
        if event.kind == "accent":
            _check_label(event, ACCENT_LABELS)
            index = _word_index_for_span(words, event.start, event.end)
            if accents.get(index) != "emphasis":
                accents[index] = event.label
        elif event.kind == "tone":
            _check_label(event, TONE_LABELS)
            tones[_word_index_for_span(words, event.start, event.end)] = event.label
        elif event.kind == "boundary":
            _check_label(event, BOUNDARY_LABELS)
            index = _word_index_before(words, event.end)
            if boundaries.get(index) != "major":
                boundaries[index] = event.label

    pauses_after: dict[int, list[Pause]] = {}
    first_start = words[0].start
    last_end = words[-1].end
    for pause in sorted(transcript.pauses, key=lambda p: p.start):
        if pause.start < first_start or pause.end > last_end:
            continue
        index = _word_index_before(words, (pause.start + pause.end) / 2)
        pauses_after.setdefault(index, []).append(pause)

    tokens: list[str] = []
    for index, word in enumerate(words):
        prefix = ""
        accent = accents.get(index)
        tone = tones.get(index)
        if accent == "emphasis":
            prefix += ACCENT_LABELS["emphasis"][column]
        if tone is not None:
            prefix += TONE_LABELS[tone][column]
        elif accent == "accent":
            prefix += ACCENT_LABELS["accent"][column]
        tokens.append(prefix + strip_punctuation(word.text))

        boundary = boundaries.get(index)
        if boundary is not None:
            tokens.append(BOUNDARY_LABELS[boundary][column])
        for pause in pauses_after.get(index, []):
            tokens.append(pause_symbol(pause.duration, timed=timed_pauses))

    return " ".join(tokens)
