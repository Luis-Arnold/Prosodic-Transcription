"""Export prosodic transcripts to SSML 1.1."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from bisect import bisect_left

from prosodic_transcription.model import Pause, Transcript, Word

SSML_VERSION = "1.1"
SSML_NAMESPACE = "http://www.w3.org/2001/10/synthesis"


def _midpoint(start: float, end: float) -> float:
    """Return the midpoint of a time interval in seconds."""
    return (start + end) / 2.0


def _is_accented(word: Word, accent_midpoints: list[float]) -> bool:
    """Return True when any accent midpoint falls inside ``[word.start, word.end)``."""
    index = bisect_left(accent_midpoints, word.start)
    return index < len(accent_midpoints) and accent_midpoints[index] < word.end


def _append_text(parent: ET.Element, text: str) -> None:
    """Append text to ``parent`` after its last child, or to ``parent.text``."""
    if len(parent) == 0:
        parent.text = (parent.text or "") + text
    else:
        last = parent[-1]
        last.tail = (last.tail or "") + text


def _make_break(pause: Pause) -> ET.Element:
    """Build an SSML ``<break>`` element for ``pause``."""
    milliseconds = round(pause.duration * 1000)
    return ET.Element("break", {"time": f"{milliseconds}ms"})


def _make_emphasis(word: Word) -> ET.Element:
    """Build an SSML ``<emphasis level="moderate">`` element for ``word``."""
    element = ET.Element("emphasis", {"level": "moderate"})
    element.text = word.text
    return element


def to_ssml(transcript: Transcript) -> str:
    """Export a transcript to an SSML 1.1 XML string.

    Words are ordered by start time and separated by single spaces. Pauses are
    emitted as ``<break time="Nms"/>`` elements rounded to whole milliseconds,
    and words containing the midpoint of an ``accent`` event are wrapped in
    ``<emphasis level="moderate">``.

    This export loses information: the pitch curve and all prosodic events
    other than ``kind == "accent"`` (as well as timing and confidence metadata)
    are left out of the SSML output.
    """
    root = ET.Element(
        "speak",
        {
            "version": SSML_VERSION,
            "xmlns": SSML_NAMESPACE,
            "xml:lang": transcript.language,
        },
    )

    words = sorted(transcript.words, key=lambda word: word.start)
    word_starts = [word.start for word in words]

    accent_midpoints = sorted(
        _midpoint(event.start, event.end) for event in transcript.events if event.kind == "accent"
    )

    pauses_before: list[list[Pause]] = [[] for _ in range(len(words) + 1)]
    sorted_pauses = sorted(
        transcript.pauses,
        key=lambda pause: (_midpoint(pause.start, pause.end), pause.start),
    )
    for pause in sorted_pauses:
        slot = bisect_left(word_starts, _midpoint(pause.start, pause.end))
        pauses_before[slot].append(pause)

    items: list[str | ET.Element] = []
    for index, word in enumerate(words):
        for pause in pauses_before[index]:
            items.append(_make_break(pause))
        if _is_accented(word, accent_midpoints):
            items.append(_make_emphasis(word))
        else:
            items.append(word.text)

    for pause in pauses_before[len(words)]:
        items.append(_make_break(pause))

    for index, item in enumerate(items):
        if index > 0:
            _append_text(root, " ")
        if isinstance(item, str):
            _append_text(root, item)
        else:
            root.append(item)

    return ET.tostring(root, encoding="unicode")
