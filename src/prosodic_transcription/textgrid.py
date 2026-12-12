"""Conversion between :class:`Transcript` objects and Praat long TextGrid files."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import TypeVar

from prosodic_transcription.model import AudioInfo, Pause, ProsodicEvent, Transcript, Word

__all__ = ["from_textgrid", "to_textgrid"]

_T = TypeVar("_T", Word, Pause, ProsodicEvent)
_FLOAT_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_INT_RE = re.compile(r"\d+")
_KNOWN_TIERS = frozenset({"words", "pauses", "events"})


def _escape_praat_string(text: str) -> str:
    """Escape a string for Praat TextGrid format by doubling quotes."""
    return text.replace('"', '""')


def _format_number(value: float) -> str:
    """Format a finite float cleanly for TextGrid output."""
    if value == 0.0:
        return "0"
    return repr(float(value))


def _build_tier_intervals(
    tier_name: str,
    items: Sequence[_T],
    duration: float,
    label_fn: Callable[[_T], str],
) -> list[tuple[float, float, str]]:
    """Validate, sort, and gap-fill items into contiguous intervals covering [0, duration]."""
    sorted_items = sorted(items, key=lambda item: (item.start, item.end))

    for item in sorted_items:
        if item.end <= item.start:
            raise ValueError(f"Zero-length item in tier {tier_name!r}: {item!r}")
        if item.end > duration:
            raise ValueError(
                f"Item in tier {tier_name!r} ends after audio duration ({duration}): {item!r}"
            )

    intervals: list[tuple[float, float, str]] = []
    cursor = 0.0
    prev_item: _T | None = None

    for item in sorted_items:
        if prev_item is not None and item.start < prev_item.end:
            raise ValueError(
                f"Overlapping item in tier {tier_name!r}: {item!r} overlaps {prev_item!r}"
            )
        if item.start > cursor:
            intervals.append((cursor, item.start, ""))
        intervals.append((item.start, item.end, label_fn(item)))
        cursor = item.end
        prev_item = item

    if cursor < duration:
        intervals.append((cursor, duration, ""))

    return intervals


def _render_interval_tier(
    index: int,
    name: str,
    duration: float,
    intervals: Sequence[tuple[float, float, str]],
) -> list[str]:
    """Render one IntervalTier block in Praat long TextGrid format."""
    dur_str = _format_number(duration)
    lines = [
        f"    item [{index}]:",
        '        class = "IntervalTier"',
        f'        name = "{_escape_praat_string(name)}"',
        "        xmin = 0",
        f"        xmax = {dur_str}",
        f"        intervals: size = {len(intervals)}",
    ]
    for iv_index, (xmin, xmax, text) in enumerate(intervals, start=1):
        lines.append(f"        intervals [{iv_index}]:")
        lines.append(f"            xmin = {_format_number(xmin)}")
        lines.append(f"            xmax = {_format_number(xmax)}")
        lines.append(f'            text = "{_escape_praat_string(text)}"')
    return lines


def to_textgrid(transcript: Transcript) -> str:
    """Serialize a transcript to Praat's long ("full text") TextGrid format.

    Produces three interval tiers covering ``[0, transcript.audio.duration]`` in
    order: ``words`` (``Word.text``), ``pauses`` (``"pause"``), and ``events``
    (``"kind:label"``). Gaps are filled with empty intervals and double quotes
    are escaped by doubling them.

    Raises:
        ValueError: If any tier contains overlapping items, zero-length items,
            or items ending after ``transcript.audio.duration``.
    """
    duration = transcript.audio.duration
    tiers = [
        ("words", _build_tier_intervals("words", transcript.words, duration, lambda w: w.text)),
        ("pauses", _build_tier_intervals("pauses", transcript.pauses, duration, lambda _: "pause")),
        (
            "events",
            _build_tier_intervals(
                "events", transcript.events, duration, lambda e: f"{e.kind}:{e.label}"
            ),
        ),
    ]

    lines = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        "xmin = 0",
        f"xmax = {_format_number(duration)}",
        "tiers? <exists>",
        f"size = {len(tiers)}",
        "item []:",
    ]
    for index, (name, intervals) in enumerate(tiers, start=1):
        lines.extend(_render_interval_tier(index, name, duration, intervals))

    return "\n".join(lines) + "\n"


class _TextGridParser:
    """Parser for Praat's long ("full text") TextGrid format."""

    def __init__(self, text: str) -> None:
        if text.startswith("\ufeff"):
            text = text[1:]
        self._text = text
        self._pos = 0
        self._len = len(text)

    def _skip_hspace(self) -> None:
        while self._pos < self._len and self._text[self._pos] in " \t":
            self._pos += 1

    def _skip_whitespace(self) -> None:
        while self._pos < self._len and self._text[self._pos] in " \t\r\n":
            self._pos += 1

    def _peek_snippet(self) -> str:
        end = self._text.find("\n", self._pos)
        if end == -1:
            end = min(self._pos + 60, self._len)
        return self._text[self._pos : end]

    def _expect_literal(self, expected: str) -> None:
        if not self._text.startswith(expected, self._pos):
            raise ValueError(
                f"Expected {expected!r} at position {self._pos}, found {self._peek_snippet()!r}"
            )
        self._pos += len(expected)

    def _expect_eol(self) -> None:
        self._skip_hspace()
        if self._pos >= self._len:
            return
        if self._text[self._pos] == "\r":
            self._pos += 1
            if self._pos < self._len and self._text[self._pos] == "\n":
                self._pos += 1
            return
        if self._text[self._pos] == "\n":
            self._pos += 1
            return
        raise ValueError(
            f"Unexpected trailing content at position {self._pos}: {self._peek_snippet()!r}"
        )

    def _expect_key(self, key: str) -> None:
        self._skip_whitespace()
        self._expect_literal(key)
        self._skip_hspace()
        self._expect_literal("=")
        self._skip_hspace()

    def _read_quoted_string(self) -> str:
        self._skip_hspace()
        if self._pos >= self._len or self._text[self._pos] != '"':
            raise ValueError(
                f"Expected quoted string at position {self._pos}, found {self._peek_snippet()!r}"
            )
        self._pos += 1
        chars: list[str] = []
        while self._pos < self._len:
            ch = self._text[self._pos]
            self._pos += 1
            if ch == '"':
                if self._pos < self._len and self._text[self._pos] == '"':
                    chars.append('"')
                    self._pos += 1
                else:
                    return "".join(chars)
            else:
                chars.append(ch)
        raise ValueError("Unterminated quoted string in TextGrid")

    def _read_token(self) -> str:
        self._skip_hspace()
        start = self._pos
        while self._pos < self._len and self._text[self._pos] not in " \t\r\n":
            self._pos += 1
        token = self._text[start : self._pos]
        if not token:
            raise ValueError(f"Expected value at position {start}")
        return token

    def _read_float_field(self, key: str) -> float:
        self._expect_key(key)
        token = self._read_token()
        if not _FLOAT_RE.fullmatch(token):
            raise ValueError(f"Invalid float for {key!r}: {token!r}")
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float for {key!r}: {token!r}")
        self._expect_eol()
        return value

    def _read_int_field(self, key: str) -> int:
        self._expect_key(key)
        token = self._read_token()
        if not _INT_RE.fullmatch(token):
            raise ValueError(f"Invalid integer for {key!r}: {token!r}")
        self._expect_eol()
        return int(token)

    def _read_string_field(self, key: str) -> str:
        self._expect_key(key)
        value = self._read_quoted_string()
        self._expect_eol()
        return value

    def _expect_indexed_header(self, prefix: str, expected_index: int) -> None:
        self._skip_whitespace()
        self._expect_literal(prefix)
        self._skip_hspace()
        self._expect_literal("[")
        self._skip_hspace()
        index_str = str(expected_index)
        self._expect_literal(index_str)
        self._skip_hspace()
        self._expect_literal("]:")
        self._expect_eol()

    def _parse_interval_tier(
        self, tier_name: str, tier_xmin: float, tier_xmax: float
    ) -> list[tuple[float, float, str]]:
        count = self._read_int_field("intervals: size")
        intervals: list[tuple[float, float, str]] = []
        prev_xmax: float | None = None
        for idx in range(1, count + 1):
            self._expect_indexed_header("intervals", idx)
            iv_xmin = self._read_float_field("xmin")
            iv_xmax = self._read_float_field("xmax")
            text = self._read_string_field("text")
            if iv_xmin < tier_xmin or iv_xmax > tier_xmax:
                raise ValueError(
                    f"Interval [{iv_xmin}, {iv_xmax}] out of bounds for tier {tier_name!r} "
                    f"[{tier_xmin}, {tier_xmax}]"
                )
            if iv_xmax <= iv_xmin:
                raise ValueError(
                    f"Invalid interval bounds [{iv_xmin}, {iv_xmax}] in tier {tier_name!r}"
                )
            if prev_xmax is not None and iv_xmin < prev_xmax:
                raise ValueError(
                    f"Overlapping interval [{iv_xmin}, {iv_xmax}] in tier {tier_name!r}"
                )
            intervals.append((iv_xmin, iv_xmax, text))
            prev_xmax = iv_xmax
        return intervals

    def _skip_text_tier(self, tier_name: str, tier_xmin: float, tier_xmax: float) -> None:
        count = self._read_int_field("points: size")
        prev_time: float | None = None
        for idx in range(1, count + 1):
            self._expect_indexed_header("points", idx)
            self._skip_whitespace()
            if self._text.startswith("number", self._pos):
                time = self._read_float_field("number")
            elif self._text.startswith("time", self._pos):
                time = self._read_float_field("time")
            else:
                raise ValueError(
                    f"Expected 'number' or 'time' in TextTier {tier_name!r} at position {self._pos}"
                )
            self._read_string_field("mark")
            if time < tier_xmin or time > tier_xmax:
                raise ValueError(
                    f"Point time {time} out of bounds for tier {tier_name!r} "
                    f"[{tier_xmin}, {tier_xmax}]"
                )
            if prev_time is not None and time < prev_time:
                raise ValueError(f"Unsorted point time {time} in tier {tier_name!r}")
            prev_time = time

    def parse(self) -> tuple[float, dict[str, list[tuple[float, float, str]]]]:
        """Parse the full TextGrid and return ``(duration, known_tiers)``."""
        file_type = self._read_string_field("File type")
        if file_type != "ooTextFile":
            raise ValueError(f"Expected File type 'ooTextFile', got {file_type!r}")

        object_class = self._read_string_field("Object class")
        if object_class != "TextGrid":
            raise ValueError(f"Expected Object class 'TextGrid', got {object_class!r}")

        grid_xmin = self._read_float_field("xmin")
        grid_xmax = self._read_float_field("xmax")
        if grid_xmin != 0.0:
            raise ValueError(f"TextGrid xmin must be 0, got {grid_xmin!r}")
        if grid_xmax < grid_xmin:
            raise ValueError(f"TextGrid xmax ({grid_xmax!r}) must be >= xmin ({grid_xmin!r})")

        self._skip_whitespace()
        self._expect_literal("tiers?")
        self._skip_hspace()
        self._expect_literal("<exists>")
        self._expect_eol()

        tier_count = self._read_int_field("size")

        self._skip_whitespace()
        if tier_count > 0 or self._pos < self._len:
            self._expect_literal("item")
            self._skip_hspace()
            self._expect_literal("[]:")
            self._expect_eol()

        tiers: dict[str, list[tuple[float, float, str]]] = {}
        for tier_idx in range(1, tier_count + 1):
            self._expect_indexed_header("item", tier_idx)
            tier_class = self._read_string_field("class")
            tier_name = self._read_string_field("name")
            tier_xmin = self._read_float_field("xmin")
            tier_xmax = self._read_float_field("xmax")

            if tier_xmin < grid_xmin or tier_xmax > grid_xmax or tier_xmax < tier_xmin:
                raise ValueError(
                    f"Tier {tier_name!r} bounds [{tier_xmin}, {tier_xmax}] are invalid for "
                    f"TextGrid bounds [{grid_xmin}, {grid_xmax}]"
                )

            if tier_class == "IntervalTier":
                intervals = self._parse_interval_tier(tier_name, tier_xmin, tier_xmax)
                if tier_name in _KNOWN_TIERS:
                    if tier_name in tiers:
                        raise ValueError(f"Duplicate tier {tier_name!r} in TextGrid")
                    tiers[tier_name] = intervals
            elif tier_class == "TextTier":
                if tier_name in _KNOWN_TIERS:
                    raise ValueError(f"Tier {tier_name!r} must be an IntervalTier, got 'TextTier'")
                self._skip_text_tier(tier_name, tier_xmin, tier_xmax)
            else:
                raise ValueError(f"Unsupported tier class {tier_class!r} for tier {tier_name!r}")

        self._skip_whitespace()
        if self._pos < self._len:
            raise ValueError(
                f"Unexpected trailing content at position {self._pos}: {self._peek_snippet()!r}"
            )

        return grid_xmax, tiers


def from_textgrid(text: str, *, sample_rate: int) -> Transcript:
    """Parse a Praat long ("full text") TextGrid string into a :class:`Transcript`.

    Reads the ``words``, ``pauses``, and ``events`` interval tiers, ignores
    empty intervals and unknown tiers, and splits event text at the first ``:``
    into ``(kind, label)``.

    Confidence, pitch, ``source``, and ``language`` are not stored in a
    TextGrid, so they receive the model's defaults (``None`` for confidence and
    ``audio.source``, ``()`` for ``pitch``, and ``"en"`` for ``language``).

    Raises:
        ValueError: If the TextGrid is malformed, an event label lacks ``:``,
            or ``sample_rate`` is invalid.
    """
    if not isinstance(text, str):
        raise ValueError(f"TextGrid input must be a str, got {type(text).__name__}")

    duration, tiers = _TextGridParser(text).parse()
    audio = AudioInfo(duration=duration, sample_rate=sample_rate)

    words = tuple(
        Word(text=label, start=xmin, end=xmax)
        for xmin, xmax, label in tiers.get("words", ())
        if label != ""
    )
    pauses = tuple(
        Pause(start=xmin, end=xmax) for xmin, xmax, label in tiers.get("pauses", ()) if label != ""
    )

    event_list: list[ProsodicEvent] = []
    for xmin, xmax, label in tiers.get("events", ()):
        if label == "":
            continue
        if ":" not in label:
            raise ValueError(
                f"Malformed event interval in tier 'events' [{xmin}, {xmax}]: "
                f"missing ':' in {label!r}"
            )
        kind, event_label = label.split(":", 1)
        event_list.append(ProsodicEvent(kind=kind, label=event_label, start=xmin, end=xmax))

    return Transcript(
        audio=audio,
        words=words,
        pauses=pauses,
        events=event_list,
    )
