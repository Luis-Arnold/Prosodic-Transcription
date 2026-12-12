"""Render prosodic transcripts as standalone SVG previews."""

from __future__ import annotations

import math
import numbers
import statistics
import xml.etree.ElementTree as ET
from dataclasses import dataclass

from prosodic_transcription.model import PitchPoint, Transcript

SVG_NAMESPACE = "http://www.w3.org/2000/svg"
_SEMITONE_MARGIN = 2.0
_PITCH_POINT_RADIUS = 2.5

_STYLESHEET = (
    ".background { fill: #ffffff; }\n"
    ".pause { fill: #e5e7eb; }\n"
    ".grid { stroke: #e5e7eb; stroke-width: 1; }\n"
    ".word-start { stroke: #cbd5e1; stroke-width: 1; }\n"
    ".axis { stroke: #4b5563; stroke-width: 1; }\n"
    ".tick { stroke: #4b5563; stroke-width: 1; }\n"
    "polyline.pitch { fill: none; stroke: #0b4f8a; stroke-width: 2; "
    "stroke-linecap: round; stroke-linejoin: round; }\n"
    "circle.pitch { fill: #0b4f8a; stroke: none; }\n"
    "text { font-family: system-ui, -apple-system, sans-serif; }\n"
    ".tick-label { fill: #374151; font-size: 11px; }\n"
    ".word { fill: #1f2937; font-size: 12px; }\n"
    ".event { fill: #7c2d12; font-size: 11px; font-weight: 600; }\n"
    ".no-pitch { fill: #1f2937; font-size: 14px; }"
)


@dataclass(frozen=True)
class _Layout:
    """Pixel geometry for the SVG preview canvas."""

    width: float
    height: float
    plot_left: float
    plot_right: float
    plot_top: float
    plot_bottom: float
    event_y: float
    time_tick_len: float
    time_label_y: float
    word_row_0_y: float
    word_row_1_y: float
    word_line_gap: float
    pitch_tick_len: float
    pitch_label_x: float

    @property
    def plot_width(self) -> float:
        """Width of the plotting region in pixels."""
        return self.plot_right - self.plot_left

    @property
    def plot_height(self) -> float:
        """Height of the plotting region in pixels."""
        return self.plot_bottom - self.plot_top


def _validate_positive(name: str, value: float) -> float:
    """Validate that a numeric dimension or duration is finite and strictly positive."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return numeric


def _compute_layout(width: float, height: float) -> _Layout:
    """Compute responsive margins and band positions inside ``width`` x ``height``."""
    left = min(68.0, width * 0.25)
    right = min(20.0, width * 0.1)
    top = min(42.0, height * 0.18)
    bottom = min(94.0, height * 0.35)

    plot_left = left
    plot_right = width - right
    plot_top = top
    plot_bottom = height - bottom

    time_label_y = plot_bottom + bottom * 0.20
    word_row_0_y = plot_bottom + bottom * 0.49
    word_row_1_y = plot_bottom + bottom * 0.74
    word_line_gap = min(11.0, (word_row_0_y - time_label_y) * 0.45)

    return _Layout(
        width=width,
        height=height,
        plot_left=plot_left,
        plot_right=plot_right,
        plot_top=plot_top,
        plot_bottom=plot_bottom,
        event_y=top * 0.62,
        time_tick_len=min(5.0, bottom * 0.08),
        time_label_y=time_label_y,
        word_row_0_y=word_row_0_y,
        word_row_1_y=word_row_1_y,
        word_line_gap=word_line_gap,
        pitch_tick_len=min(5.0, plot_left * 0.15),
        pitch_label_x=max(0.0, plot_left - min(8.0, plot_left * 0.2)),
    )


def _fmt(value: float) -> str:
    """Format a pixel coordinate to two decimal places without trailing zeros."""
    rounded = round(value, 2)
    if rounded == 0.0:
        rounded = 0.0
    text = f"{rounded:.2f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def _time_to_x(time: float, duration: float, layout: _Layout) -> float:
    """Map a timestamp in seconds to a clamped x pixel coordinate."""
    clamped = min(max(time, 0.0), duration)
    return layout.plot_left + (clamped / duration) * layout.plot_width


def _time_tick_step(duration: float) -> int:
    """Return the horizontal tick interval in seconds for ``duration``."""
    if duration > 120.0:
        return 30
    if duration > 20.0:
        return 5
    return 1


def _time_ticks(duration: float) -> list[int]:
    """Return all labelled time tick values in seconds from 0 up to ``duration``."""
    step = _time_tick_step(duration)
    count = int(math.floor((duration + 1e-9) / step))
    return [i * step for i in range(count + 1)]


def _voiced_runs(points: tuple[PitchPoint, ...]) -> list[list[tuple[float, float]]]:
    """Split time-ordered pitch samples into contiguous ``(time, hz)`` voiced runs."""
    runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for point in sorted(points, key=lambda item: item.time):
        if point.hz is None:
            if current:
                runs.append(current)
                current = []
        else:
            current.append((point.time, point.hz))
    if current:
        runs.append(current)
    return runs


def _format_hz(hz: float) -> str:
    """Format a frequency value in Hz for axis tick labels."""
    if hz < 10.0:
        return f"{hz:.1f} Hz"
    return f"{round(hz)} Hz"


def _pitch_tick_values(voiced_hz: list[float]) -> list[float]:
    """Return deduplicated minimum, median and maximum voiced Hz values."""
    raw = (min(voiced_hz), statistics.median(voiced_hz), max(voiced_hz))
    unique: list[float] = []
    for value in raw:
        if not any(
            math.isclose(value, existing, rel_tol=1e-9, abs_tol=1e-9) for existing in unique
        ):
            unique.append(value)
    return unique


def _build_title_text(transcript: Transcript) -> str:
    """Build concise accessible title text for the SVG."""
    if transcript.audio.source:
        return f"Prosodic transcript preview: {transcript.audio.source}"
    return "Prosodic transcript preview"


def _build_desc_text(transcript: Transcript, voiced_hz: list[float]) -> str:
    """Build a screen-reader description summarizing the transcript contents."""
    duration_text = _fmt(transcript.audio.duration)
    word_count = len(transcript.words)
    pause_count = len(transcript.pauses)
    event_count = len(transcript.events)
    if voiced_hz:
        pitch_summary = f"pitch {_format_hz(min(voiced_hz))} to {_format_hz(max(voiced_hz))}"
    else:
        pitch_summary = "no voiced pitch found"
    return (
        f"Prosodic transcript over {duration_text} s with "
        f"{word_count} words, {pause_count} pauses, {event_count} events, and {pitch_summary}."
    )


def to_svg(transcript: Transcript, *, width: int = 1000, height: int = 360) -> str:
    """Render ``transcript`` as a standalone SVG string.

    Draws a logarithmic pitch contour with 2-semitone vertical margins, shaded
    pauses behind the contour, alternating two-row word labels with start lines
    below the time axis, and ``kind:label`` prosodic events above the contour.
    Raises ``ValueError`` when ``transcript.audio.duration`` (or ``width`` or
    ``height``) is not strictly positive.
    """
    duration = _validate_positive("duration", transcript.audio.duration)
    svg_width = _validate_positive("width", width)
    svg_height = _validate_positive("height", height)
    layout = _compute_layout(svg_width, svg_height)

    runs = _voiced_runs(transcript.pitch)
    voiced_hz = [hz for run in runs for _, hz in run]

    root = ET.Element(
        "svg",
        {
            "xmlns": SVG_NAMESPACE,
            "width": _fmt(svg_width),
            "height": _fmt(svg_height),
            "viewBox": f"0 0 {_fmt(svg_width)} {_fmt(svg_height)}",
            "role": "img",
            "aria-labelledby": "preview-title preview-desc",
        },
    )

    title_el = ET.SubElement(root, "title", {"id": "preview-title"})
    title_el.text = _build_title_text(transcript)

    desc_el = ET.SubElement(root, "desc", {"id": "preview-desc"})
    desc_el.text = _build_desc_text(transcript, voiced_hz)

    style_el = ET.SubElement(root, "style")
    style_el.text = _STYLESHEET

    ET.SubElement(
        root,
        "rect",
        {
            "class": "background",
            "x": "0",
            "y": "0",
            "width": _fmt(svg_width),
            "height": _fmt(svg_height),
        },
    )

    # 1. Pauses sit behind the pitch curve.
    pauses_group = ET.SubElement(root, "g", {"class": "pauses"})
    for pause in sorted(transcript.pauses, key=lambda item: (item.start, item.end)):
        x_start = _time_to_x(pause.start, duration, layout)
        x_end = _time_to_x(pause.end, duration, layout)
        ET.SubElement(
            pauses_group,
            "rect",
            {
                "class": "pause",
                "x": _fmt(x_start),
                "y": _fmt(layout.plot_top),
                "width": _fmt(max(0.0, x_end - x_start)),
                "height": _fmt(layout.plot_height),
            },
        )

    # 2. Thin vertical lines at each word start (drawn behind axes and pitch curve).
    sorted_words = sorted(transcript.words, key=lambda item: (item.start, item.end))
    word_markers_group = ET.SubElement(root, "g", {"class": "word-markers"})
    for index, word in enumerate(sorted_words):
        x_start = _time_to_x(word.start, duration, layout)
        word_y = layout.word_row_0_y if index % 2 == 0 else layout.word_row_1_y
        line_bottom = max(layout.plot_bottom, word_y - layout.word_line_gap)
        ET.SubElement(
            word_markers_group,
            "line",
            {
                "class": "word-start",
                "x1": _fmt(x_start),
                "y1": _fmt(layout.plot_top),
                "x2": _fmt(x_start),
                "y2": _fmt(line_bottom),
            },
        )

    # 3. Axes, grid lines and tick labels.
    axes_group = ET.SubElement(root, "g", {"class": "axes"})
    log_low = 0.0
    log_high = 1.0
    if voiced_hz:
        log_low = math.log2(min(voiced_hz)) - _SEMITONE_MARGIN / 12.0
        log_high = math.log2(max(voiced_hz)) + _SEMITONE_MARGIN / 12.0

        def hz_to_y(hz: float) -> float:
            frac = (math.log2(hz) - log_low) / (log_high - log_low)
            return layout.plot_bottom - frac * layout.plot_height

        for tick_hz in _pitch_tick_values(voiced_hz):
            y_pos = hz_to_y(tick_hz)
            ET.SubElement(
                axes_group,
                "line",
                {
                    "class": "grid",
                    "x1": _fmt(layout.plot_left),
                    "y1": _fmt(y_pos),
                    "x2": _fmt(layout.plot_right),
                    "y2": _fmt(y_pos),
                },
            )
            ET.SubElement(
                axes_group,
                "line",
                {
                    "class": "tick",
                    "x1": _fmt(layout.plot_left - layout.pitch_tick_len),
                    "y1": _fmt(y_pos),
                    "x2": _fmt(layout.plot_left),
                    "y2": _fmt(y_pos),
                },
            )
            tick_text = ET.SubElement(
                axes_group,
                "text",
                {
                    "class": "tick-label",
                    "x": _fmt(layout.pitch_label_x),
                    "y": _fmt(y_pos),
                    "text-anchor": "end",
                    "dominant-baseline": "middle",
                },
            )
            tick_text.text = _format_hz(tick_hz)

    ET.SubElement(
        axes_group,
        "line",
        {
            "class": "axis",
            "x1": _fmt(layout.plot_left),
            "y1": _fmt(layout.plot_top),
            "x2": _fmt(layout.plot_left),
            "y2": _fmt(layout.plot_bottom),
        },
    )
    ET.SubElement(
        axes_group,
        "line",
        {
            "class": "axis",
            "x1": _fmt(layout.plot_left),
            "y1": _fmt(layout.plot_bottom),
            "x2": _fmt(layout.plot_right),
            "y2": _fmt(layout.plot_bottom),
        },
    )

    for tick_sec in _time_ticks(duration):
        x_pos = _time_to_x(float(tick_sec), duration, layout)
        ET.SubElement(
            axes_group,
            "line",
            {
                "class": "tick",
                "x1": _fmt(x_pos),
                "y1": _fmt(layout.plot_bottom),
                "x2": _fmt(x_pos),
                "y2": _fmt(layout.plot_bottom + layout.time_tick_len),
            },
        )
        tick_text = ET.SubElement(
            axes_group,
            "text",
            {
                "class": "tick-label",
                "x": _fmt(x_pos),
                "y": _fmt(layout.time_label_y),
                "text-anchor": "middle",
            },
        )
        tick_text.text = f"{tick_sec}s"

    # 4. Pitch contour (or fallback text when unvoiced).
    pitch_group = ET.SubElement(root, "g", {"class": "pitch-layer"})
    if voiced_hz:
        for run in runs:
            if len(run) == 1:
                point_time, point_hz = run[0]
                ET.SubElement(
                    pitch_group,
                    "circle",
                    {
                        "class": "pitch",
                        "cx": _fmt(_time_to_x(point_time, duration, layout)),
                        "cy": _fmt(hz_to_y(point_hz)),
                        "r": _fmt(_PITCH_POINT_RADIUS),
                    },
                )
            else:
                coords = " ".join(
                    f"{_fmt(_time_to_x(point_time, duration, layout))},{_fmt(hz_to_y(point_hz))}"
                    for point_time, point_hz in run
                )
                ET.SubElement(
                    pitch_group,
                    "polyline",
                    {
                        "class": "pitch",
                        "points": coords,
                    },
                )
    else:
        no_pitch = ET.SubElement(
            pitch_group,
            "text",
            {
                "class": "no-pitch",
                "x": _fmt(layout.plot_left + layout.plot_width / 2.0),
                "y": _fmt(layout.plot_top + layout.plot_height / 2.0),
                "text-anchor": "middle",
                "dominant-baseline": "middle",
            },
        )
        no_pitch.text = "No pitch found"

    # 5. Words below the curve on two alternating rows.
    words_group = ET.SubElement(root, "g", {"class": "words"})
    for index, word in enumerate(sorted_words):
        x_mid = _time_to_x((word.start + word.end) / 2.0, duration, layout)
        word_y = layout.word_row_0_y if index % 2 == 0 else layout.word_row_1_y
        word_el = ET.SubElement(
            words_group,
            "text",
            {
                "class": "word",
                "x": _fmt(x_mid),
                "y": _fmt(word_y),
                "text-anchor": "middle",
            },
        )
        word_el.text = word.text

    # 6. Prosodic events above the curve at the midpoint of their span.
    events_group = ET.SubElement(root, "g", {"class": "events"})
    sorted_events = sorted(
        transcript.events,
        key=lambda item: (item.start, item.end, item.kind, item.label),
    )
    for event in sorted_events:
        x_mid = _time_to_x((event.start + event.end) / 2.0, duration, layout)
        event_el = ET.SubElement(
            events_group,
            "text",
            {
                "class": "event",
                "x": _fmt(x_mid),
                "y": _fmt(layout.event_y),
                "text-anchor": "middle",
            },
        )
        event_el.text = f"{event.kind}:{event.label}"

    return ET.tostring(root, encoding="unicode")
