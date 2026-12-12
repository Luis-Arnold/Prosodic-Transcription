"""Tests for standalone SVG transcript previews."""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET

import pytest

from prosodic_transcription.model import (
    AudioInfo,
    Pause,
    PitchPoint,
    ProsodicEvent,
    Transcript,
    Word,
)
from prosodic_transcription.preview import SVG_NAMESPACE, to_svg

_NS = {"svg": SVG_NAMESPACE}


def _tag(name: str) -> str:
    return f"{{{SVG_NAMESPACE}}}{name}"


def _find_by_class(root: ET.Element, tag: str, class_name: str) -> list[ET.Element]:
    return [
        el for el in root.iter(_tag(tag)) if class_name in (el.attrib.get("class") or "").split()
    ]


def _parse_points(points_attr: str) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for pair in points_attr.strip().split():
        x_str, y_str = pair.split(",")
        result.append((float(x_str), float(y_str)))
    return result


def _time_axis_bounds(root: ET.Element) -> tuple[float, float, float, float]:
    """Return ``(plot_left, plot_right, plot_top, plot_bottom)`` from the SVG axes."""
    axes = _find_by_class(root, "line", "axis")
    horizontal = [a for a in axes if a.attrib["y1"] == a.attrib["y2"]]
    vertical = [a for a in axes if a.attrib["x1"] == a.attrib["x2"]]
    assert len(horizontal) == 1
    assert len(vertical) == 1
    h = horizontal[0]
    v = vertical[0]
    return (
        float(h.attrib["x1"]),
        float(h.attrib["x2"]),
        float(v.attrib["y1"]),
        float(v.attrib["y2"]),
    )


def _all_x_positions(root: ET.Element) -> list[float]:
    xs: list[float] = []
    for el in root.iter():
        for attr in ("x", "x1", "x2", "cx"):
            if attr in el.attrib:
                xs.append(float(el.attrib[attr]))
        if el.tag == _tag("rect") and "x" in el.attrib and "width" in el.attrib:
            xs.append(float(el.attrib["x"]) + float(el.attrib["width"]))
        if el.tag == _tag("polyline") and "points" in el.attrib:
            xs.extend(x for x, _ in _parse_points(el.attrib["points"]))
    return xs


def _srgb_luminance(hex_color: str) -> float:
    color = hex_color.lstrip("#")
    channels = [int(color[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = _srgb_luminance(fg_hex)
    l2 = _srgb_luminance(bg_hex)
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def test_two_voiced_runs_produce_two_polylines_and_isolated_circle() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=4.0, sample_rate=16000),
        pitch=[
            PitchPoint(time=0.2, hz=120.0),
            PitchPoint(time=0.5, hz=150.0),
            PitchPoint(time=0.8, hz=180.0),
            PitchPoint(time=1.0, hz=None),
            PitchPoint(time=1.5, hz=200.0),
            PitchPoint(time=1.8, hz=240.0),
            PitchPoint(time=2.2, hz=None),
            PitchPoint(time=3.0, hz=160.0),
        ],
    )
    svg = to_svg(transcript)
    root = ET.fromstring(svg)

    polylines = _find_by_class(root, "polyline", "pitch")
    circles = _find_by_class(root, "circle", "pitch")

    assert len(polylines) == 2
    assert len(_parse_points(polylines[0].attrib["points"])) == 3
    assert len(_parse_points(polylines[1].attrib["points"])) == 2
    assert len(circles) == 1
    assert "No pitch found" not in svg


def test_pause_and_word_x_positions_within_half_pixel() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=10.0, sample_rate=16000),
        words=[
            Word(text="hello", start=1.0, end=3.0),
            Word(text="world", start=5.0, end=8.0),
            Word(text="again", start=8.2, end=9.8),
        ],
        pauses=[Pause(start=3.0, end=5.0)],
        pitch=[
            PitchPoint(time=1.2, hz=120.0),
            PitchPoint(time=2.5, hz=180.0),
        ],
        events=[ProsodicEvent(kind="accent", label="H*", start=5.0, end=7.0)],
    )
    svg = to_svg(transcript, width=1000, height=360)
    root = ET.fromstring(svg)

    plot_left, plot_right, plot_top, plot_bottom = _time_axis_bounds(root)
    plot_width = plot_right - plot_left

    def expected_x(t: float) -> float:
        return plot_left + (t / 10.0) * plot_width

    pauses = _find_by_class(root, "rect", "pause")
    assert len(pauses) == 1
    assert abs(float(pauses[0].attrib["x"]) - expected_x(3.0)) <= 0.5
    assert abs(float(pauses[0].attrib["width"]) - (expected_x(5.0) - expected_x(3.0))) <= 0.5

    words = _find_by_class(root, "text", "word")
    assert [w.text for w in words] == ["hello", "world", "again"]
    assert abs(float(words[0].attrib["x"]) - expected_x(2.0)) <= 0.5
    assert abs(float(words[1].attrib["x"]) - expected_x(6.5)) <= 0.5
    assert abs(float(words[2].attrib["x"]) - expected_x(9.0)) <= 0.5

    # Words sit below the curve and alternate across two rows.
    word_ys = [float(w.attrib["y"]) for w in words]
    assert all(y > plot_bottom for y in word_ys)
    assert word_ys[0] != word_ys[1]
    assert word_ys[2] == pytest.approx(word_ys[0])

    # Thin vertical lines mark each word start.
    word_lines = _find_by_class(root, "line", "word-start")
    assert len(word_lines) == 3
    for line, word in zip(word_lines, transcript.words, strict=True):
        assert abs(float(line.attrib["x1"]) - expected_x(word.start)) <= 0.5
        assert line.attrib["x1"] == line.attrib["x2"]

    # Events sit above the curve at their span midpoint with kind:label text.
    events = _find_by_class(root, "text", "event")
    assert len(events) == 1
    assert events[0].text == "accent:H*"
    assert abs(float(events[0].attrib["x"]) - expected_x(6.0)) <= 0.5
    assert float(events[0].attrib["y"]) < plot_top


def test_pauses_are_drawn_behind_pitch_curve() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=4.0, sample_rate=16000),
        pauses=[Pause(start=1.0, end=2.0)],
        pitch=[
            PitchPoint(time=0.5, hz=120.0),
            PitchPoint(time=1.5, hz=180.0),
            PitchPoint(time=2.5, hz=None),
            PitchPoint(time=3.5, hz=150.0),
        ],
    )
    root = ET.fromstring(to_svg(transcript))
    elements = list(root.iter())

    pause_indices = [
        i
        for i, el in enumerate(elements)
        if el.tag == _tag("rect") and el.attrib.get("class") == "pause"
    ]
    pitch_indices = [
        i
        for i, el in enumerate(elements)
        if el.tag in (_tag("polyline"), _tag("circle")) and el.attrib.get("class") == "pitch"
    ]
    assert pause_indices
    assert pitch_indices
    assert max(pause_indices) < min(pitch_indices)


def test_logarithmic_pitch_axis_and_two_semitone_margins() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=3.0, sample_rate=16000),
        pitch=[
            PitchPoint(time=0.5, hz=100.0),
            PitchPoint(time=1.5, hz=200.0),
            PitchPoint(time=2.5, hz=400.0),
        ],
    )
    root = ET.fromstring(to_svg(transcript))
    _, _, plot_top, plot_bottom = _time_axis_bounds(root)
    plot_height = plot_bottom - plot_top

    polylines = _find_by_class(root, "polyline", "pitch")
    assert len(polylines) == 1
    pts = _parse_points(polylines[0].attrib["points"])
    y_100, y_200, y_400 = (pts[0][1], pts[1][1], pts[2][1])

    # Higher Hz is higher on screen (smaller y) and octaves are equally spaced.
    assert y_400 < y_200 < y_100
    assert (y_100 - y_200) == pytest.approx(y_200 - y_400, abs=0.1)

    # Margin is 2 semitones below 100 Hz and 2 semitones above 400 Hz.
    total_semitones = 12.0 * math.log2(400.0 / 100.0) + 4.0  # 24 + 4 = 28 semitones
    expected_margin_px = (2.0 / total_semitones) * plot_height
    assert (plot_bottom - y_100) == pytest.approx(expected_margin_px, abs=0.2)
    assert (y_400 - plot_top) == pytest.approx(expected_margin_px, abs=0.2)

    # Pitch axis has labelled ticks in Hz at minimum, median and maximum.
    tick_texts = [el.text for el in _find_by_class(root, "text", "tick-label")]
    assert "100 Hz" in tick_texts
    assert "200 Hz" in tick_texts
    assert "400 Hz" in tick_texts


@pytest.mark.parametrize(
    ("duration", "expected_labels"),
    [
        (4.0, ["0s", "1s", "2s", "3s", "4s"]),
        (20.0, [f"{s}s" for s in range(0, 21, 1)]),
        (25.0, ["0s", "5s", "10s", "15s", "20s", "25s"]),
        (120.0, [f"{s}s" for s in range(0, 121, 5)]),
        (150.0, ["0s", "30s", "60s", "90s", "120s", "150s"]),
    ],
)
def test_time_tick_intervals(duration: float, expected_labels: list[str]) -> None:
    transcript = Transcript(audio=AudioInfo(duration=duration, sample_rate=16000))
    root = ET.fromstring(to_svg(transcript))

    labels = [
        el.text
        for el in _find_by_class(root, "text", "tick-label")
        if el.text and el.text.endswith("s")
    ]
    assert labels == expected_labels


def test_xml_escaping_and_non_ascii_text() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=4.0, sample_rate=16000, source="R&D <b> café.wav"),
        words=[
            Word(text="R&D", start=0.2, end=0.8),
            Word(text="<b>", start=1.0, end=1.6),
            Word(text="café", start=1.8, end=2.4),
            Word(text="日本語", start=2.6, end=3.5),
        ],
        events=[
            ProsodicEvent(kind="R&D", label="<b>", start=0.2, end=1.6),
            ProsodicEvent(kind="tone", label="naïve", start=2.0, end=3.0),
        ],
    )
    svg = to_svg(transcript)

    assert "R&amp;D" in svg
    assert "&lt;b&gt;" in svg
    assert "<b>" not in svg

    root = ET.fromstring(svg)
    word_texts = [el.text for el in _find_by_class(root, "text", "word")]
    assert word_texts == ["R&D", "<b>", "café", "日本語"]

    event_texts = [el.text for el in _find_by_class(root, "text", "event")]
    assert event_texts == ["R&D:<b>", "tone:naïve"]

    title = root.find("svg:title", _NS)
    assert title is not None and title.text is not None
    assert "R&D <b> café.wav" in title.text


def test_no_voiced_pitch_shows_fallback_text() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=3.0, sample_rate=16000),
        words=[Word(text="whisper", start=0.5, end=1.5)],
        pitch=[
            PitchPoint(time=0.5, hz=None),
            PitchPoint(time=1.0, hz=None),
        ],
    )
    root = ET.fromstring(to_svg(transcript))

    assert _find_by_class(root, "polyline", "pitch") == []
    assert _find_by_class(root, "circle", "pitch") == []
    texts = [el.text for el in root.iter(_tag("text"))]
    assert "No pitch found" in texts
    assert "whisper" in texts


def test_empty_transcript_with_positive_duration() -> None:
    transcript = Transcript(audio=AudioInfo(duration=3.0, sample_rate=16000))
    svg = to_svg(transcript, width=800, height=300)
    root = ET.fromstring(svg)

    assert root.tag == _tag("svg")
    assert root.attrib["width"] == "800"
    assert root.attrib["height"] == "300"
    assert _find_by_class(root, "rect", "pause") == []
    assert _find_by_class(root, "text", "word") == []
    assert _find_by_class(root, "text", "event") == []
    assert _find_by_class(root, "polyline", "pitch") == []
    assert "No pitch found" in [el.text for el in root.iter(_tag("text"))]

    xs = _all_x_positions(root)
    assert xs
    assert all(0.0 <= x <= 800.0 for x in xs)


def test_duration_zero_raises_value_error() -> None:
    transcript = Transcript(audio=AudioInfo(duration=0.0, sample_rate=16000))
    with pytest.raises(ValueError, match="duration"):
        to_svg(transcript)


def test_non_positive_dimensions_raise_value_error() -> None:
    transcript = Transcript(audio=AudioInfo(duration=2.0, sample_rate=16000))
    with pytest.raises(ValueError, match="width"):
        to_svg(transcript, width=0)
    with pytest.raises(ValueError, match="height"):
        to_svg(transcript, height=-10)


def test_every_x_position_lies_within_width() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=5.0, sample_rate=16000),
        words=[
            Word(text="start", start=0.0, end=0.5),
            Word(text="middle", start=2.0, end=3.0),
            Word(text="end", start=4.5, end=5.5),  # exceeds duration slightly
        ],
        pauses=[
            Pause(start=0.5, end=2.0),
            Pause(start=4.8, end=5.4),  # exceeds duration slightly
        ],
        pitch=[
            PitchPoint(time=0.0, hz=110.0),
            PitchPoint(time=2.5, hz=165.0),
            PitchPoint(time=5.2, hz=220.0),  # exceeds duration slightly
            PitchPoint(time=5.3, hz=None),
            PitchPoint(time=5.5, hz=140.0),
        ],
        events=[
            ProsodicEvent(kind="boundary", label="H%", start=4.5, end=5.5),
        ],
    )
    for width in (1000, 320, 120):
        root = ET.fromstring(to_svg(transcript, width=width, height=280))
        xs = _all_x_positions(root)
        assert xs
        assert all(0.0 <= x <= float(width) for x in xs), f"x out of [0, {width}]: {xs}"


def test_accessibility_style_contrast_and_standalone_constraints() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=2.0, sample_rate=16000),
        words=[Word(text="hello", start=0.2, end=0.8)],
        pauses=[Pause(start=1.0, end=1.5)],
        pitch=[PitchPoint(time=0.3, hz=150.0), PitchPoint(time=0.7, hz=180.0)],
        events=[ProsodicEvent(kind="accent", label="H*", start=0.2, end=0.8)],
    )
    svg = to_svg(transcript)
    root = ET.fromstring(svg)

    # Accessible title and desc are present and non-empty.
    title = root.find("svg:title", _NS)
    desc = root.find("svg:desc", _NS)
    assert title is not None and title.text and title.text.strip()
    assert desc is not None and desc.text and desc.text.strip()

    # No scripts or external links.
    assert list(root.iter(_tag("script"))) == []
    for el in root.iter():
        assert "href" not in el.attrib
        assert "{http://www.w3.org/1999/xlink}href" not in el.attrib
        assert "fill" not in el.attrib
        assert "stroke" not in el.attrib

    # Exactly one <style> element with white background and >= 4.5:1 text contrast.
    styles = list(root.iter(_tag("style")))
    assert len(styles) == 1
    css = styles[0].text or ""
    assert ".background { fill: #ffffff; }" in css

    for selector in (".tick-label", ".word", ".event", ".no-pitch"):
        match = re.search(rf"{re.escape(selector)}\s*\{{[^}}]*fill:\s*(#[0-9a-fA-F]{{6}})", css)
        assert match is not None, f"Missing fill color for {selector}"
        ratio = _contrast_ratio(match.group(1), "#ffffff")
        assert ratio >= 4.5, f"Contrast for {selector} ({match.group(1)}) is {ratio:.2f} < 4.5"


def test_single_constant_pitch_point_renders_circle_and_single_hz_tick() -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=2.0, sample_rate=16000),
        pitch=[PitchPoint(time=1.0, hz=180.0)],
    )
    root = ET.fromstring(to_svg(transcript))

    assert _find_by_class(root, "polyline", "pitch") == []
    circles = _find_by_class(root, "circle", "pitch")
    assert len(circles) == 1

    hz_labels = [
        el.text
        for el in _find_by_class(root, "text", "tick-label")
        if el.text and el.text.endswith("Hz")
    ]
    assert hz_labels == ["180 Hz"]
