"""Tests for Praat TextGrid serialization and deserialization."""

from __future__ import annotations

from pathlib import Path

import parselmouth
import pytest

from prosodic_transcription.model import (
    AudioInfo,
    Pause,
    PitchPoint,
    ProsodicEvent,
    Transcript,
    Word,
)
from prosodic_transcription.textgrid import from_textgrid, to_textgrid


def _rich_transcript() -> Transcript:
    """Build a transcript with quotes, colons, non-ASCII text, pauses, and events."""
    return Transcript(
        audio=AudioInfo(duration=3.5, sample_rate=16000, source="café_日本語.wav"),
        words=[
            Word(text='he said "café"', start=0.1234567, end=0.75, confidence=0.95),
            Word(text="naïve", start=1.0, end=1.5, confidence=0.8),
            Word(text='"""日本語"""', start=1.5, end=2.3, confidence=1.0),
        ],
        pitch=[
            PitchPoint(time=0.2, hz=180.0),
            PitchPoint(time=1.1, hz=None),
        ],
        pauses=[
            Pause(start=0.75, end=1.0),
            Pause(start=2.3, end=2.9),
        ],
        events=[
            ProsodicEvent(
                kind="accent",
                label='H*:"emphasis":café',
                start=0.1234567,
                end=0.75,
                confidence=0.9,
            ),
            ProsodicEvent(
                kind="boundary",
                label="L-L%",
                start=2.0,
                end=2.3,
                confidence=None,
            ),
        ],
        language="fr",
    )


def test_roundtrip_with_quotes_colons_and_non_ascii() -> None:
    original = _rich_transcript()
    grid_text = to_textgrid(original)

    # Double quotes are escaped by doubling them in Praat format.
    assert 'text = "he said ""café"""' in grid_text
    assert 'text = """""""日本語"""""""' in grid_text
    assert 'text = "accent:H*:""emphasis"":café"' in grid_text

    parsed = from_textgrid(grid_text, sample_rate=16000)

    assert parsed.audio.duration == pytest.approx(original.audio.duration, abs=1e-6)
    assert parsed.audio.sample_rate == 16000
    # Fields not stored in TextGrid receive model defaults.
    assert parsed.audio.source is None
    assert parsed.language == "en"
    assert parsed.pitch == ()

    assert len(parsed.words) == len(original.words)
    for got, exp in zip(parsed.words, original.words, strict=True):
        assert got.text == exp.text
        assert got.start == pytest.approx(exp.start, abs=1e-6)
        assert got.end == pytest.approx(exp.end, abs=1e-6)
        assert got.confidence is None

    assert len(parsed.pauses) == len(original.pauses)
    for got, exp in zip(parsed.pauses, original.pauses, strict=True):
        assert got.start == pytest.approx(exp.start, abs=1e-6)
        assert got.end == pytest.approx(exp.end, abs=1e-6)

    assert len(parsed.events) == len(original.events)
    for got, exp in zip(parsed.events, original.events, strict=True):
        assert got.kind == exp.kind
        assert got.label == exp.label
        assert got.start == pytest.approx(exp.start, abs=1e-6)
        assert got.end == pytest.approx(exp.end, abs=1e-6)
        assert got.confidence is None


def test_parselmouth_reads_utf8_output(tmp_path: Path) -> None:
    transcript = _rich_transcript()
    grid_text = to_textgrid(transcript)

    tg_path = tmp_path / "sample.TextGrid"
    tg_path.write_text(grid_text, encoding="utf-8")

    grid = parselmouth.read(str(tg_path))
    assert parselmouth.praat.call(grid, "Get number of tiers") == 3
    assert parselmouth.praat.call(grid, "Get tier name", 1) == "words"
    assert parselmouth.praat.call(grid, "Get tier name", 2) == "pauses"
    assert parselmouth.praat.call(grid, "Get tier name", 3) == "events"
    assert parselmouth.praat.call(grid, "Get start time") == pytest.approx(0.0, abs=1e-6)
    assert parselmouth.praat.call(grid, "Get end time") == pytest.approx(3.5, abs=1e-6)

    # Verify Praat itself decodes escaped quotes and non-ASCII text cleanly.
    assert parselmouth.praat.call(grid, "Get label of interval", 1, 2) == 'he said "café"'
    assert parselmouth.praat.call(grid, "Get label of interval", 1, 5) == '"""日本語"""'
    assert parselmouth.praat.call(grid, "Get label of interval", 2, 2) == "pause"
    assert (
        parselmouth.praat.call(grid, "Get label of interval", 3, 2) == 'accent:H*:"emphasis":café'
    )


def test_praat_saved_textgrid_reads_back(tmp_path: Path) -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=2.0, sample_rate=16000),
        words=[
            Word(text='say "hi"', start=1e-5, end=0.5),
            Word(text="world", start=1.0, end=2.0),
        ],
        pauses=[Pause(start=0.5, end=1.0)],
        events=[ProsodicEvent(kind="accent", label="H*:peak", start=1e-5, end=0.5)],
    )
    in_path = tmp_path / "in.TextGrid"
    in_path.write_text(to_textgrid(transcript), encoding="utf-8")

    # Let Praat load and re-save in its own canonical long TextGrid format.
    grid = parselmouth.read(str(in_path))
    praat_path = tmp_path / "from_praat.TextGrid"
    parselmouth.praat.call(grid, "Save as text file", str(praat_path))

    parsed = from_textgrid(praat_path.read_text(encoding="utf-8"), sample_rate=16000)
    assert parsed.audio.duration == pytest.approx(2.0, abs=1e-6)
    assert [w.text for w in parsed.words] == ['say "hi"', "world"]
    assert parsed.words[0].start == pytest.approx(1e-5, abs=1e-6)
    assert parsed.words[1].end == pytest.approx(2.0, abs=1e-6)
    assert len(parsed.pauses) == 1
    assert parsed.pauses[0].start == pytest.approx(0.5, abs=1e-6)
    assert parsed.pauses[0].end == pytest.approx(1.0, abs=1e-6)
    assert len(parsed.events) == 1
    assert (parsed.events[0].kind, parsed.events[0].label) == ("accent", "H*:peak")


def test_exact_boundary_coverage_has_no_extra_gaps(tmp_path: Path) -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=1.0, sample_rate=16000),
        words=[Word(text="full", start=0.0, end=1.0)],
    )
    tg_path = tmp_path / "full.TextGrid"
    tg_path.write_text(to_textgrid(transcript), encoding="utf-8")
    grid = parselmouth.read(str(tg_path))

    assert parselmouth.praat.call(grid, "Get number of intervals", 1) == 1
    assert parselmouth.praat.call(grid, "Get label of interval", 1, 1) == "full"


def test_from_textgrid_accepts_crlf_line_endings() -> None:
    transcript = _rich_transcript()
    crlf_text = to_textgrid(transcript).replace("\n", "\r\n")
    parsed = from_textgrid(crlf_text, sample_rate=16000)
    assert [w.text for w in parsed.words] == [w.text for w in transcript.words]
    assert len(parsed.pauses) == len(transcript.pauses)
    assert [(e.kind, e.label) for e in parsed.events] == [
        (e.kind, e.label) for e in transcript.events
    ]


def test_gap_filling_and_sorting(tmp_path: Path) -> None:
    transcript = Transcript(
        audio=AudioInfo(duration=2.0, sample_rate=16000),
        # Intentionally unsorted; b and c touch without a gap.
        words=[
            Word(text="c", start=1.2, end=1.6),
            Word(text="a", start=0.2, end=0.5),
            Word(text="b", start=0.8, end=1.2),
        ],
        pauses=[
            Pause(start=0.5, end=0.8),
        ],
        events=[
            ProsodicEvent(kind="tone", label="H%", start=1.6, end=2.0),
            ProsodicEvent(kind="accent", label="H*", start=0.0, end=0.2),
        ],
    )

    grid_text = to_textgrid(transcript)
    tg_path = tmp_path / "gaps.TextGrid"
    tg_path.write_text(grid_text, encoding="utf-8")
    grid = parselmouth.read(str(tg_path))

    # words tier: [0,0.2] "", [0.2,0.5] "a", [0.5,0.8] "", [0.8,1.2] "b",
    #             [1.2,1.6] "c", [1.6,2.0] "" -> 6 intervals
    assert parselmouth.praat.call(grid, "Get number of intervals", 1) == 6
    expected_words = [
        (0.0, 0.2, ""),
        (0.2, 0.5, "a"),
        (0.5, 0.8, ""),
        (0.8, 1.2, "b"),
        (1.2, 1.6, "c"),
        (1.6, 2.0, ""),
    ]
    for idx, (xmin, xmax, label) in enumerate(expected_words, start=1):
        assert parselmouth.praat.call(grid, "Get start time of interval", 1, idx) == pytest.approx(
            xmin, abs=1e-6
        )
        assert parselmouth.praat.call(grid, "Get end time of interval", 1, idx) == pytest.approx(
            xmax, abs=1e-6
        )
        assert parselmouth.praat.call(grid, "Get label of interval", 1, idx) == label

    # pauses tier: [0,0.5] "", [0.5,0.8] "pause", [0.8,2.0] "" -> 3 intervals
    assert parselmouth.praat.call(grid, "Get number of intervals", 2) == 3

    # events tier: [0,0.2] "accent:H*", [0.2,1.6] "", [1.6,2.0] "tone:H%" -> 3 intervals
    assert parselmouth.praat.call(grid, "Get number of intervals", 3) == 3

    parsed = from_textgrid(grid_text, sample_rate=16000)
    assert [w.text for w in parsed.words] == ["a", "b", "c"]
    assert parsed.pauses == (Pause(start=0.5, end=0.8),)
    assert [(e.kind, e.label) for e in parsed.events] == [("accent", "H*"), ("tone", "H%")]


def test_empty_transcript_positive_duration(tmp_path: Path) -> None:
    transcript = Transcript(audio=AudioInfo(duration=1.5, sample_rate=16000))
    grid_text = to_textgrid(transcript)

    tg_path = tmp_path / "empty.TextGrid"
    tg_path.write_text(grid_text, encoding="utf-8")
    grid = parselmouth.read(str(tg_path))

    assert parselmouth.praat.call(grid, "Get number of tiers") == 3
    for tier_idx in (1, 2, 3):
        assert parselmouth.praat.call(grid, "Get number of intervals", tier_idx) == 1
        assert parselmouth.praat.call(grid, "Get label of interval", tier_idx, 1) == ""

    parsed = from_textgrid(grid_text, sample_rate=16000)
    assert parsed.audio == AudioInfo(duration=1.5, sample_rate=16000)
    assert parsed.words == ()
    assert parsed.pauses == ()
    assert parsed.events == ()


def test_empty_transcript_zero_duration() -> None:
    transcript = Transcript(audio=AudioInfo(duration=0.0, sample_rate=16000))
    grid_text = to_textgrid(transcript)

    parsed = from_textgrid(grid_text, sample_rate=16000)
    assert parsed.audio == AudioInfo(duration=0.0, sample_rate=16000)
    assert parsed.words == ()
    assert parsed.pauses == ()
    assert parsed.events == ()


def test_overlap_raises_naming_tier_and_item() -> None:
    w1 = Word(text="first", start=0.2, end=0.7)
    w2 = Word(text="second", start=0.5, end=1.0)
    with pytest.raises(ValueError) as exc_info:
        to_textgrid(Transcript(audio=AudioInfo(duration=1.5, sample_rate=16000), words=[w2, w1]))
    msg = str(exc_info.value)
    assert "words" in msg
    assert "second" in msg

    p1 = Pause(start=0.1, end=0.6)
    p2 = Pause(start=0.4, end=0.8)
    with pytest.raises(ValueError) as exc_info:
        to_textgrid(Transcript(audio=AudioInfo(duration=1.5, sample_rate=16000), pauses=[p1, p2]))
    msg = str(exc_info.value)
    assert "pauses" in msg
    assert repr(p2) in msg


def test_overlapping_events_go_to_extra_tiers_and_round_trip(tmp_path: Path) -> None:
    e1 = ProsodicEvent(kind="accent", label="accent", start=0.0, end=0.5)
    e2 = ProsodicEvent(kind="tone", label="fall", start=0.0, end=0.5)
    e3 = ProsodicEvent(kind="accent", label="emphasis", start=0.49, end=0.9)
    transcript = Transcript(audio=AudioInfo(duration=1.5, sample_rate=16000), events=[e1, e2, e3])
    grid_text = to_textgrid(transcript)

    tg_path = tmp_path / "lanes.TextGrid"
    tg_path.write_text(grid_text, encoding="utf-8")
    grid = parselmouth.read(str(tg_path))
    names = [
        parselmouth.praat.call(grid, "Get tier name", i)
        for i in range(1, parselmouth.praat.call(grid, "Get number of tiers") + 1)
    ]
    assert names == ["words", "pauses", "events", "events 2", "events 3"]

    parsed = from_textgrid(grid_text, sample_rate=16000)
    assert sorted((e.kind, e.label, e.start) for e in parsed.events) == sorted(
        (e.kind, e.label, e.start) for e in (e1, e2, e3)
    )


def test_zero_length_events_go_to_point_tier(tmp_path: Path) -> None:
    accent = ProsodicEvent(kind="accent", label="accent", start=0.2, end=0.5)
    boundary = ProsodicEvent(kind="boundary", label="major", start=0.5, end=0.5)
    transcript = Transcript(
        audio=AudioInfo(duration=1.0, sample_rate=16000), events=[boundary, accent]
    )
    grid_text = to_textgrid(transcript)

    tg_path = tmp_path / "points.TextGrid"
    tg_path.write_text(grid_text, encoding="utf-8")
    grid = parselmouth.read(str(tg_path))
    assert parselmouth.praat.call(grid, "Get tier name", 4) == "event points"
    assert parselmouth.praat.call(grid, "Get number of points", 4) == 1
    assert parselmouth.praat.call(grid, "Get label of point", 4, 1) == "boundary:major"

    parsed = from_textgrid(grid_text, sample_rate=16000)
    assert [(e.kind, e.label, e.start, e.end) for e in parsed.events] == [
        ("accent", "accent", 0.2, 0.5),
        ("boundary", "major", 0.5, 0.5),
    ]

    late = ProsodicEvent(kind="boundary", label="major", start=1.2, end=1.2)
    with pytest.raises(ValueError, match="event points"):
        to_textgrid(Transcript(audio=AudioInfo(duration=1.0, sample_rate=16000), events=[late]))


def test_zero_length_item_raises_naming_tier_and_item() -> None:
    word = Word(text="instant", start=0.5, end=0.5)
    with pytest.raises(ValueError) as exc_info:
        to_textgrid(Transcript(audio=AudioInfo(duration=1.0, sample_rate=16000), words=[word]))
    msg = str(exc_info.value)
    assert "words" in msg
    assert "instant" in msg

    pause = Pause(start=0.5, end=0.5)
    with pytest.raises(ValueError) as exc_info:
        to_textgrid(Transcript(audio=AudioInfo(duration=1.0, sample_rate=16000), pauses=[pause]))
    msg = str(exc_info.value)
    assert "pauses" in msg
    assert repr(pause) in msg


def test_item_beyond_duration_raises_naming_tier_and_item() -> None:
    word = Word(text="overrun", start=0.8, end=1.2)
    with pytest.raises(ValueError) as exc_info:
        to_textgrid(Transcript(audio=AudioInfo(duration=1.0, sample_rate=16000), words=[word]))
    msg = str(exc_info.value)
    assert "words" in msg
    assert "overrun" in msg

    pause = Pause(start=0.9, end=1.05)
    with pytest.raises(ValueError) as exc_info:
        to_textgrid(Transcript(audio=AudioInfo(duration=1.0, sample_rate=16000), pauses=[pause]))
    msg = str(exc_info.value)
    assert "pauses" in msg
    assert repr(pause) in msg

    event = ProsodicEvent(kind="tone", label="rise", start=0.5, end=1.5)
    with pytest.raises(ValueError) as exc_info:
        to_textgrid(Transcript(audio=AudioInfo(duration=1.0, sample_rate=16000), events=[event]))
    msg = str(exc_info.value)
    assert "events" in msg
    assert "rise" in msg


def test_from_textgrid_ignores_unknown_tiers_and_handles_missing_known_tiers() -> None:
    text = """\
File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 2.0
tiers? <exists> 
size = 3
item []: 
    item [1]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 2.0
        intervals: size = 1
        intervals [1]:
            xmin = 0
            xmax = 2.0
            text = "p h o n e"
    item [2]:
        class = "TextTier"
        name = "tones"
        xmin = 0
        xmax = 2.0
        points: size = 1
        points [1]:
            number = 1.0
            mark = "H*"
    item [3]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 2.0
        intervals: size = 2
        intervals [1]:
            xmin = 0
            xmax = 1.0
            text = "hello"
        intervals [2]:
            xmin = 1.0
            xmax = 2.0
            text = ""
"""
    parsed = from_textgrid(text, sample_rate=22050)
    assert parsed.audio == AudioInfo(duration=2.0, sample_rate=22050)
    assert parsed.words == (Word(text="hello", start=0.0, end=1.0),)
    assert parsed.pauses == ()
    assert parsed.events == ()


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "not a textgrid at all",
        # Short format (out of scope, must fail cleanly)
        'File type = "ooTextFile"\nObject class = "TextGrid"\n\n0\n1\n<exists>\n0\n',
        # Wrong Object class
        'File type = "ooTextFile"\nObject class = "Sound"\n\nxmin = 0\nxmax = 1\n',
        # Non-zero xmin
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0.5\nxmax = 1.0\ntiers? <exists>\nsize = 0\n"
        ),
        # Truncated tier
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n    item [1]:\n"
        ),
        # Unterminated quote
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n"
            "    item [1]:\n"
            '        class = "IntervalTier"\n'
            '        name = "words"\n'
            "        xmin = 0\n"
            "        xmax = 1\n"
            "        intervals: size = 1\n"
            "        intervals [1]:\n"
            "            xmin = 0\n"
            "            xmax = 1\n"
            '            text = "unterminated\n'
        ),
        # Unescaped quote inside text
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n"
            "    item [1]:\n"
            '        class = "IntervalTier"\n'
            '        name = "words"\n'
            "        xmin = 0\n"
            "        xmax = 1\n"
            "        intervals: size = 1\n"
            "        intervals [1]:\n"
            "            xmin = 0\n"
            "            xmax = 1\n"
            '            text = "bad"quote"\n'
        ),
        # Event text missing colon
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n"
            "    item [1]:\n"
            '        class = "IntervalTier"\n'
            '        name = "events"\n'
            "        xmin = 0\n"
            "        xmax = 1\n"
            "        intervals: size = 1\n"
            "        intervals [1]:\n"
            "            xmin = 0\n"
            "            xmax = 1\n"
            '            text = "no_colon"\n'
        ),
        # Overlapping intervals inside TextGrid
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n"
            "    item [1]:\n"
            '        class = "IntervalTier"\n'
            '        name = "words"\n'
            "        xmin = 0\n"
            "        xmax = 1\n"
            "        intervals: size = 2\n"
            "        intervals [1]:\n"
            "            xmin = 0\n"
            "            xmax = 0.6\n"
            '            text = "a"\n'
            "        intervals [2]:\n"
            "            xmin = 0.5\n"
            "            xmax = 1\n"
            '            text = "b"\n'
        ),
        # Extra trailing garbage
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 0\nitem []:\nTRAILING GARBAGE\n"
        ),
        # Known tier with point-tier class
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n"
            "    item [1]:\n"
            '        class = "TextTier"\n'
            '        name = "words"\n'
            "        xmin = 0\n"
            "        xmax = 1\n"
            "        points: size = 0\n"
        ),
        # Duplicate known tier
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 2\nitem []:\n"
            "    item [1]:\n"
            '        class = "IntervalTier"\n'
            '        name = "words"\n'
            "        xmin = 0\n"
            "        xmax = 1\n"
            "        intervals: size = 1\n"
            "        intervals [1]:\n"
            "            xmin = 0\n"
            "            xmax = 1\n"
            '            text = ""\n'
            "    item [2]:\n"
            '        class = "IntervalTier"\n'
            '        name = "words"\n'
            "        xmin = 0\n"
            "        xmax = 1\n"
            "        intervals: size = 1\n"
            "        intervals [1]:\n"
            "            xmin = 0\n"
            "            xmax = 1\n"
            '            text = ""\n'
        ),
        # Wrong interval index
        (
            'File type = "ooTextFile"\nObject class = "TextGrid"\n\n'
            "xmin = 0\nxmax = 1\ntiers? <exists>\nsize = 1\nitem []:\n"
            "    item [1]:\n"
            '        class = "IntervalTier"\n'
            '        name = "words"\n'
            "        xmin = 0\n"
            "        xmax = 1\n"
            "        intervals: size = 1\n"
            "        intervals [2]:\n"
            "            xmin = 0\n"
            "            xmax = 1\n"
            '            text = ""\n'
        ),
    ],
)
def test_from_textgrid_malformed_raises_value_error(bad_text: str) -> None:
    with pytest.raises(ValueError):
        from_textgrid(bad_text, sample_rate=16000)


def test_from_textgrid_invalid_sample_rate() -> None:
    valid = to_textgrid(Transcript(audio=AudioInfo(duration=1.0, sample_rate=16000)))
    with pytest.raises(ValueError, match="sample_rate"):
        from_textgrid(valid, sample_rate=0)
