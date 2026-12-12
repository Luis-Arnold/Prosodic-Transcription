"""Tests for speaker-independent pitch curve helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from prosodic_transcription.curve import reference_hz, smooth_pitch, to_semitones, word_curve
from prosodic_transcription.model import PitchPoint, Word


def _hz_from_semitones(semitones: float, reference: float) -> float:
    """Convert semitones relative to ``reference`` back into Hz."""
    return float(reference * (2.0 ** (semitones / 12.0)))


def test_reference_hz_empty_and_all_unvoiced() -> None:
    assert reference_hz([]) is None
    assert reference_hz([PitchPoint(0.0, None), PitchPoint(0.1, None)]) is None


def test_reference_hz_median_ignores_unvoiced_and_returns_python_float() -> None:
    single = reference_hz([PitchPoint(0.0, None), PitchPoint(0.1, 180.0)])
    assert single == 180.0
    assert type(single) is float

    odd_voiced = reference_hz(
        [
            PitchPoint(0.0, None),
            PitchPoint(0.1, 100.0),
            PitchPoint(0.2, 300.0),
            PitchPoint(0.3, None),
            PitchPoint(0.4, 150.0),
        ]
    )
    assert odd_voiced == 150.0
    assert type(odd_voiced) is float

    even_voiced = reference_hz(
        [
            PitchPoint(0.0, 100.0),
            PitchPoint(0.1, 200.0),
            PitchPoint(0.2, 300.0),
            PitchPoint(0.3, 400.0),
        ]
    )
    assert even_voiced == 250.0
    assert type(even_voiced) is float


def test_to_semitones_octaves_reference_and_type() -> None:
    ref = 150.0

    zero = to_semitones(ref, ref)
    assert zero == pytest.approx(0.0, abs=1e-12)
    assert type(zero) is float

    up_octave = to_semitones(2.0 * ref, ref)
    assert up_octave == pytest.approx(12.0, abs=1e-12)
    assert type(up_octave) is float

    down_octave = to_semitones(0.5 * ref, ref)
    assert down_octave == pytest.approx(-12.0, abs=1e-12)
    assert type(down_octave) is float

    fifth = to_semitones(_hz_from_semitones(7.0, ref), ref)
    assert fifth == pytest.approx(7.0, abs=1e-9)
    assert type(fifth) is float

    from_np = to_semitones(np.float64(200.0), np.float64(100.0))
    assert from_np == pytest.approx(12.0, abs=1e-12)
    assert type(from_np) is float


@pytest.mark.parametrize("bad", [0.0, -100.0, -0.001, math.nan, math.inf, -math.inf, False])
def test_to_semitones_invalid_inputs_raise_value_error(bad: float) -> None:
    with pytest.raises(ValueError):
        to_semitones(bad, 150.0)
    with pytest.raises(ValueError):
        to_semitones(150.0, bad)


def test_smooth_pitch_removes_single_octave_outlier() -> None:
    pitch = [
        PitchPoint(0.00, 150.0),
        PitchPoint(0.01, 150.0),
        PitchPoint(0.02, 300.0),  # single octave jump outlier
        PitchPoint(0.03, 150.0),
        PitchPoint(0.04, 150.0),
    ]
    smoothed = smooth_pitch(pitch, window=5)

    assert isinstance(smoothed, tuple)
    assert [p.time for p in smoothed] == [p.time for p in pitch]
    assert [p.hz for p in smoothed] == [150.0, 150.0, 150.0, 150.0, 150.0]
    assert all(type(p.hz) is float for p in smoothed)


def test_smooth_pitch_never_mixes_across_unvoiced_gap() -> None:
    pitch = [
        PitchPoint(0.00, None),
        PitchPoint(0.01, 100.0),
        PitchPoint(0.02, 100.0),
        PitchPoint(0.03, 180.0),
        PitchPoint(0.04, None),
        PitchPoint(0.05, 300.0),
        PitchPoint(0.06, 300.0),
        PitchPoint(0.07, 300.0),
        PitchPoint(0.08, None),
    ]
    smoothed = smooth_pitch(pitch, window=3)

    assert [p.time for p in smoothed] == [p.time for p in pitch]
    assert smoothed[0].hz is None
    assert smoothed[4].hz is None
    assert smoothed[8].hz is None
    # Index 3 only sees run-1 values [100.0, 180.0] -> median 140.0,
    # never the 300.0 across the unvoiced gap (which would give 180.0).
    assert smoothed[1].hz == 100.0
    assert smoothed[2].hz == 100.0
    assert smoothed[3].hz == pytest.approx(140.0)
    assert smoothed[5].hz == 300.0
    assert smoothed[6].hz == 300.0
    assert smoothed[7].hz == 300.0


def test_smooth_pitch_edge_shortening_window_one_and_empty() -> None:
    assert smooth_pitch([]) == ()

    all_unvoiced = [PitchPoint(0.0, None), PitchPoint(0.1, None)]
    assert smooth_pitch(all_unvoiced) == tuple(all_unvoiced)

    # Edge outlier at start of voiced run is removed when window=5 shortens to 3 at index 0.
    edge_outlier = [
        PitchPoint(0.00, 300.0),
        PitchPoint(0.01, 150.0),
        PitchPoint(0.02, 150.0),
        PitchPoint(0.03, 150.0),
    ]
    smoothed = smooth_pitch(edge_outlier, window=5)
    assert [p.hz for p in smoothed] == [150.0, 150.0, 150.0, 150.0]

    # window=1 leaves voiced runs unchanged.
    assert smooth_pitch(edge_outlier, window=1) == tuple(edge_outlier)


@pytest.mark.parametrize("bad_window", [0, -1, -5, 2, 4, 6, False, True])
def test_smooth_pitch_invalid_window_raises_value_error(bad_window: int) -> None:
    pitch = [PitchPoint(0.0, 150.0)]
    with pytest.raises(ValueError):
        smooth_pitch(pitch, window=bad_window)
    with pytest.raises(ValueError):
        smooth_pitch([], window=bad_window)


def test_word_curve_linear_in_semitones_is_exact() -> None:
    ref = 200.0
    word = Word(text="hello", start=1.0, end=2.0)
    # Semitones rise linearly from -4 at t=1.0 to +4 at t=2.0.
    # Include points outside the word that should be ignored.
    sample_times = [0.5, 1.0, 1.2, 1.65, 2.0, 2.5]
    pitch = []
    for t in sample_times:
        if word.start <= t <= word.end:
            st = -4.0 + 8.0 * (t - word.start) / (word.end - word.start)
        else:
            st = 24.0  # outlier outside word boundaries
        pitch.append(PitchPoint(time=t, hz=_hz_from_semitones(st, ref)))

    curve = word_curve(word, pitch, reference=ref)
    expected = (-4.0, -2.0, 0.0, 2.0, 4.0)

    assert isinstance(curve, tuple)
    assert len(curve) == 5
    for actual, exp in zip(curve, expected, strict=True):
        assert type(actual) is float
        assert actual == pytest.approx(exp, abs=1e-9)


def test_word_curve_unvoiced_word_and_single_voiced_point() -> None:
    ref = 150.0
    word = Word(text="shh", start=1.0, end=1.5)

    # Voiced points exist outside the word, none inside.
    unvoiced_pitch = [
        PitchPoint(0.9, 150.0),
        PitchPoint(1.0, None),
        PitchPoint(1.25, None),
        PitchPoint(1.5, None),
        PitchPoint(1.6, 200.0),
    ]
    assert word_curve(word, unvoiced_pitch, reference=ref) == (None, None, None, None, None)

    # Exactly one voiced point inside the word is still fewer than two.
    one_voiced = [
        PitchPoint(0.9, 150.0),
        PitchPoint(1.25, 180.0),
        PitchPoint(1.6, 200.0),
    ]
    assert word_curve(word, one_voiced, reference=ref, points=3) == (None, None, None)


def test_word_curve_unvoiced_edges_and_internal_gap() -> None:
    ref = 100.0
    word = Word(text="cat", start=0.0, end=1.0)
    # Voiced only between 0.25 (0 st) and 0.75 (+6 st), with unvoiced edges and internal gap.
    pitch = [
        PitchPoint(0.00, None),
        PitchPoint(0.10, None),
        PitchPoint(0.25, _hz_from_semitones(0.0, ref)),
        PitchPoint(0.50, None),
        PitchPoint(0.75, _hz_from_semitones(6.0, ref)),
        PitchPoint(0.90, None),
        PitchPoint(1.00, None),
    ]

    curve = word_curve(word, pitch, reference=ref, points=5)
    # Sample times are 0.0, 0.25, 0.5, 0.75, 1.0:
    # t=0.0 clamps to first voiced (0.0); t=0.5 interpolates to 3.0; t=1.0 clamps to last (6.0).
    expected = (0.0, 0.0, 3.0, 6.0, 6.0)
    assert len(curve) == 5
    for actual, exp in zip(curve, expected, strict=True):
        assert type(actual) is float
        assert actual == pytest.approx(exp, abs=1e-9)


def test_word_curve_custom_points_and_exact_edge_inclusion() -> None:
    ref = 120.0
    word = Word(text="go", start=2.0, end=3.0)
    # Exactly two voiced points sitting on word.start and word.end.
    pitch = [
        PitchPoint(2.0, _hz_from_semitones(-3.0, ref)),
        PitchPoint(3.0, _hz_from_semitones(3.0, ref)),
    ]

    curve_two = word_curve(word, pitch, reference=ref, points=2)
    assert len(curve_two) == 2
    assert curve_two[0] == pytest.approx(-3.0, abs=1e-9)
    assert curve_two[1] == pytest.approx(3.0, abs=1e-9)

    curve_three = word_curve(word, pitch, reference=ref, points=3)
    assert len(curve_three) == 3
    assert curve_three[0] == pytest.approx(-3.0, abs=1e-9)
    assert curve_three[1] == pytest.approx(0.0, abs=1e-9)
    assert curve_three[2] == pytest.approx(3.0, abs=1e-9)


@pytest.mark.parametrize("bad_points", [1, 0, -2, False, True])
def test_word_curve_invalid_points_raises_value_error(bad_points: int) -> None:
    word = Word(text="a", start=0.0, end=1.0)
    pitch = [PitchPoint(0.0, 100.0), PitchPoint(1.0, 200.0)]
    with pytest.raises(ValueError):
        word_curve(word, pitch, reference=100.0, points=bad_points)


@pytest.mark.parametrize("bad_ref", [0.0, -100.0, math.nan, math.inf, -math.inf, False])
def test_word_curve_invalid_reference_raises_value_error(bad_ref: float) -> None:
    word = Word(text="a", start=0.0, end=1.0)
    with pytest.raises(ValueError):
        word_curve(word, [], reference=bad_ref)
