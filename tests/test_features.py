"""Tests for per-word acoustic feature extraction."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from prosodic_transcription.features import WordFeatures, word_features
from prosodic_transcription.model import PitchPoint, Word

pytestmark = pytest.mark.filterwarnings("error")


def _assert_plain_python_types(feat: WordFeatures) -> None:
    """Assert that every non-None numeric field is a plain Python float."""
    for field in dataclasses.fields(WordFeatures):
        value = getattr(feat, field.name)
        if value is not None:
            assert type(value) is float, f"{field.name} has type {type(value)}, expected float"


def test_hand_made_three_word_example() -> None:
    sample_rate = 1000
    samples = np.zeros(3000, dtype=np.float64)
    samples[200:700] = 0.5
    samples[1000:1500] = 1.0
    samples[2000:2500] = 0.25

    words = [
        Word(text="one", start=0.2, end=0.7),
        Word(text="two", start=1.0, end=1.5),
        Word(text="three", start=2.0, end=2.5),
    ]
    pitch = [
        PitchPoint(time=0.1, hz=300.0),  # outside all words
        PitchPoint(time=0.2, hz=100.0),  # word 0 boundary start
        PitchPoint(time=0.4, hz=None),  # word 0 unvoiced
        PitchPoint(time=0.45, hz=100.0 * math.sqrt(2.0)),  # +6 st over 0.25 s
        PitchPoint(time=0.7, hz=200.0),  # word 0 boundary end (+12 st over 0.5 s)
        PitchPoint(time=0.85, hz=400.0),  # gap between word 0 and word 1
        PitchPoint(time=1.1, hz=150.0),  # word 1
        PitchPoint(time=1.4, hz=150.0),  # word 1
        PitchPoint(time=2.1, hz=120.0),  # word 2 single voiced point
        PitchPoint(time=2.4, hz=None),  # word 2 unvoiced
        PitchPoint(time=2.8, hz=80.0),  # after last word
    ]

    result = word_features(words, pitch, samples, sample_rate)
    assert isinstance(result, tuple)
    assert len(result) == 3

    signal_rms = math.sqrt((500 * 0.5**2 + 500 * 1.0**2 + 500 * 0.25**2) / 3000)

    w0, w1, w2 = result
    for feat in result:
        _assert_plain_python_types(feat)

    assert w0.duration == pytest.approx(0.5)
    assert w0.mean_hz == pytest.approx((100.0 + 100.0 * math.sqrt(2.0) + 200.0) / 3.0)
    assert w0.max_hz == pytest.approx(200.0)
    assert w0.min_hz == pytest.approx(100.0)
    assert w0.slope_st_per_s == pytest.approx(24.0, abs=1e-9)
    assert w0.voiced_fraction == pytest.approx(0.75)
    assert w0.rms_db == pytest.approx(20.0 * math.log10(0.5 / signal_rms))
    assert w0.pause_before == pytest.approx(0.2)
    assert w0.pause_after == pytest.approx(0.3)

    assert w1.duration == pytest.approx(0.5)
    assert w1.mean_hz == pytest.approx(150.0)
    assert w1.max_hz == pytest.approx(150.0)
    assert w1.min_hz == pytest.approx(150.0)
    assert w1.slope_st_per_s == pytest.approx(0.0, abs=1e-12)
    assert w1.voiced_fraction == pytest.approx(1.0)
    assert w1.rms_db == pytest.approx(20.0 * math.log10(1.0 / signal_rms))
    assert w1.pause_before == pytest.approx(0.3)
    assert w1.pause_after == pytest.approx(0.5)

    assert w2.duration == pytest.approx(0.5)
    assert w2.mean_hz == pytest.approx(120.0)
    assert w2.max_hz == pytest.approx(120.0)
    assert w2.min_hz == pytest.approx(120.0)
    assert w2.slope_st_per_s is None
    assert w2.voiced_fraction == pytest.approx(0.5)
    assert w2.rms_db == pytest.approx(20.0 * math.log10(0.25 / signal_rms))
    assert w2.pause_before == pytest.approx(0.5)
    assert w2.pause_after == pytest.approx(0.5)

    # Unsorted pitch input must produce the same measurements.
    assert word_features(words, list(reversed(pitch)), samples, sample_rate) == result

    # WordFeatures is frozen.
    with pytest.raises(dataclasses.FrozenInstanceError):
        w0.duration = 1.0  # type: ignore[misc]


def test_pitch_rising_12_semitones_in_one_second() -> None:
    sample_rate = 1000
    samples = np.ones(2000, dtype=np.float64)
    word = Word(text="rise", start=0.5, end=1.5)
    times = np.linspace(0.5, 1.5, 101)
    pitch = [PitchPoint(time=float(t), hz=float(110.0 * (2.0 ** (t - 0.5)))) for t in times]

    (feat,) = word_features([word], pitch, samples, sample_rate)
    assert feat.slope_st_per_s is not None
    assert abs(feat.slope_st_per_s - 12.0) < 1e-6

    # Falling one octave in one second gives -12 st/s.
    falling = [PitchPoint(time=float(t), hz=float(220.0 * (2.0 ** -(t - 0.5)))) for t in times]
    (feat_fall,) = word_features([word], falling, samples, sample_rate)
    assert feat_fall.slope_st_per_s is not None
    assert abs(feat_fall.slope_st_per_s - (-12.0)) < 1e-6


def test_word_twice_as_loud_has_about_6_02_db_higher_rms() -> None:
    sample_rate = 16000
    n_half = sample_rate // 2
    t = np.arange(n_half, dtype=np.float64) / sample_rate
    tone = np.sin(2.0 * math.pi * 220.0 * t)
    samples = np.concatenate([0.2 * tone, 0.4 * tone])

    words = [
        Word(text="quiet", start=0.0, end=0.5),
        Word(text="loud", start=0.5, end=1.0),
    ]
    quiet, loud = word_features(words, (), samples, sample_rate)

    assert quiet.rms_db is not None
    assert loud.rms_db is not None
    diff = loud.rms_db - quiet.rms_db
    assert diff == pytest.approx(20.0 * math.log10(2.0), abs=1e-6)
    assert diff == pytest.approx(6.02, abs=0.01)


def test_unvoiced_word_and_word_without_pitch_points() -> None:
    sample_rate = 1000
    samples = np.full(1000, 0.5, dtype=np.float64)
    words = [
        Word(text="shh", start=0.0, end=0.4),
        Word(text="none", start=0.6, end=1.0),
    ]
    pitch = [
        PitchPoint(time=0.1, hz=None),
        PitchPoint(time=0.2, hz=None),
        PitchPoint(time=0.3, hz=None),
    ]

    unvoiced, missing_pitch = word_features(words, pitch, samples, sample_rate)
    for feat in (unvoiced, missing_pitch):
        assert feat.mean_hz is None
        assert feat.max_hz is None
        assert feat.min_hz is None
        assert feat.slope_st_per_s is None
        assert feat.voiced_fraction == 0.0
        assert feat.rms_db == pytest.approx(0.0)
        _assert_plain_python_types(feat)


def test_silence_whole_signal_and_silent_word() -> None:
    sample_rate = 1000
    words = [
        Word(text="a", start=0.0, end=0.5),
        Word(text="b", start=0.5, end=1.0),
    ]
    pitch = [PitchPoint(time=0.25, hz=140.0)]

    # Entire signal is silent.
    silent_all = np.zeros(1000, dtype=np.float64)
    f0, f1 = word_features(words, pitch, silent_all, sample_rate)
    assert f0.rms_db is None
    assert f1.rms_db is None
    assert f0.mean_hz == pytest.approx(140.0)

    # First word is silent, second word is non-silent.
    partial = np.zeros(1000, dtype=np.float64)
    partial[500:1000] = 0.5
    p0, p1 = word_features(words, pitch, partial, sample_rate)
    assert p0.rms_db is None
    assert p1.rms_db == pytest.approx(20.0 * math.log10(math.sqrt(2.0)))

    # Empty 1-D signal.
    empty = np.zeros(0, dtype=np.float64)
    e0, e1 = word_features(words, pitch, empty, sample_rate)
    assert e0.rms_db is None
    assert e1.rms_db is None
    assert e1.pause_after == 0.0


def test_zero_length_word() -> None:
    sample_rate = 1000
    samples = np.ones(1000, dtype=np.float64)

    # Zero-length word with no pitch points at its timestamp.
    (feat_empty,) = word_features([Word(text="z", start=0.5, end=0.5)], (), samples, sample_rate)
    assert feat_empty.duration == 0.0
    assert feat_empty.mean_hz is None
    assert feat_empty.max_hz is None
    assert feat_empty.min_hz is None
    assert feat_empty.slope_st_per_s is None
    assert feat_empty.voiced_fraction == 0.0
    assert feat_empty.rms_db is None
    assert feat_empty.pause_before == pytest.approx(0.5)
    assert feat_empty.pause_after == pytest.approx(0.5)

    # Zero-length word with two pitch points at the same timestamp (no divide-by-zero/warning).
    same_time_pitch = [
        PitchPoint(time=0.5, hz=120.0),
        PitchPoint(time=0.5, hz=160.0),
    ]
    (feat_same,) = word_features(
        [Word(text="z", start=0.5, end=0.5)],
        same_time_pitch,
        samples,
        sample_rate,
    )
    assert feat_same.duration == 0.0
    assert feat_same.mean_hz == pytest.approx(140.0)
    assert feat_same.min_hz == pytest.approx(120.0)
    assert feat_same.max_hz == pytest.approx(160.0)
    assert feat_same.slope_st_per_s is None
    assert feat_same.voiced_fraction == 1.0
    assert feat_same.rms_db is None


def test_word_extending_past_end_of_audio() -> None:
    sample_rate = 1000
    samples = np.zeros(1000, dtype=np.float64)
    samples[0:500] = 0.5
    samples[500:1000] = 1.0
    signal_rms = math.sqrt((0.5**2 + 1.0**2) / 2.0)

    # Partially past end uses only existing samples [500:1000] (RMS = 1.0).
    (partial,) = word_features([Word(text="tail", start=0.5, end=1.5)], (), samples, sample_rate)
    assert partial.duration == pytest.approx(1.0)
    assert partial.rms_db == pytest.approx(20.0 * math.log10(1.0 / signal_rms))
    assert partial.pause_before == pytest.approx(0.5)
    assert partial.pause_after == 0.0

    # Entirely past end has no samples.
    (beyond,) = word_features([Word(text="beyond", start=1.2, end=1.8)], (), samples, sample_rate)
    assert beyond.duration == pytest.approx(0.6)
    assert beyond.rms_db is None
    assert beyond.pause_after == 0.0


def test_no_words_returns_empty_tuple() -> None:
    samples = np.ones(100, dtype=np.float64)
    pitch = [PitchPoint(time=0.05, hz=150.0)]
    result = word_features([], pitch, samples, 1000)
    assert result == ()
    assert isinstance(result, tuple)


def test_overlapping_words_clamp_pauses_to_zero() -> None:
    sample_rate = 1000
    samples = np.ones(1000, dtype=np.float64)
    words = [
        Word(text="first", start=0.1, end=0.6),
        Word(text="second", start=0.4, end=0.9),
    ]
    f0, f1 = word_features(words, (), samples, sample_rate)
    assert f0.pause_before == pytest.approx(0.1)
    assert f0.pause_after == 0.0
    assert f1.pause_before == 0.0
    assert f1.pause_after == pytest.approx(0.1)


def test_int16_samples_do_not_overflow() -> None:
    sample_rate = 1000
    samples = np.concatenate(
        [
            np.full(500, 10000, dtype=np.int16),
            np.full(500, 20000, dtype=np.int16),
        ]
    )
    words = [
        Word(text="a", start=0.0, end=0.5),
        Word(text="b", start=0.5, end=1.0),
    ]
    f0, f1 = word_features(words, (), samples, sample_rate)
    assert f0.rms_db is not None
    assert f1.rms_db is not None
    assert (f1.rms_db - f0.rms_db) == pytest.approx(20.0 * math.log10(2.0), abs=1e-6)


@pytest.mark.parametrize(
    "bad_samples",
    [
        np.array(0.0),
        np.zeros((2, 100)),
        np.zeros((100, 2)),
        np.zeros((1, 2, 3)),
    ],
)
def test_non_1d_samples_raise_value_error(bad_samples: np.ndarray) -> None:
    with pytest.raises(ValueError, match="1-dimensional"):
        word_features([], [], bad_samples, 16000)


@pytest.mark.parametrize(
    "bad_rate",
    [0, -16000, 0.0, -1.0, False, math.nan, math.inf, -math.inf],
)
def test_non_positive_sample_rate_raises_value_error(bad_rate: object) -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        word_features([], [], np.zeros(10), bad_rate)  # type: ignore[arg-type]
