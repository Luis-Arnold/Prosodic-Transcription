"""Tests for Praat pitch extraction via Parselmouth."""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from prosodic_transcription.audio import load_audio
from prosodic_transcription.model import PitchPoint
from prosodic_transcription.pitch import estimate_pitch_range, extract_pitch


def _sine_wave(freq_hz: float, duration: float, sample_rate: int = 16000) -> np.ndarray:
    """Generate a mono float64 sine wave."""
    t = np.arange(int(round(sample_rate * duration)), dtype=np.float64) / sample_rate
    return 0.5 * np.sin(2.0 * np.pi * freq_hz * t)


def _linear_chirp(
    start_hz: float,
    end_hz: float,
    duration: float,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Generate a mono float64 linear frequency sweep."""
    t = np.arange(int(round(sample_rate * duration)), dtype=np.float64) / sample_rate
    rate = (end_hz - start_hz) / duration
    phase = 2.0 * np.pi * (start_hz * t + 0.5 * rate * t * t)
    return 0.5 * np.sin(phase)


def _assert_valid_times(track: tuple[PitchPoint, ...], duration: float) -> None:
    """Assert frame times are plain Python floats, strictly increasing, and within the audio."""
    assert len(track) > 0
    for point in track:
        assert isinstance(point, PitchPoint)
        assert type(point.time) is float
        assert 0.0 <= point.time <= duration
        if point.hz is not None:
            assert type(point.hz) is float
    for prev, curr in zip(track, track[1:], strict=False):
        assert prev.time < curr.time


def test_200hz_tone_voiced_ratio_median_and_types() -> None:
    sample_rate = 16000
    duration = 1.0
    samples = _sine_wave(200.0, duration, sample_rate)

    track = extract_pitch(samples, sample_rate)

    assert isinstance(track, tuple)
    _assert_valid_times(track, duration)

    voiced = [p.hz for p in track if p.hz is not None]
    assert len(voiced) / len(track) >= 0.90
    assert abs(statistics.median(voiced) - 200.0) <= 2.0


def test_float32_input_returns_plain_python_floats() -> None:
    sample_rate = 16000
    samples = _sine_wave(200.0, 0.3, sample_rate).astype(np.float32)

    track = extract_pitch(samples, sample_rate)

    _assert_valid_times(track, 0.3)
    voiced = [p.hz for p in track if p.hz is not None]
    assert len(voiced) > 0
    assert abs(statistics.median(voiced) - 200.0) <= 2.0


def test_silence_all_frames_unvoiced() -> None:
    sample_rate = 16000
    duration = 1.0
    samples = np.zeros(sample_rate, dtype=np.float64)

    track = extract_pitch(samples, sample_rate)

    assert isinstance(track, tuple)
    _assert_valid_times(track, duration)
    assert all(p.hz is None for p in track)


def test_linear_sweep_120_to_240hz() -> None:
    sample_rate = 16000
    duration = 1.0
    samples = _linear_chirp(120.0, 240.0, duration, sample_rate)

    track = extract_pitch(samples, sample_rate)

    assert isinstance(track, tuple)
    _assert_valid_times(track, duration)

    quarter = len(track) // 4
    first_quarter = [p.hz for p in track[:quarter] if p.hz is not None]
    last_quarter = [p.hz for p in track[-quarter:] if p.hz is not None]

    assert len(first_quarter) > 0
    assert len(last_quarter) > 0
    assert statistics.mean(last_quarter) > statistics.mean(first_quarter)


@pytest.mark.parametrize("time_step", [0.005, 0.01, 0.025])
def test_times_strictly_increase_within_audio_across_time_steps(time_step: float) -> None:
    sample_rate = 16000
    duration = 0.5
    samples = _sine_wave(180.0, duration, sample_rate)

    track = extract_pitch(samples, sample_rate, time_step=time_step)

    _assert_valid_times(track, duration)


def test_short_audio_returns_empty_tuple() -> None:
    sample_rate = 16000

    assert extract_pitch(np.array([], dtype=np.float64), sample_rate) == ()
    # First-pass floor=75 Hz -> minimum duration is 3 / 75 = 0.04 s (640 samples at 16 kHz).
    assert extract_pitch(_sine_wave(200.0, 0.02, sample_rate), sample_rate) == ()
    assert (
        extract_pitch(np.zeros(639, dtype=np.float64), sample_rate, floor=75.0, ceiling=500.0) == ()
    )
    # Custom floor=100 Hz -> minimum duration is 0.03 s.
    assert (
        extract_pitch(
            _sine_wave(200.0, 0.025, sample_rate), sample_rate, floor=100.0, ceiling=500.0
        )
        == ()
    )


def test_boundary_duration_does_not_raise() -> None:
    sample_rate = 16000
    # Exactly 3 / 75 = 0.04 s (640 samples at 16 kHz).
    samples = _sine_wave(200.0, 0.04, sample_rate)
    track = extract_pitch(samples, sample_rate, floor=75.0, ceiling=500.0)
    assert isinstance(track, tuple)
    for point in track:
        assert isinstance(point, PitchPoint)
        assert 0.0 <= point.time <= 0.04


@pytest.mark.parametrize(
    "bad_samples",
    [
        np.array(0.0, dtype=np.float64),
        np.zeros((1600, 2), dtype=np.float64),
        np.zeros((8, 8, 2), dtype=np.float64),
    ],
)
def test_non_1d_samples_raises_value_error(bad_samples: np.ndarray) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        extract_pitch(bad_samples, 16000)


@pytest.mark.parametrize("bad_sr", [0, -16000, False])
def test_non_positive_sample_rate_raises_value_error(bad_sr: int) -> None:
    samples = _sine_wave(200.0, 0.2, 16000)
    with pytest.raises(ValueError, match="sample_rate"):
        extract_pitch(samples, bad_sr)


@pytest.mark.parametrize("bad_step", [0.0, -0.01, math.nan, math.inf])
def test_non_positive_time_step_raises_value_error(bad_step: float) -> None:
    samples = _sine_wave(200.0, 0.2, 16000)
    with pytest.raises(ValueError, match="time_step"):
        extract_pitch(samples, 16000, time_step=bad_step)


@pytest.mark.parametrize(
    ("floor", "ceiling"),
    [
        (200.0, 200.0),
        (300.0, 200.0),
        (0.0, 500.0),
        (-75.0, 500.0),
        (75.0, -500.0),
    ],
)
def test_invalid_floor_and_ceiling_raises_value_error(floor: float, ceiling: float) -> None:
    samples = _sine_wave(200.0, 0.2, 16000)
    with pytest.raises(ValueError):
        extract_pitch(samples, 16000, floor=floor, ceiling=ceiling)


def test_load_stereo_wav_and_extract_pitch(tmp_path: Path) -> None:
    sample_rate = 16000
    tone = _sine_wave(200.0, 1.0, sample_rate)
    stereo = np.column_stack((tone, tone))
    wav_path = tmp_path / "tone_stereo.wav"
    sf.write(wav_path, stereo, sample_rate, subtype="DOUBLE")

    samples, sr = load_audio(wav_path)
    track = extract_pitch(samples, sr)

    voiced = [p.hz for p in track if p.hz is not None]
    assert len(voiced) / len(track) >= 0.90
    assert abs(statistics.median(voiced) - 200.0) <= 2.0


def _make_pitch_points(values: list[float | None]) -> tuple[PitchPoint, ...]:
    """Build synthetic PitchPoint tuples spaced by 10 ms."""
    return tuple(PitchPoint(time=0.01 * i, hz=hz) for i, hz in enumerate(values))


def test_estimate_pitch_range_exact_values() -> None:
    # 13 voiced values (indices 0..12): q1 is index 3 (110.0), q3 is index 9 (170.0).
    voiced_values: list[float | None] = [
        None,
        80.0,
        90.0,
        100.0,
        None,
        110.0,
        120.0,
        130.0,
        140.0,
        150.0,
        160.0,
        170.0,
        180.0,
        190.0,
        200.0,
        None,
    ]
    result = estimate_pitch_range(_make_pitch_points(voiced_values))
    assert result == (82.5, 425.0)
    assert type(result[0]) is float
    assert type(result[1]) is float

    # Exactly 10 voiced points is the minimum accepted count.
    exact_ten = estimate_pitch_range(_make_pitch_points([100.0] * 10))
    assert exact_ten == (75.0, 250.0)


def test_estimate_pitch_range_clamps_floor_and_ceiling() -> None:
    # q1 = 60.0 -> 0.75 * 60 = 45 < 50 (clamped to 50.0); q3 = 100.0 -> 250.0.
    low_points = _make_pitch_points(
        [50.0, 55.0, 58.0, 60.0, 70.0, 80.0, 90.0, 95.0, 98.0, 100.0, 110.0, 120.0, 130.0]
    )
    assert estimate_pitch_range(low_points) == (50.0, 250.0)

    # q1 = 200.0 -> 150.0; q3 = 300.0 -> 2.5 * 300 = 750 > 600 (clamped to 600.0).
    high_points = _make_pitch_points(
        [160.0, 170.0, 190.0, 200.0, 220.0, 240.0, 260.0, 280.0, 290.0, 300.0, 320.0, 340.0, 360.0]
    )
    assert estimate_pitch_range(high_points) == (150.0, 600.0)

    # Both limits clamped at once: q1 = 60.0 -> 50.0, q3 = 300.0 -> 600.0.
    wide_points = _make_pitch_points(
        [50.0, 55.0, 58.0, 60.0, 100.0, 150.0, 200.0, 250.0, 280.0, 300.0, 320.0, 350.0, 400.0]
    )
    assert estimate_pitch_range(wide_points) == (50.0, 600.0)


def test_estimate_pitch_range_returns_none_with_fewer_than_ten_voiced() -> None:
    assert estimate_pitch_range(()) is None
    assert estimate_pitch_range(_make_pitch_points([None] * 15)) is None
    assert estimate_pitch_range(_make_pitch_points([120.0] * 9 + [None] * 10)) is None


def test_adaptive_range_suppresses_high_jump_while_fixed_keeps_it() -> None:
    sample_rate = 16000
    samples = np.concatenate(
        [
            _sine_wave(100.0, 2.0, sample_rate),
            _sine_wave(450.0, 0.1, sample_rate),
        ]
    )

    adaptive_track = extract_pitch(samples, sample_rate)
    adaptive_voiced = [p.hz for p in adaptive_track if p.hz is not None]
    assert len(adaptive_voiced) > 0
    assert abs(statistics.median(adaptive_voiced) - 100.0) <= 2.0
    assert all(hz <= 300.0 for hz in adaptive_voiced)

    fixed_track = extract_pitch(samples, sample_rate, floor=75.0, ceiling=500.0)
    fixed_voiced = [p.hz for p in fixed_track if p.hz is not None]
    assert any(hz > 400.0 for hz in fixed_voiced)


def test_adaptive_range_tracks_120_to_240hz_sweep_whole_range() -> None:
    sample_rate = 16000
    duration = 1.0
    samples = _linear_chirp(120.0, 240.0, duration, sample_rate)

    track = extract_pitch(samples, sample_rate)
    _assert_valid_times(track, duration)

    voiced = [p.hz for p in track if p.hz is not None]
    assert len(voiced) / len(track) >= 0.85
    assert min(voiced) <= 130.0
    assert max(voiced) >= 230.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"floor": 75.0},
        {"ceiling": 500.0},
    ],
)
def test_only_one_limit_given_raises_value_error(kwargs: dict[str, float]) -> None:
    samples = _sine_wave(200.0, 0.2, 16000)
    with pytest.raises(ValueError, match="both.*neither"):
        extract_pitch(samples, 16000, **kwargs)


def test_silence_matches_first_pass() -> None:
    sample_rate = 16000
    samples = np.zeros(sample_rate, dtype=np.float64)

    adaptive_track = extract_pitch(samples, sample_rate)
    fixed_track = extract_pitch(samples, sample_rate, floor=75.0, ceiling=500.0)

    assert adaptive_track == fixed_track
    assert all(p.hz is None for p in adaptive_track)


def test_short_audio_too_short_for_second_floor_returns_first_pass() -> None:
    sample_rate = 16000
    duration = 0.048
    time_step = 0.0005
    # 80 Hz tone: pass 1 (floor=75 -> min 0.04 s) yields >= 10 voiced frames near 80 Hz,
    # giving second floor ~60 Hz (min 0.05 s > 0.048 s), so pass 2 falls back to pass 1.
    samples = _sine_wave(80.0, duration, sample_rate)

    first_pass = extract_pitch(samples, sample_rate, time_step=time_step, floor=75.0, ceiling=500.0)
    estimated = estimate_pitch_range(first_pass)
    assert estimated is not None
    second_floor, _ = estimated
    assert duration < 3.0 / second_floor

    adaptive_track = extract_pitch(samples, sample_rate, time_step=time_step)
    assert adaptive_track == first_pass


def test_short_audio_fewer_than_ten_voiced_returns_first_pass() -> None:
    sample_rate = 16000
    samples = _sine_wave(150.0, 0.1, sample_rate)

    first_pass = extract_pitch(samples, sample_rate, time_step=0.02, floor=75.0, ceiling=500.0)
    assert estimate_pitch_range(first_pass) is None
    assert extract_pitch(samples, sample_rate, time_step=0.02) == first_pass
