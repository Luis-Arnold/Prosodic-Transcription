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
from prosodic_transcription.pitch import extract_pitch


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
    # Default floor=75 Hz -> minimum duration is 3 / 75 = 0.04 s (640 samples at 16 kHz).
    assert extract_pitch(_sine_wave(200.0, 0.02, sample_rate), sample_rate) == ()
    assert extract_pitch(np.zeros(639, dtype=np.float64), sample_rate, floor=75.0) == ()
    # Custom floor=100 Hz -> minimum duration is 0.03 s.
    assert extract_pitch(_sine_wave(200.0, 0.025, sample_rate), sample_rate, floor=100.0) == ()


def test_boundary_duration_does_not_raise() -> None:
    sample_rate = 16000
    # Exactly 3 / 75 = 0.04 s (640 samples at 16 kHz).
    samples = _sine_wave(200.0, 0.04, sample_rate)
    track = extract_pitch(samples, sample_rate, floor=75.0)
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
