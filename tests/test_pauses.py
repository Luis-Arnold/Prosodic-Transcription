"""Tests for silent pause detection."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from prosodic_transcription.model import Pause
from prosodic_transcription.pauses import detect_pauses

SAMPLE_RATE = 16000


def _tone(
    duration: float,
    *,
    freq: float = 440.0,
    amplitude: float = 0.5,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a sine-wave tone of the given duration in seconds."""
    n = round(duration * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    return amplitude * np.sin(2.0 * np.pi * freq * t)


def _silence(duration: float, *, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Generate an all-zero array of the given duration in seconds."""
    return np.zeros(round(duration * sample_rate), dtype=np.float64)


def test_single_middle_pause() -> None:
    audio = np.concatenate([_tone(0.5), _silence(0.4), _tone(0.5)])
    pauses = detect_pauses(audio, SAMPLE_RATE)

    assert isinstance(pauses, tuple)
    assert len(pauses) == 1
    pause = pauses[0]
    assert isinstance(pause, Pause)
    assert pause.start == pytest.approx(0.5, abs=0.03)
    assert pause.end == pytest.approx(0.9, abs=0.03)
    assert type(pause.start) is float
    assert type(pause.end) is float


def test_short_gap_below_min_duration_is_ignored() -> None:
    audio = np.concatenate([_tone(0.5), _silence(0.1), _tone(0.5)])

    assert detect_pauses(audio, SAMPLE_RATE) == ()

    pauses = detect_pauses(audio, SAMPLE_RATE, min_duration=0.05)
    assert len(pauses) == 1
    assert pauses[0].start == pytest.approx(0.5, abs=0.03)
    assert pauses[0].end == pytest.approx(0.6, abs=0.03)


def test_leading_and_trailing_silence_detected() -> None:
    audio = np.concatenate([_silence(0.35), _tone(0.5), _silence(0.35)])
    pauses = detect_pauses(audio, SAMPLE_RATE)

    assert len(pauses) == 2
    leading, trailing = pauses
    assert leading.start == 0.0
    assert leading.end == pytest.approx(0.35, abs=0.03)
    assert trailing.start == pytest.approx(0.85, abs=0.03)
    assert trailing.end == pytest.approx(1.2, abs=0.03)
    assert trailing.end <= len(audio) / SAMPLE_RATE


def test_trailing_silence_exact_min_duration_clipped_to_audio_length() -> None:
    audio = np.concatenate([_tone(0.5), _silence(0.2)])
    pauses = detect_pauses(audio, SAMPLE_RATE, min_duration=0.2)

    assert len(pauses) == 1
    assert pauses[0].start == pytest.approx(0.5, abs=0.03)
    assert pauses[0].end == pytest.approx(0.7, abs=1e-9)


def test_unaligned_audio_length_clips_pause_end() -> None:
    audio = np.concatenate([_tone(0.5), np.zeros(4050, dtype=np.float64)])
    expected_end = len(audio) / SAMPLE_RATE
    pauses = detect_pauses(audio, SAMPLE_RATE)

    assert len(pauses) == 1
    assert pauses[0].end == pytest.approx(expected_end, abs=1e-9)
    assert pauses[0].end <= expected_end


def test_scale_invariance() -> None:
    base = np.concatenate(
        [
            _silence(0.3),
            _tone(0.4),
            _tone(0.35, amplitude=0.5 * 10 ** (-45 / 20)),
            _tone(0.4),
            _silence(0.3),
        ]
    )
    expected = detect_pauses(base, SAMPLE_RATE)
    assert len(expected) == 3

    for scale in (0.01, 1e-6, 100.0):
        assert detect_pauses(base * scale, SAMPLE_RATE) == expected


def test_all_zero_audio() -> None:
    long_zeros = _silence(0.5)
    pauses = detect_pauses(long_zeros, SAMPLE_RATE)
    assert pauses == (Pause(start=0.0, end=0.5),)
    assert type(pauses[0].start) is float
    assert type(pauses[0].end) is float

    exact_min = _silence(0.2)
    assert detect_pauses(exact_min, SAMPLE_RATE, min_duration=0.2) == (Pause(start=0.0, end=0.2),)

    short_zeros = _silence(0.1)
    assert detect_pauses(short_zeros, SAMPLE_RATE) == ()


def test_empty_and_very_short_inputs() -> None:
    assert detect_pauses(np.array([], dtype=np.float64), SAMPLE_RATE) == ()
    assert detect_pauses([], SAMPLE_RATE) == ()

    # Shorter than default 25 ms frame (400 samples at 16 kHz).
    assert detect_pauses(_tone(0.01), SAMPLE_RATE) == ()
    assert detect_pauses(_silence(0.01), SAMPLE_RATE, min_duration=0.005) == ()


def test_no_numpy_warnings_emitted() -> None:
    cases = [
        np.array([], dtype=np.float64),
        _silence(0.01),
        _silence(0.1),
        _silence(0.5),
        np.concatenate([_tone(0.5), _silence(0.4), _tone(0.5)]),
        np.concatenate([_silence(0.3), _tone(0.4), _silence(0.3)]),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for audio in cases:
            detect_pauses(audio, SAMPLE_RATE)


def test_threshold_db_separates_quiet_and_loud_segments() -> None:
    # Quiet middle segment at -40 dB relative to outer tones.
    quiet_40db = _tone(0.4, amplitude=0.5 * 10 ** (-40.0 / 20.0))
    audio_quiet = np.concatenate([_tone(0.4), quiet_40db, _tone(0.4)])
    assert len(detect_pauses(audio_quiet, SAMPLE_RATE, threshold_db=-35.0)) == 1
    assert detect_pauses(audio_quiet, SAMPLE_RATE, threshold_db=-45.0) == ()

    # Middle segment at -20 dB is not silent at default -35 dB.
    quiet_20db = _tone(0.4, amplitude=0.5 * 10 ** (-20.0 / 20.0))
    audio_louder = np.concatenate([_tone(0.4), quiet_20db, _tone(0.4)])
    assert detect_pauses(audio_louder, SAMPLE_RATE, threshold_db=-35.0) == ()
    assert len(detect_pauses(audio_louder, SAMPLE_RATE, threshold_db=-15.0)) == 1


def test_multiple_pauses_and_dtype_compatibility() -> None:
    audio = np.concatenate(
        [
            _tone(0.4),
            _silence(0.3),
            _tone(0.3),
            _silence(0.1),
            _tone(0.3),
            _silence(0.4),
            _tone(0.4),
        ]
    )
    expected = detect_pauses(audio, SAMPLE_RATE)
    assert len(expected) == 2

    # float32, int16, and plain Python list inputs work cleanly and return plain floats.
    assert detect_pauses(audio.astype(np.float32), SAMPLE_RATE) == expected
    int16_audio = np.round(audio * 32767).astype(np.int16)
    int16_pauses = detect_pauses(int16_audio, SAMPLE_RATE)
    assert len(int16_pauses) == 2
    for p, exp in zip(int16_pauses, expected, strict=True):
        assert p.start == pytest.approx(exp.start, abs=0.01)
        assert p.end == pytest.approx(exp.end, abs=0.01)
        assert type(p.start) is float
        assert type(p.end) is float

    assert detect_pauses(audio.tolist(), SAMPLE_RATE) == expected


@pytest.mark.parametrize(
    "bad_samples",
    [
        0.0,
        np.array(0.5),
        np.zeros((1000, 2)),
        np.zeros((1, 1000)),
        np.zeros((0, 2)),
        np.zeros((2, 100, 2)),
    ],
)
def test_non_one_dimensional_samples_raise_value_error(bad_samples: object) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        detect_pauses(bad_samples, SAMPLE_RATE)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_rate", [0, -16000, False, float("nan"), float("inf"), float("-inf")])
def test_invalid_sample_rate_raises_value_error(bad_rate: object) -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        detect_pauses(_silence(0.5), bad_rate)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "param",
    ["min_duration", "frame_length", "hop_length"],
)
@pytest.mark.parametrize("bad_value", [0.0, -0.1, False, float("nan"), float("inf"), float("-inf")])
def test_invalid_positive_parameters_raise_value_error(param: str, bad_value: object) -> None:
    with pytest.raises(ValueError, match=param):
        detect_pauses(_silence(0.5), SAMPLE_RATE, **{param: bad_value})  # type: ignore[arg-type]
