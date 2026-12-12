"""Pitch track extraction using Praat via Parselmouth."""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence

import numpy as np
import parselmouth

from prosodic_transcription.model import PitchPoint

_FIRST_PASS_FLOOR = 75.0
_FIRST_PASS_CEILING = 500.0
_MIN_VOICED_POINTS = 10
_MIN_FLOOR = 50.0
_MAX_CEILING = 600.0
_FLOOR_FACTOR = 0.75
_CEILING_FACTOR = 2.5


def _validate_positive(name: str, value: float) -> float:
    """Validate that a numeric parameter is finite and strictly positive."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return numeric


def estimate_pitch_range(pitch: Sequence[PitchPoint]) -> tuple[float, float] | None:
    """Estimate a speaker-adapted ``(floor, ceiling)`` range in Hz.

    Implements the quartile step of the two-pass quartile method: from the 25th
    and 75th percentiles (``q1``, ``q3``) of voiced frames, returns
    ``(max(50, 0.75 * q1), min(600, 2.5 * q3))``. The wide ceiling keeps the
    high rises of expressive speech. Returns ``None`` with fewer than 10 voiced
    points.
    """
    voiced = [point.hz for point in pitch if point.hz is not None]
    if len(voiced) < _MIN_VOICED_POINTS:
        return None
    q1, q3 = np.percentile(voiced, [25, 75])
    floor = max(_MIN_FLOOR, _FLOOR_FACTOR * float(q1))
    ceiling = min(_MAX_CEILING, _CEILING_FACTOR * float(q3))
    return (floor, ceiling)


def _run_pitch_pass(
    sound: parselmouth.Sound,
    duration: float,
    time_step: float,
    pitch_floor: float,
    pitch_ceiling: float,
) -> tuple[PitchPoint, ...]:
    """Run one Praat pitch-extraction pass, returning ``()`` if audio is too short."""
    if duration < 3.0 / pitch_floor:
        return ()

    try:
        pitch = sound.to_pitch(
            time_step=time_step,
            pitch_floor=pitch_floor,
            pitch_ceiling=pitch_ceiling,
        )
    except parselmouth.PraatError:
        if duration <= 3.0 / pitch_floor + 1e-9:
            return ()
        raise

    times = pitch.xs()
    frequencies = pitch.selected_array["frequency"]

    points: list[PitchPoint] = []
    for t, freq in zip(times, frequencies, strict=True):
        freq_val = float(freq)
        hz = None if (not math.isfinite(freq_val) or freq_val <= 0.0) else freq_val
        points.append(PitchPoint(time=float(t), hz=hz))

    return tuple(points)


def extract_pitch(
    samples: np.ndarray,
    sample_rate: int,
    *,
    time_step: float = 0.01,
    floor: float | None = None,
    ceiling: float | None = None,
) -> tuple[PitchPoint, ...]:
    """Extract a fundamental-frequency track from mono audio samples via Praat.

    When ``floor`` and ``ceiling`` are both ``None``, uses the two-pass quartile
    method: a first pass from 75 to 500 Hz estimates a speaker-specific range
    with :func:`estimate_pitch_range`, and a second pass re-analyses the audio
    with that range. The wide ceiling (``2.5 * q3``, capped at 600 Hz) keeps the
    high rises of expressive speech while suppressing pitch-tracking jumps. If
    fewer than 10 frames are voiced or the audio is too short for the second
    floor, returns the first pass.

    Pass both ``floor`` and ``ceiling`` for a single fixed-range pass; passing
    only one raises ``ValueError``.
    """
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"samples must be one-dimensional, got {array.ndim}D array")

    sr = _validate_positive("sample_rate", sample_rate)
    dt = _validate_positive("time_step", time_step)

    if (floor is None) != (ceiling is None):
        raise ValueError("floor and ceiling must both be given or neither")

    duration = len(array) / sr

    if floor is not None and ceiling is not None:
        pitch_floor = _validate_positive("floor", floor)
        pitch_ceiling = _validate_positive("ceiling", ceiling)
        if pitch_floor >= pitch_ceiling:
            raise ValueError(
                f"floor ({pitch_floor!r}) must be less than ceiling ({pitch_ceiling!r})"
            )
        if duration < 3.0 / pitch_floor:
            return ()
        sound = parselmouth.Sound(array, sampling_frequency=sr)
        return _run_pitch_pass(sound, duration, dt, pitch_floor, pitch_ceiling)

    if duration < 3.0 / _FIRST_PASS_FLOOR:
        return ()

    sound = parselmouth.Sound(array, sampling_frequency=sr)
    first_pass = _run_pitch_pass(sound, duration, dt, _FIRST_PASS_FLOOR, _FIRST_PASS_CEILING)
    estimated = estimate_pitch_range(first_pass)
    if estimated is None:
        return first_pass

    second_floor, second_ceiling = estimated
    second_pass = _run_pitch_pass(sound, duration, dt, second_floor, second_ceiling)
    if not second_pass:
        return first_pass
    return second_pass
