"""Pitch track extraction using Praat via Parselmouth."""

from __future__ import annotations

import math
import numbers

import numpy as np
import parselmouth

from prosodic_transcription.model import PitchPoint


def _validate_positive(name: str, value: float) -> float:
    """Validate that a numeric parameter is finite and strictly positive."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return numeric


def extract_pitch(
    samples: np.ndarray,
    sample_rate: int,
    *,
    time_step: float = 0.01,
    floor: float = 75.0,
    ceiling: float = 500.0,
) -> tuple[PitchPoint, ...]:
    """Extract a fundamental-frequency track from mono audio samples via Praat."""
    array = np.asarray(samples, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"samples must be one-dimensional, got {array.ndim}D array")

    sr = _validate_positive("sample_rate", sample_rate)
    dt = _validate_positive("time_step", time_step)
    pitch_floor = _validate_positive("floor", floor)
    pitch_ceiling = _validate_positive("ceiling", ceiling)

    if pitch_floor >= pitch_ceiling:
        raise ValueError(f"floor ({pitch_floor!r}) must be less than ceiling ({pitch_ceiling!r})")

    duration = len(array) / sr
    if duration < 3.0 / pitch_floor:
        return ()

    sound = parselmouth.Sound(array, sampling_frequency=sr)
    try:
        pitch = sound.to_pitch(
            time_step=dt,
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
