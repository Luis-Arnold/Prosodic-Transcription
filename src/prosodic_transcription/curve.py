"""Speaker-independent pitch curve helpers for prosodic transcription."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from prosodic_transcription.model import PitchPoint, Word

__all__ = [
    "reference_hz",
    "smooth_pitch",
    "to_semitones",
    "word_curve",
]


def _validate_positive_hz(name: str, value: float) -> float:
    """Validate that a frequency value is finite and strictly positive."""
    if isinstance(value, bool | np.bool_) or not isinstance(
        value, int | float | np.integer | np.floating
    ):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def reference_hz(pitch: Sequence[PitchPoint]) -> float | None:
    """Return the median voiced pitch in Hz, or ``None`` if no points are voiced."""
    voiced = [point.hz for point in pitch if point.hz is not None]
    if not voiced:
        return None
    return float(np.median(voiced))


def to_semitones(hz: float, reference: float) -> float:
    """Convert a pitch value in Hz to semitones relative to ``reference``."""
    hz_val = _validate_positive_hz("hz", hz)
    ref_val = _validate_positive_hz("reference", reference)
    return float(12.0 * np.log2(hz_val / ref_val))


def smooth_pitch(pitch: Sequence[PitchPoint], *, window: int = 5) -> tuple[PitchPoint, ...]:
    """Apply a centred median filter independently to each contiguous voiced run.

    The filter window is shortened at the edges of each voiced run so values never
    mix across unvoiced gaps. Unvoiced points stay unvoiced and times do not change.
    """
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0 or window % 2 == 0:
        raise ValueError(f"window must be a positive odd integer, got {window!r}")

    half = window // 2
    result: list[PitchPoint] = []
    idx = 0
    n = len(pitch)
    while idx < n:
        if pitch[idx].hz is None:
            result.append(pitch[idx])
            idx += 1
            continue

        run_times: list[float] = []
        run_hz: list[float] = []
        while idx < n and (hz := pitch[idx].hz) is not None:
            run_times.append(pitch[idx].time)
            run_hz.append(hz)
            idx += 1

        values = np.asarray(run_hz, dtype=float)
        run_len = len(run_hz)
        for offset, time in enumerate(run_times):
            lo = max(0, offset - half)
            hi = min(run_len, offset + half + 1)
            result.append(PitchPoint(time=time, hz=float(np.median(values[lo:hi]))))

    return tuple(result)


def word_curve(
    word: Word,
    pitch: Sequence[PitchPoint],
    *,
    reference: float,
    points: int = 5,
) -> tuple[float | None, ...]:
    """Sample a word's semitone pitch contour at ``points`` equally spaced times.

    Linearly interpolates semitone values across voiced points inside ``word``
    (edges included), clamping to the first and last voiced values outside their span.
    Returns ``points`` copies of ``None`` when fewer than two voiced points fall in ``word``.
    """
    ref_val = _validate_positive_hz("reference", reference)
    if isinstance(points, bool) or not isinstance(points, int) or points < 2:
        raise ValueError(f"points must be an integer >= 2, got {points!r}")

    voiced: list[tuple[float, float]] = [
        (point.time, point.hz)
        for point in pitch
        if point.hz is not None and word.start <= point.time <= word.end
    ]
    if len(voiced) < 2:
        return (None,) * points

    voiced.sort(key=lambda item: item[0])
    times = np.array([time for time, _ in voiced], dtype=float)
    hz_values = np.array([hz for _, hz in voiced], dtype=float)
    semitones = 12.0 * np.log2(hz_values / ref_val)

    sample_times = np.linspace(word.start, word.end, points)
    interpolated = np.interp(sample_times, times, semitones)
    return tuple(float(value) for value in interpolated)
