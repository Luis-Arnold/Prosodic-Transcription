"""Per-word acoustic feature extraction for prosodic analysis."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from prosodic_transcription.model import PitchPoint, Word

__all__ = ["WordFeatures", "word_features"]


@dataclass(frozen=True)
class WordFeatures:
    """Acoustic measurements computed over a single word."""

    duration: float
    mean_hz: float | None
    max_hz: float | None
    min_hz: float | None
    slope_st_per_s: float | None
    voiced_fraction: float
    rms_db: float | None
    pause_before: float
    pause_after: float


def _rms(values: np.ndarray) -> float:
    """Return the root-mean-square of a non-empty 1-D float64 array."""
    return float(np.sqrt(np.dot(values, values) / values.size))


def _pitch_slope_st_per_s(times: np.ndarray, hz: np.ndarray) -> float | None:
    """Compute least-squares slope of 12 * log2(hz) over time in semitones per second."""
    if times.size < 2:
        return None
    dt = times - float(np.mean(times))
    denom = float(np.dot(dt, dt))
    if denom == 0.0:
        return None
    semitones = 12.0 * np.log2(hz)
    dst = semitones - float(np.mean(semitones))
    return float(np.dot(dt, dst) / denom)


def _validate_inputs(samples: ArrayLike, sample_rate: int) -> tuple[np.ndarray, float]:
    """Validate 1-D samples and a strictly positive finite sample rate."""
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int | float):
        raise ValueError(f"sample_rate must be > 0, got {sample_rate!r}")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate!r}")

    signal = np.asarray(samples, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError(f"samples must be 1-dimensional, got {signal.ndim}-dimensional array")
    return signal, float(sample_rate)


def word_features(
    words: Iterable[Word],
    pitch: Iterable[PitchPoint],
    samples: ArrayLike,
    sample_rate: int,
) -> tuple[WordFeatures, ...]:
    """Compute acoustic measurements for each word in the given order."""
    signal, sr = _validate_inputs(samples, sample_rate)
    word_list = tuple(words)
    if not word_list:
        return ()

    pitch_list = tuple(pitch)
    if pitch_list:
        pitch_times = np.fromiter(
            (point.time for point in pitch_list),
            dtype=np.float64,
            count=len(pitch_list),
        )
        pitch_hz = np.fromiter(
            (math.nan if point.hz is None else point.hz for point in pitch_list),
            dtype=np.float64,
            count=len(pitch_list),
        )
        order = np.argsort(pitch_times, kind="mergesort")
        pitch_times = pitch_times[order]
        pitch_hz = pitch_hz[order]
    else:
        pitch_times = np.empty(0, dtype=np.float64)
        pitch_hz = np.empty(0, dtype=np.float64)

    n_samples = signal.shape[0]
    audio_duration = n_samples / sr
    signal_rms = _rms(signal) if n_samples > 0 else 0.0

    results: list[WordFeatures] = []
    last_index = len(word_list) - 1

    for idx, word in enumerate(word_list):
        duration = float(word.end - word.start)

        lo = int(np.searchsorted(pitch_times, word.start, side="left"))
        hi = int(np.searchsorted(pitch_times, word.end, side="right"))
        total_points = hi - lo

        if total_points == 0:
            mean_hz: float | None = None
            max_hz: float | None = None
            min_hz: float | None = None
            slope_st_per_s: float | None = None
            voiced_fraction = 0.0
        else:
            word_times = pitch_times[lo:hi]
            word_hz = pitch_hz[lo:hi]
            voiced_mask = ~np.isnan(word_hz)
            voiced_times = word_times[voiced_mask]
            voiced_hz = word_hz[voiced_mask]
            voiced_count = voiced_hz.size
            voiced_fraction = float(voiced_count / total_points)

            if voiced_count == 0:
                mean_hz = None
                max_hz = None
                min_hz = None
                slope_st_per_s = None
            else:
                mean_hz = float(np.mean(voiced_hz))
                max_hz = float(np.max(voiced_hz))
                min_hz = float(np.min(voiced_hz))
                slope_st_per_s = _pitch_slope_st_per_s(voiced_times, voiced_hz)

        start_idx = min(max(int(round(word.start * sr)), 0), n_samples)
        end_idx = min(max(int(round(word.end * sr)), start_idx), n_samples)
        segment = signal[start_idx:end_idx]

        if signal_rms == 0.0 or segment.size == 0:
            rms_db: float | None = None
        else:
            word_rms = _rms(segment)
            rms_db = None if word_rms == 0.0 else float(20.0 * math.log10(word_rms / signal_rms))

        if idx == 0:
            pause_before = max(0.0, float(word.start))
        else:
            pause_before = max(0.0, float(word.start - word_list[idx - 1].end))

        if idx == last_index:
            pause_after = max(0.0, float(audio_duration - word.end))
        else:
            pause_after = max(0.0, float(word_list[idx + 1].start - word.end))

        results.append(
            WordFeatures(
                duration=duration,
                mean_hz=mean_hz,
                max_hz=max_hz,
                min_hz=min_hz,
                slope_st_per_s=slope_st_per_s,
                voiced_fraction=voiced_fraction,
                rms_db=rms_db,
                pause_before=pause_before,
                pause_after=pause_after,
            )
        )

    return tuple(results)
