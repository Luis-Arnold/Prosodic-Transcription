"""Silent pause detection from one-dimensional audio signals."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike

from prosodic_transcription.model import Pause

__all__ = ["detect_pauses"]


def _validate_positive(name: str, value: int | float) -> float:
    """Validate that a numeric parameter is finite and strictly positive."""
    if (
        isinstance(value, bool | np.bool_)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return float(value)


def _frame_rms(signal: np.ndarray, frame_samples: int, hop_samples: int) -> np.ndarray:
    """Compute per-frame RMS values, including a trailing partial frame if needed."""
    squared = np.square(signal)
    full_frames = np.lib.stride_tricks.sliding_window_view(squared, frame_samples)[::hop_samples]
    mean_sq = full_frames.mean(axis=1)

    num_full = full_frames.shape[0]
    last_full_end = (num_full - 1) * hop_samples + frame_samples
    next_start = num_full * hop_samples
    if last_full_end < signal.shape[0] and next_start < signal.shape[0]:
        tail_mean_sq = float(squared[next_start:].mean())
        mean_sq = np.append(mean_sq, tail_mean_sq)

    return np.sqrt(mean_sq)


def detect_pauses(
    samples: ArrayLike,
    sample_rate: int,
    *,
    min_duration: float = 0.2,
    threshold_db: float = -35.0,
    frame_length: float = 0.025,
    hop_length: float = 0.01,
) -> tuple[Pause, ...]:
    """Detect silent pauses from a one-dimensional audio signal.

    Splits ``samples`` into overlapping frames, measures each frame's RMS level
    in dB relative to the loudest frame, and merges consecutive frames below
    ``threshold_db`` into :class:`Pause` spans of at least ``min_duration``
    seconds.
    """
    arr = np.asarray(samples)
    if arr.ndim != 1:
        raise ValueError(f"samples must be one-dimensional, got {arr.ndim} dimensions")
    signal = arr.astype(np.float64, copy=False)

    sr = _validate_positive("sample_rate", sample_rate)
    min_dur = _validate_positive("min_duration", min_duration)
    frame_sec = _validate_positive("frame_length", frame_length)
    hop_sec = _validate_positive("hop_length", hop_length)
    if (
        isinstance(threshold_db, bool | np.bool_)
        or not isinstance(threshold_db, Real)
        or math.isnan(float(threshold_db))
    ):
        raise ValueError(f"threshold_db must be a number, got {threshold_db!r}")
    thresh = float(threshold_db)

    n_samples = signal.shape[0]
    frame_samples = max(1, round(frame_sec * sr))
    hop_samples = max(1, round(hop_sec * sr))

    if n_samples < frame_samples:
        return ()

    duration = float(n_samples / sr)
    peak_abs = float(np.max(np.abs(signal)))
    if peak_abs == 0.0:
        if duration >= min_dur:
            return (Pause(start=0.0, end=duration),)
        return ()

    normalized = signal / peak_abs if math.isfinite(peak_abs) else signal
    rms = _frame_rms(normalized, frame_samples, hop_samples)
    peak_rms = float(rms.max())
    if peak_rms == 0.0:
        if duration >= min_dur:
            return (Pause(start=0.0, end=duration),)
        return ()

    ratio = rms / peak_rms
    db = np.full(rms.shape, -np.inf, dtype=np.float64)
    positive = ratio > 0.0
    db[positive] = 20.0 * np.log10(ratio[positive])

    silent = db < thresh
    padded = np.concatenate(([False], silent, [False]))
    changes = np.diff(padded.astype(np.int8))
    run_starts = np.flatnonzero(changes == 1)
    run_ends = np.flatnonzero(changes == -1) - 1

    pauses: list[Pause] = []
    for first_idx, last_idx in zip(run_starts, run_ends, strict=True):
        start_sample = int(first_idx) * hop_samples
        end_sample = min(int(last_idx) * hop_samples + frame_samples, n_samples)
        if (end_sample - start_sample) / sr >= min_dur:
            pauses.append(
                Pause(
                    start=float(start_sample / sr),
                    end=float(end_sample / sr),
                )
            )

    return tuple(pauses)
