"""Speech recognition with word timings using faster-whisper."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike

from prosodic_transcription.model import Word

__all__ = ["load_model", "transcribe_words"]

_MISSING_ASR_MESSAGE = (
    'Speech recognition needs the "asr" extra: pip install "prosodic_transcription[asr]"'
)


class _WhisperModel(Protocol):
    """Minimal interface expected from a faster-whisper model."""

    def transcribe(
        self,
        audio: str | np.ndarray,
        *,
        language: str | None = ...,
        word_timestamps: bool = ...,
    ) -> tuple[Iterable[Any], Any]: ...


def load_model(
    name: str = "small.en",
    *,
    device: str = "auto",
    compute_type: str = "default",
) -> Any:
    """Load and return a faster-whisper ``WhisperModel``.

    Imports ``faster_whisper`` lazily so the package can be imported without
    the optional ``asr`` extra installed.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(_MISSING_ASR_MESSAGE) from exc

    return WhisperModel(name, device=device, compute_type=compute_type)


def _prepare_audio(audio: str | os.PathLike[str] | ArrayLike) -> str | np.ndarray:
    """Normalize an audio path or 1-D 16 kHz array for faster-whisper."""
    if isinstance(audio, str | os.PathLike):
        return os.fspath(audio)
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1:
        raise ValueError(f"audio array must be 1-D, got {samples.ndim}-D")
    return samples


def _clip_confidence(value: Any) -> float | None:
    """Convert a word probability to a plain Python float clipped to [0, 1]."""
    if value is None:
        return None
    prob = float(value)
    if math.isnan(prob):
        return None
    return min(1.0, max(0.0, prob))


def transcribe_words(
    audio: str | os.PathLike[str] | ArrayLike,
    *,
    model: _WhisperModel,
    language: str | None = "en",
) -> tuple[Word, ...]:
    """Transcribe speech and return word timings sorted by start time.

    ``audio`` may be a filesystem path or a 1-D waveform sampled at 16 kHz,
    which is converted to ``float32`` before calling ``model.transcribe``.
    """
    audio_input = _prepare_audio(audio)
    segments, _info = model.transcribe(
        audio_input,
        language=language,
        word_timestamps=True,
    )

    words: list[Word] = []
    for segment in segments:
        if segment.words is None:
            continue
        for item in segment.words:
            text = item.word.strip()
            if not text:
                continue
            start = float(item.start)
            end = float(item.end)
            if end < start:
                end = start
            confidence = _clip_confidence(getattr(item, "probability", None))
            words.append(Word(text=text, start=start, end=end, confidence=confidence))

    words.sort(key=lambda word: word.start)
    return tuple(words)
