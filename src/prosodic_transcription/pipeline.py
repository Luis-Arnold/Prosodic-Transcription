"""End-to-end transcription pipeline connecting audio, ASR, pitch, and pauses."""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from prosodic_transcription.asr import transcribe_words
from prosodic_transcription.audio import load_audio
from prosodic_transcription.labeller import label_prosody
from prosodic_transcription.model import AudioInfo, Transcript, Word
from prosodic_transcription.pauses import detect_pauses
from prosodic_transcription.pitch import extract_pitch

__all__ = ["transcribe_file"]


def _clean_words(words: Sequence[Word], duration: float) -> tuple[tuple[Word, ...], int]:
    """Make recognised words safe for every export, returning ``(words, dropped)``.

    Steps applied in order:
    1. Clip start and end times to ``[0.0, duration]``.
    2. Where a word starts before the previous word ends, move its start to that end.
    3. Drop words that then have no positive length (``end <= start``).
    """
    cleaned: list[Word] = []
    dropped = 0
    prev_end = 0.0

    for word in sorted(words, key=lambda item: item.start):
        start = min(max(0.0, word.start), duration)
        end = min(max(0.0, word.end), duration)
        if start < prev_end:
            start = prev_end
        if end <= start:
            dropped += 1
            continue
        cleaned.append(Word(text=word.text, start=start, end=end, confidence=word.confidence))
        prev_end = end

    return tuple(cleaned), dropped


def transcribe_file(
    path: str | os.PathLike[str],
    *,
    model: Any,
    label: bool = True,
) -> Transcript:
    """Transcribe an audio file into a prosodic :class:`Transcript`.

    Loads the audio, recognises words by passing ``path`` to ``model``,
    cleans word timings so they are valid for every export format, extracts
    the pitch track, detects pauses, and, unless ``label`` is false, labels
    accents, nuclear tones and boundaries with the rule-based labeller.
    """
    file_path = Path(path)
    samples, sample_rate = load_audio(file_path)
    duration = float(len(samples) / sample_rate)

    raw_words = transcribe_words(file_path, model=model)
    words, dropped = _clean_words(raw_words, duration)
    if dropped > 0:
        noun = "word" if dropped == 1 else "words"
        print(
            f"Dropped {dropped} zero-length {noun} after time clean-up.",
            file=sys.stderr,
        )

    pitch = extract_pitch(samples, sample_rate)
    pauses = detect_pauses(samples, sample_rate)

    transcript = Transcript(
        audio=AudioInfo(duration=duration, sample_rate=sample_rate, source=file_path.name),
        words=words,
        pitch=pitch,
        pauses=pauses,
        events=(),
    )
    return label_prosody(transcript) if label else transcript
