"""Tests for prosodic_transcription.pipeline using generated audio and a fake ASR model."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from prosodic_transcription.model import AudioInfo, Pause, Word
from prosodic_transcription.pipeline import _trim_silence, transcribe_file
from prosodic_transcription.ssml import to_ssml
from prosodic_transcription.textgrid import from_textgrid, to_textgrid
from prosodic_transcription.validation import validate_transcript


@dataclass
class _FakeWord:
    word: str
    start: float
    end: float
    probability: float | None = 0.9


@dataclass
class _FakeSegment:
    words: list[_FakeWord] | None


class _FakeModel:
    """Minimal stand-in for faster_whisper.WhisperModel."""

    def __init__(self, segments: Iterable[_FakeSegment]) -> None:
        self._segments = list(segments)
        self.calls: list[dict[str, Any]] = []

    def transcribe(
        self,
        audio: str | np.ndarray,
        *,
        language: str | None = None,
        word_timestamps: bool = False,
    ) -> tuple[Iterable[_FakeSegment], Any]:
        self.calls.append(
            {
                "audio": audio,
                "language": language,
                "word_timestamps": word_timestamps,
            }
        )
        return iter(self._segments), SimpleNamespace(language="en")


def _write_speech_like_wav(
    path: Path,
    *,
    duration: float = 2.0,
    sample_rate: int = 16000,
    pause: bool = True,
) -> Path:
    """Write a mono WAV with two voiced sine bursts, separated by a silence if ``pause``."""
    n_samples = round(duration * sample_rate)
    signal = np.zeros(n_samples, dtype=np.float64)

    first_end = round(0.3 * n_samples)
    second_start = round(0.6 * n_samples) if pause else first_end

    t1 = np.arange(first_end, dtype=np.float64) / sample_rate
    signal[:first_end] = 0.5 * np.sin(2.0 * np.pi * 200.0 * t1)

    t2 = np.arange(n_samples - second_start, dtype=np.float64) / sample_rate
    signal[second_start:] = 0.5 * np.sin(2.0 * np.pi * 250.0 * t2)

    sf.write(path, signal, sample_rate)
    return path


def test_transcribe_file_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    wav_path = _write_speech_like_wav(tmp_path / "sample.wav", duration=2.0, sample_rate=16000)
    model = _FakeModel(
        [
            _FakeSegment(
                words=[
                    _FakeWord(word=" hello", start=0.05, end=0.55, probability=0.95),
                    _FakeWord(word=" world", start=1.25, end=1.9, probability=0.88),
                ]
            )
        ]
    )

    transcript = transcribe_file(wav_path, model=model)
    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == ""
    assert len(model.calls) == 1
    assert model.calls[0]["audio"] == str(wav_path)
    assert isinstance(model.calls[0]["audio"], str)
    assert model.calls[0]["word_timestamps"] is True

    assert transcript.audio == AudioInfo(duration=2.0, sample_rate=16000, source="sample.wav")
    assert transcript.words == (
        Word(text="hello", start=0.05, end=0.55, confidence=0.95),
        Word(text="world", start=1.25, end=1.9, confidence=0.88),
    )
    boundaries = [(e.label, e.start) for e in transcript.events if e.kind == "boundary"]
    assert boundaries == [("major", 0.55), ("major", 1.9)]
    assert {e.kind for e in transcript.events} <= {"accent", "tone", "boundary"}
    assert transcribe_file(wav_path, model=model, label=False).events == ()

    voiced_hz = [point.hz for point in transcript.pitch if point.hz is not None]
    assert len(voiced_hz) > 10
    assert any(185.0 <= hz <= 215.0 for hz in voiced_hz)
    assert any(235.0 <= hz <= 265.0 for hz in voiced_hz)

    assert len(transcript.pauses) == 1
    assert 0.55 <= transcript.pauses[0].start <= 0.65
    assert 1.15 <= transcript.pauses[0].end <= 1.25

    assert validate_transcript(transcript.to_dict()) == []
    assert to_textgrid(transcript)
    assert to_ssml(transcript)


def test_transcribe_file_accepts_str_path(tmp_path: Path) -> None:
    wav_path = _write_speech_like_wav(tmp_path / "clip.wav", duration=1.0)
    model = _FakeModel([_FakeSegment(words=[_FakeWord("hi", 0.05, 0.25, 0.9)])])

    transcript = transcribe_file(str(wav_path), model=model)

    assert transcript.audio.source == "clip.wav"
    assert model.calls[0]["audio"] == str(wav_path)
    assert transcript.words == (Word(text="hi", start=0.05, end=0.25, confidence=0.9),)


def test_word_cleanup_clips_resolves_overlaps_and_drops_zero_length(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_speech_like_wav(tmp_path / "messy.wav", duration=1.5, pause=False)
    model = _FakeModel(
        [
            _FakeSegment(
                words=[
                    _FakeWord(word="zero_start", start=0.0, end=0.0, probability=0.4),
                    _FakeWord(word="first", start=0.1, end=0.6, probability=0.9),
                    _FakeWord(word="overlap", start=0.55, end=0.9, probability=0.8),
                    _FakeWord(word="contained", start=0.65, end=0.85, probability=0.7),
                    _FakeWord(word="past_end", start=1.1, end=1.8, probability=0.95),
                    _FakeWord(word="after_audio", start=1.6, end=2.1, probability=0.5),
                ]
            )
        ]
    )

    transcript = transcribe_file(wav_path, model=model)
    captured = capsys.readouterr()

    assert transcript.words == (
        Word(text="first", start=0.1, end=0.6, confidence=0.9),
        Word(text="overlap", start=0.6, end=0.9, confidence=0.8),
        Word(text="past_end", start=1.1, end=1.5, confidence=0.95),
    )
    assert captured.out == ""
    assert "3" in captured.err

    tg = to_textgrid(transcript)
    roundtripped = from_textgrid(tg, sample_rate=transcript.audio.sample_rate)
    assert [(w.text, w.start, w.end) for w in roundtripped.words] == [
        ("first", 0.1, 0.6),
        ("overlap", 0.6, 0.9),
        ("past_end", 1.1, 1.5),
    ]


def test_word_cleanup_order_clips_before_overlap_and_drop(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_speech_like_wav(tmp_path / "order.wav", duration=1.0)
    model = _FakeModel(
        [
            _FakeSegment(
                words=[
                    _FakeWord(word="first", start=0.2, end=1.3, probability=0.9),
                    _FakeWord(word="second", start=0.9, end=1.4, probability=0.8),
                ]
            )
        ]
    )

    transcript = transcribe_file(wav_path, model=model)
    captured = capsys.readouterr()

    assert transcript.words == (Word(text="first", start=0.2, end=1.0, confidence=0.9),)
    assert "1" in captured.err
    assert "1 zero-length word " in captured.err
    assert to_textgrid(transcript)


def test_word_cleanup_drops_word_clamped_to_zero_length_by_asr(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_speech_like_wav(tmp_path / "reversed.wav", duration=1.0, pause=False)
    model = _FakeModel(
        [
            _FakeSegment(
                words=[
                    _FakeWord(word="reversed", start=0.4, end=0.2, probability=0.6),
                    _FakeWord(word="good", start=0.5, end=0.9, probability=0.9),
                ]
            )
        ]
    )

    transcript = transcribe_file(wav_path, model=model)
    captured = capsys.readouterr()

    assert transcript.words == (Word(text="good", start=0.5, end=0.9, confidence=0.9),)
    assert "1" in captured.err
    assert to_textgrid(transcript)


def test_transcribe_file_without_words(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_speech_like_wav(tmp_path / "silent_asr.wav", duration=1.0)
    model = _FakeModel([])

    transcript = transcribe_file(wav_path, model=model)
    captured = capsys.readouterr()

    assert transcript.words == ()
    assert transcript.events == ()
    assert transcript.audio == AudioInfo(duration=1.0, sample_rate=16000, source="silent_asr.wav")
    assert captured.err == ""
    assert validate_transcript(transcript.to_dict()) == []
    assert to_textgrid(transcript)
    assert to_ssml(transcript)


def test_transcribe_file_missing_and_unreadable_do_not_call_model(tmp_path: Path) -> None:
    model = _FakeModel([])

    with pytest.raises(FileNotFoundError):
        transcribe_file(tmp_path / "missing.wav", model=model)
    assert model.calls == []

    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a wav file")
    with pytest.raises(ValueError):
        transcribe_file(corrupt, model=model)
    assert model.calls == []


def test_trim_silence_cuts_pauses_from_word_edges() -> None:
    words = (
        Word("I", 0.0, 0.8),
        Word("did", 0.8, 1.2),
        Word("it.", 1.2, 2.5),
        Word("Yes", 2.5, 2.6),
    )
    pauses = (Pause(0.0, 0.3), Pause(0.32, 0.6), Pause(1.5, 2.5), Pause(2.5, 2.9))
    trimmed = _trim_silence(words, pauses)
    assert [(w.start, w.end) for w in trimmed] == [(0.6, 0.8), (0.8, 1.2), (1.2, 1.5), (2.5, 2.6)]
