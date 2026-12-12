"""Tests for prosodic_transcription.asr without requiring faster-whisper."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import prosodic_transcription.asr as asr
from prosodic_transcription.asr import load_model, transcribe_words
from prosodic_transcription.model import Word


@dataclass
class _FakeWord:
    word: str
    start: Any
    end: Any
    probability: Any = 0.9


@dataclass
class _FakeSegment:
    words: list[_FakeWord] | None


class _FakeModel:
    """Minimal stand-in for faster_whisper.WhisperModel."""

    def __init__(self, segments: Iterable[_FakeSegment], info: Any = None) -> None:
        self._segments = segments
        self._info = info if info is not None else SimpleNamespace(language="en")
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
        return self._segments, self._info


def test_import_works_without_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    reloaded = importlib.reload(asr)
    assert hasattr(reloaded, "load_model")
    assert hasattr(reloaded, "transcribe_words")


def test_load_model_missing_dependency_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(ImportError) as exc_info:
        load_model()
    assert (
        str(exc_info.value)
        == 'Speech recognition needs the "asr" extra: pip install "prosodic_transcription[asr]"'
    )


def test_load_model_passes_arguments_to_whisper_model(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[tuple[str, str, str]] = []

    class FakeWhisperModel:
        def __init__(self, name: str, *, device: str, compute_type: str) -> None:
            created.append((name, device, compute_type))
            self.name = name
            self.device = device
            self.compute_type = compute_type

    fake_module = SimpleNamespace(WhisperModel=FakeWhisperModel)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    default_model = load_model()
    assert isinstance(default_model, FakeWhisperModel)
    assert created[-1] == ("small.en", "auto", "default")

    custom_model = load_model("tiny.en", device="cpu", compute_type="int8")
    assert isinstance(custom_model, FakeWhisperModel)
    assert created[-1] == ("tiny.en", "cpu", "int8")


def test_transcribe_words_with_str_and_path() -> None:
    model = _FakeModel(
        [_FakeSegment(words=[_FakeWord(word=" hello", start=0.1, end=0.5, probability=0.95)])]
    )

    result_str = transcribe_words("clip.wav", model=model)
    assert result_str == (Word(text="hello", start=0.1, end=0.5, confidence=0.95),)
    assert model.calls == [
        {"audio": "clip.wav", "language": "en", "word_timestamps": True},
    ]

    clip_path = Path("audio") / "sample.wav"
    model_path = _FakeModel(
        [_FakeSegment(words=[_FakeWord(word=" bonjour", start=0.2, end=0.7, probability=0.8)])]
    )
    result_path = transcribe_words(clip_path, model=model_path, language="fr")
    assert result_path == (Word(text="bonjour", start=0.2, end=0.7, confidence=0.8),)
    assert model_path.calls == [
        {"audio": str(clip_path), "language": "fr", "word_timestamps": True},
    ]


def test_transcribe_words_with_1d_array_converts_to_float32() -> None:
    samples = np.array([0.0, 0.25, -0.5, 0.75], dtype=np.float64)
    model = _FakeModel(
        [_FakeSegment(words=[_FakeWord(word=" test", start=0.0, end=0.4, probability=0.88)])]
    )

    result = transcribe_words(samples, model=model, language="de")

    assert result == (Word(text="test", start=0.0, end=0.4, confidence=0.88),)
    assert len(model.calls) == 1
    call = model.calls[0]
    assert isinstance(call["audio"], np.ndarray)
    assert call["audio"].dtype == np.float32
    assert call["audio"].ndim == 1
    np.testing.assert_allclose(call["audio"], samples.astype(np.float32))
    assert call["language"] == "de"
    assert call["word_timestamps"] is True


def test_transcribe_words_rejects_non_1d_array() -> None:
    stereo = np.zeros((160, 2), dtype=np.float32)
    model = _FakeModel([])

    with pytest.raises(ValueError, match="1-D"):
        transcribe_words(stereo, model=model)
    assert model.calls == []


def test_whitespace_and_empty_words_are_cleaned_and_skipped() -> None:
    segments = [
        _FakeSegment(
            words=[
                _FakeWord(word="   ", start=0.0, end=0.1, probability=0.5),
                _FakeWord(word="", start=0.1, end=0.2, probability=0.5),
                _FakeWord(word="\t\n", start=0.2, end=0.3, probability=0.5),
                _FakeWord(word="  hello\t", start=0.3, end=0.6, probability=0.9),
                _FakeWord(word="\nworld  ", start=0.7, end=1.0, probability=0.8),
            ]
        )
    ]
    model = _FakeModel(segments)

    result = transcribe_words("speech.wav", model=model)
    assert result == (
        Word(text="hello", start=0.3, end=0.6, confidence=0.9),
        Word(text="world", start=0.7, end=1.0, confidence=0.8),
    )


def test_segments_with_words_none_are_skipped_and_generators_supported() -> None:
    def _segment_generator() -> Iterable[_FakeSegment]:
        yield _FakeSegment(words=None)
        yield _FakeSegment(words=[_FakeWord(word=" first", start=0.1, end=0.3, probability=0.7)])
        yield _FakeSegment(words=None)
        yield _FakeSegment(words=[])
        yield _FakeSegment(words=[_FakeWord(word=" second", start=0.4, end=0.8, probability=0.6)])

    model = _FakeModel(_segment_generator())

    result = transcribe_words("speech.wav", model=model)
    assert result == (
        Word(text="first", start=0.1, end=0.3, confidence=0.7),
        Word(text="second", start=0.4, end=0.8, confidence=0.6),
    )


def test_confidence_clipping_and_none_probability() -> None:
    segments = [
        _FakeSegment(
            words=[
                _FakeWord(word="low", start=0.0, end=0.2, probability=-0.3),
                _FakeWord(word="zero", start=0.2, end=0.4, probability=0.0),
                _FakeWord(word="mid", start=0.4, end=0.6, probability=0.75),
                _FakeWord(word="high", start=0.6, end=0.8, probability=1.4),
                _FakeWord(word="missing", start=0.8, end=1.0, probability=None),
            ]
        )
    ]
    model = _FakeModel(segments)

    result = transcribe_words("speech.wav", model=model)
    assert [w.confidence for w in result] == [0.0, 0.0, 0.75, 1.0, None]


def test_end_before_start_is_clamped_to_start() -> None:
    segments = [
        _FakeSegment(
            words=[
                _FakeWord(word="clamped", start=1.25, end=0.9, probability=0.8),
                _FakeWord(word="normal", start=1.5, end=1.8, probability=0.9),
            ]
        )
    ]
    model = _FakeModel(segments)

    result = transcribe_words("speech.wav", model=model)
    assert result == (
        Word(text="clamped", start=1.25, end=1.25, confidence=0.8),
        Word(text="normal", start=1.5, end=1.8, confidence=0.9),
    )


def test_plain_python_floats_and_sorting_by_start_time() -> None:
    segments = [
        _FakeSegment(
            words=[
                _FakeWord(
                    word="later",
                    start=np.float32(2.0),
                    end=np.float32(2.5),
                    probability=np.float32(0.5),
                ),
            ]
        ),
        _FakeSegment(
            words=[
                _FakeWord(
                    word="earlier",
                    start=np.float64(0.5),
                    end=np.float64(1.0),
                    probability=np.float64(0.75),
                ),
                _FakeWord(word="tie_a", start=1, end=1.2, probability=1),
                _FakeWord(word="tie_b", start=1.0, end=1.4, probability=0.25),
            ]
        ),
    ]
    model = _FakeModel(segments)

    result = transcribe_words("speech.wav", model=model)
    assert [w.text for w in result] == ["earlier", "tie_a", "tie_b", "later"]
    for word in result:
        assert type(word.start) is float
        assert type(word.end) is float
        assert type(word.confidence) is float


def test_no_segments_returns_empty_tuple() -> None:
    assert transcribe_words("empty.wav", model=_FakeModel([])) == ()
    assert transcribe_words("empty.wav", model=_FakeModel(iter(()))) == ()


def test_nan_probability_becomes_none() -> None:
    model = _FakeModel([_FakeSegment([_FakeWord("hi", 0.0, 0.5, float("nan"))])])
    assert transcribe_words("audio.wav", model=model)[0].confidence is None
