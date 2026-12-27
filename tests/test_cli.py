"""Tests for the prosodic-transcription CLI."""

from __future__ import annotations

import importlib.metadata
import io
import json
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

import prosodic_transcription.cli as cli
from prosodic_transcription.cli import main
from prosodic_transcription.model import Transcript
from prosodic_transcription.textgrid import from_textgrid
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


def _write_wav(path: Path, *, duration: float = 2.0, sample_rate: int = 16000) -> Path:
    """Write a generated mono WAV with two voiced bursts and a middle pause."""
    n_samples = round(duration * sample_rate)
    signal = np.zeros(n_samples, dtype=np.float64)

    first_end = round(0.3 * n_samples)
    second_start = round(0.6 * n_samples)

    t1 = np.arange(first_end, dtype=np.float64) / sample_rate
    signal[:first_end] = 0.5 * np.sin(2.0 * np.pi * 200.0 * t1)

    t2 = np.arange(n_samples - second_start, dtype=np.float64) / sample_rate
    signal[second_start:] = 0.5 * np.sin(2.0 * np.pi * 240.0 * t2)

    sf.write(path, signal, sample_rate)
    return path


def _patch_load_model(
    monkeypatch: pytest.MonkeyPatch,
    model: _FakeModel,
) -> list[str]:
    """Patch ``cli.load_model`` to record requested model names and return ``model``."""
    requested: list[str] = []

    def _fake_load_model(name: str = "small.en", **_kwargs: Any) -> _FakeModel:
        requested.append(name)
        return model

    monkeypatch.setattr(cli, "load_model", _fake_load_model)
    return requested


def _error_lines(text: str) -> int:
    """Count the error lines, leaving out progress messages."""
    return sum(line.startswith("Error: ") for line in text.splitlines())


def test_default_json_stdout_utf8_and_progress_on_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "café.wav")
    model = _FakeModel(
        [
            _FakeSegment(
                words=[
                    _FakeWord(" café", 0.05, 0.55, 0.92),
                    _FakeWord(" 日本語", 1.25, 1.85, 0.87),
                ]
            )
        ]
    )
    requested = _patch_load_model(monkeypatch, model)

    exit_code = main([str(wav_path)])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert requested == ["small.en"]
    assert "café" in captured.out
    assert "日本語" in captured.out
    assert captured.err != ""

    transcript = Transcript.from_json(captured.out)
    assert validate_transcript(transcript.to_dict()) == []
    assert [w.text for w in transcript.words] == ["café", "日本語"]
    assert len(transcript.pauses) == 1
    assert {e.kind for e in transcript.events} <= {"accent", "tone", "boundary"}


def test_stdout_writes_utf8_even_with_ascii_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav_path = _write_wav(tmp_path / "unicode.wav")
    model = _FakeModel([_FakeSegment(words=[_FakeWord("naïve", 0.05, 0.5, 0.9)])])
    _patch_load_model(monkeypatch, model)

    raw_out = io.BytesIO()
    ascii_stdout = io.TextIOWrapper(raw_out, encoding="ascii")
    err_buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", ascii_stdout)
    monkeypatch.setattr(sys, "stderr", err_buf)

    exit_code = main([str(wav_path)])

    assert exit_code == 0
    decoded = raw_out.getvalue().decode("utf-8")
    transcript = Transcript.from_json(decoded)
    assert [w.text for w in transcript.words] == ["naïve"]
    assert err_buf.getvalue() != ""


def test_json_output_file_and_custom_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "speech.wav")
    out_path = tmp_path / "result.json"
    model = _FakeModel([_FakeSegment(words=[_FakeWord("hello", 0.1, 0.5, 0.95)])])
    requested = _patch_load_model(monkeypatch, model)

    exit_code = main([str(wav_path), "-o", str(out_path), "--model", "tiny.en"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert requested == ["tiny.en"]
    assert captured.out == ""
    assert str(out_path) in captured.err

    content = out_path.read_text(encoding="utf-8")
    transcript = Transcript.from_json(content)
    assert validate_transcript(transcript.to_dict()) == []
    assert [w.text for w in transcript.words] == ["hello"]


def test_textgrid_format_stdout_and_file_with_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "tg.wav", duration=2.0)
    out_path = tmp_path / "tg.TextGrid"
    model = _FakeModel(
        [
            _FakeSegment(
                words=[
                    _FakeWord("one", 0.1, 0.55, 0.9),
                    _FakeWord("two", 0.5, 2.3, 0.8),
                    _FakeWord("ghost", 2.1, 2.4, 0.5),
                ]
            )
        ]
    )
    _patch_load_model(monkeypatch, model)

    exit_code = main([str(wav_path), "--format", "textgrid"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "1" in captured.err
    parsed = from_textgrid(captured.out, sample_rate=16000)
    assert len(parsed.pauses) == 1
    assert [(w.text, w.start, w.end) for w in parsed.words] == [
        ("one", 0.1, 0.55),
        ("two", parsed.pauses[0].end, 2.0),  # the silence before "two" is cut off
    ]

    exit_code_file = main([str(wav_path), "--format", "textgrid", "-o", str(out_path)])
    captured_file = capsys.readouterr()
    assert exit_code_file == 0
    assert captured_file.out == ""
    file_text = out_path.read_text(encoding="utf-8")
    assert file_text == captured.out


def test_ssml_format_stdout_and_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "ssml.wav", duration=2.0)
    out_path = tmp_path / "out.ssml"
    model = _FakeModel(
        [
            _FakeSegment(
                words=[
                    _FakeWord("hello", 0.05, 0.55, 0.9),
                    _FakeWord("café", 1.25, 1.85, 0.9),
                ]
            )
        ]
    )
    _patch_load_model(monkeypatch, model)

    exit_code = main([str(wav_path), "--format", "ssml"])
    captured = capsys.readouterr()

    assert exit_code == 0
    root = ET.fromstring(captured.out)
    assert root.tag == "{http://www.w3.org/2001/10/synthesis}speak"
    assert "hello" in captured.out
    assert "café" in captured.out
    assert len(root.findall("{http://www.w3.org/2001/10/synthesis}break")) == 1

    exit_code_file = main([str(wav_path), "--format", "ssml", "-o", str(out_path)])
    captured_file = capsys.readouterr()
    assert exit_code_file == 0
    assert captured_file.out == ""
    assert out_path.read_text(encoding="utf-8") == captured.out


def test_existing_output_refused_unless_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "speech.wav")
    out_path = tmp_path / "existing.json"
    out_path.write_text("original content", encoding="utf-8")

    model = _FakeModel([_FakeSegment(words=[_FakeWord("hello", 0.1, 0.5, 0.9)])])
    requested = _patch_load_model(monkeypatch, model)

    exit_code = main([str(wav_path), "-o", str(out_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    assert "--force" in captured.err
    assert out_path.read_text(encoding="utf-8") == "original content"
    assert requested == []

    exit_code_force = main([str(wav_path), "-o", str(out_path), "--force"])
    captured_force = capsys.readouterr()

    assert exit_code_force == 0
    assert captured_force.out == ""
    transcript = Transcript.from_json(out_path.read_text(encoding="utf-8"))
    assert [w.text for w in transcript.words] == ["hello"]


def test_failure_missing_input_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "does_not_exist.wav"

    exit_code = main([str(missing)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) == 1
    assert "not found" in captured.err.lower()
    assert str(missing) in captured.err


def test_failure_unreadable_audio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"definitely not audio")
    model = _FakeModel([])
    _patch_load_model(monkeypatch, model)

    exit_code = main([str(corrupt)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert _error_lines(captured.err) == 1
    assert str(corrupt) in captured.err
    assert "valid audio" in captured.err.lower()
    assert model.calls == []

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    exit_code_empty = main([str(empty)])
    captured_empty = capsys.readouterr()
    assert exit_code_empty == 1
    assert captured_empty.out == ""
    assert "Traceback" not in captured_empty.err
    assert _error_lines(captured_empty.err) == 1


def test_failure_missing_asr_extra(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "speech.wav")
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    exit_code = main([str(wav_path)])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert _error_lines(captured.err) == 1
    assert "asr" in captured.err
    assert "pip install" in captured.err


@pytest.mark.parametrize("fmt", ["json", "textgrid", "ssml"])
def test_no_words_recognised_writes_output_and_warns_stderr(
    fmt: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "empty_words.wav", duration=2.0)
    model = _FakeModel([])
    _patch_load_model(monkeypatch, model)

    exit_code = main([str(wav_path), "--format", fmt])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "no words" in captured.err.lower()
    assert captured.out.strip() != ""

    if fmt == "json":
        transcript = Transcript.from_json(captured.out)
        assert transcript.words == ()
        assert validate_transcript(transcript.to_dict()) == []
    elif fmt == "textgrid":
        transcript = from_textgrid(captured.out, sample_rate=16000)
        assert transcript.words == ()
    else:
        root = ET.fromstring(captured.out)
        assert root.tag == "{http://www.w3.org/2001/10/synthesis}speak"


def test_console_script_entry_point_registered() -> None:
    entries = importlib.metadata.entry_points(group="console_scripts")
    matches = [ep for ep in entries if ep.name == "prosodic-transcription"]
    assert len(matches) == 1
    assert matches[0].value == "prosodic_transcription.cli:main"


def test_progress_is_printed_before_each_long_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "speech.wav")
    seen: list[str] = []

    class _SpyModel(_FakeModel):
        def transcribe(self, audio: str | np.ndarray, **kwargs: Any) -> Any:
            seen.append(capsys.readouterr().err)
            return super().transcribe(audio, **kwargs)

    def _load(name: str, **_kwargs: Any) -> _FakeModel:
        seen.append(capsys.readouterr().err)
        return _SpyModel([])

    monkeypatch.setattr(cli, "load_model", _load)
    assert main([str(wav_path)]) == 0
    assert "Loading speech model small.en" in seen[0]
    assert "Transcribing speech.wav" in seen[1]


def test_failure_loading_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "speech.wav")

    def _load(name: str, **_kwargs: Any) -> None:
        raise ValueError(f"Invalid model size {name!r}")

    monkeypatch.setattr(cli, "load_model", _load)
    assert main([str(wav_path), "--model", "nonsense"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert _error_lines(captured.err) == 1
    assert "nonsense" in captured.err
    assert "internet connection" in captured.err


def test_text_formats_render_inline_notation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _write_wav(tmp_path / "text.wav", duration=2.0)
    model = _FakeModel(
        [
            _FakeSegment(
                words=[
                    _FakeWord("hello", 0.05, 0.55, 0.9),
                    _FakeWord("world", 1.25, 1.85, 0.9),
                ]
            )
        ]
    )
    _patch_load_model(monkeypatch, model)

    assert main([str(wav_path), "--format", "text"]) == 0
    unicode_out = capsys.readouterr().out
    assert main([str(wav_path), "--format", "text-ascii"]) == 0
    ascii_out = capsys.readouterr().out

    assert unicode_out.endswith("\n") and ascii_out.endswith("\n")
    assert "hello" in unicode_out and "world" in unicode_out
    assert unicode_out.count("\u2016") == 2
    assert ascii_out.count("||") == 2
    assert ascii_out.isascii()


@pytest.mark.parametrize("fmt", ["layer", "layer-json"])
def test_layer_formats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfdbinary: pytest.CaptureFixture[bytes],
    fmt: str,
) -> None:
    """The layer formats keep the plain words and add prosody for each of them."""
    wav = _write_wav(tmp_path / "clip.wav")
    segments = [_FakeSegment([_FakeWord(" Hello", 0.0, 0.6), _FakeWord(" there.", 1.2, 2.0)])]
    _patch_load_model(monkeypatch, _FakeModel(segments))

    assert main([str(wav), "--format", fmt]) == 0
    out = capfdbinary.readouterr().out.decode("utf-8")
    if fmt == "layer":
        lines = out.splitlines()
        assert lines[0].split() == ["text", "Hello", "there"]
        assert lines[6].split() == ["pause", "0.6s", "-"]
        assert lines[-1].startswith("Tone of voice not judged")
    else:
        data = json.loads(out)
        assert data["text"] == "Hello there"
        assert data["words"][0]["pause_after"] == pytest.approx(0.6)
        assert data["impressions"] == []


def test_speaker_audio_allows_a_short_recording_to_be_judged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfdbinary: pytest.CaptureFixture[bytes],
) -> None:
    wav = _write_wav(tmp_path / "clip.wav")
    other = _write_wav(tmp_path / "other.wav")
    segments = [_FakeSegment([_FakeWord(" Hello", 0.0, 0.6), _FakeWord(" there.", 1.2, 2.0)])]
    _patch_load_model(monkeypatch, _FakeModel(segments))

    args = [str(wav), "--format", "layer-json", "--speaker-audio", str(other)]
    assert main(args) == 0
    impressions = json.loads(capfdbinary.readouterr().out)["impressions"]
    assert [i["text"] for i in impressions] == ["Hello", "there"]
    assert sum(impressions[0]["probabilities"].values()) == pytest.approx(1.0)


def test_layer_format_without_words_fails_clearly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A recording without recognised words gives an error, not an empty layer."""
    wav = _write_wav(tmp_path / "clip.wav")
    _patch_load_model(monkeypatch, _FakeModel([]))

    assert main([str(wav), "--format", "layer"]) == 1
    assert "Could not build the prosody layer" in capsys.readouterr().err


class _NoCudaModel(_FakeModel):
    def transcribe(self, *args: Any, **kwargs: Any) -> tuple[Iterable[_FakeSegment], Any]:
        raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")


def _patch_missing_cuda(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make every device except the CPU fail as it does without the CUDA libraries."""
    devices: list[str] = []
    segments = [_FakeSegment([_FakeWord("Hello", 0.0, 0.6)])]

    def _load(name: str, *, device: str) -> _FakeModel:
        devices.append(device)
        return _FakeModel(segments) if device == "cpu" else _NoCudaModel(segments)

    monkeypatch.setattr(cli, "load_model", _load)
    return devices


def test_missing_cuda_library_falls_back_to_the_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfdbinary: pytest.CaptureFixture[bytes]
) -> None:
    devices = _patch_missing_cuda(monkeypatch)
    assert main([str(_write_wav(tmp_path / "clip.wav")), "--format", "text"]) == 0
    assert devices == ["auto", "cpu"]
    assert b"Hello" in capfdbinary.readouterr().out


def test_chosen_device_is_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    devices = _patch_missing_cuda(monkeypatch)
    assert main([str(_write_wav(tmp_path / "clip.wav")), "--device", "cuda"]) == 1
    assert devices == ["cuda"]
    assert "Try --device cpu" in capsys.readouterr().err
