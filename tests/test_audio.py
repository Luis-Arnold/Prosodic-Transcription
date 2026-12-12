"""Tests for audio file loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from prosodic_transcription.audio import load_audio


def test_load_stereo_wav_averages_to_mono(tmp_path: Path) -> None:
    sample_rate = 16000
    duration = 0.5
    n_samples = int(sample_rate * duration)
    t = np.arange(n_samples, dtype=np.float64) / sample_rate

    left = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    right = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack((left, right))

    wav_path = tmp_path / "stereo.wav"
    sf.write(wav_path, stereo, sample_rate, subtype="DOUBLE")

    samples, sr = load_audio(wav_path)

    assert sr == sample_rate
    assert type(sr) is int
    assert samples.ndim == 1
    assert samples.dtype == np.float64
    assert len(samples) == n_samples
    np.testing.assert_allclose(samples, 0.5 * (left + right), atol=1e-12)


def test_load_pcm16_stereo_wav_returns_float64_mono(tmp_path: Path) -> None:
    sample_rate = 16000
    n_samples = 4000
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    left = 0.5 * np.sin(2.0 * np.pi * 200.0 * t)
    right = -0.25 * np.sin(2.0 * np.pi * 200.0 * t)
    stereo = np.column_stack((left, right))

    wav_path = tmp_path / "stereo_pcm16.wav"
    sf.write(wav_path, stereo, sample_rate)

    samples, sr = load_audio(wav_path)

    assert sr == sample_rate
    assert samples.ndim == 1
    assert samples.dtype == np.float64
    assert len(samples) == n_samples
    np.testing.assert_allclose(samples, 0.5 * (left + right), atol=1e-4)


def test_load_mono_wav_accepts_path_and_str(tmp_path: Path) -> None:
    sample_rate = 8000
    t = np.arange(800, dtype=np.float64) / sample_rate
    expected = 0.5 * np.sin(2.0 * np.pi * 150.0 * t)

    wav_path = tmp_path / "mono.wav"
    sf.write(wav_path, expected, sample_rate, subtype="DOUBLE")

    for target in (wav_path, str(wav_path)):
        samples, sr = load_audio(target)
        assert sr == sample_rate
        assert type(sr) is int
        assert samples.ndim == 1
        assert samples.dtype == np.float64
        np.testing.assert_allclose(samples, expected, atol=1e-12)


def test_load_multichannel_wav_averages_all_channels(tmp_path: Path) -> None:
    sample_rate = 16000
    data = np.array(
        [
            [0.2, 0.4, 0.6, 0.8],
            [-0.4, 0.0, 0.4, 0.8],
            [0.1, 0.1, 0.1, 0.1],
        ],
        dtype=np.float64,
    )
    wav_path = tmp_path / "quad.wav"
    sf.write(wav_path, data, sample_rate, subtype="DOUBLE")

    samples, sr = load_audio(wav_path)

    assert sr == sample_rate
    assert samples.ndim == 1
    assert samples.dtype == np.float64
    np.testing.assert_allclose(samples, np.mean(data, axis=1), atol=1e-12)


def test_load_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.wav"
    with pytest.raises(FileNotFoundError):
        load_audio(missing)


def test_load_unreadable_file_raises_value_error_with_path(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a valid audio file")

    with pytest.raises(ValueError) as exc_info:
        load_audio(corrupt)
    assert str(corrupt) in str(exc_info.value)


def test_load_empty_zero_byte_file_raises_value_error_with_path(tmp_path: Path) -> None:
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")

    with pytest.raises(ValueError) as exc_info:
        load_audio(empty)
    assert str(empty) in str(exc_info.value)


def test_load_zero_frame_wav_raises_value_error_with_path(tmp_path: Path) -> None:
    zero_frames = tmp_path / "zero_frames.wav"
    sf.write(zero_frames, np.empty((0, 1), dtype=np.float64), 16000)

    with pytest.raises(ValueError) as exc_info:
        load_audio(zero_frames)
    assert str(zero_frames) in str(exc_info.value)


def test_load_directory_raises_value_error_with_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as exc_info:
        load_audio(tmp_path)
    assert str(tmp_path) in str(exc_info.value)
