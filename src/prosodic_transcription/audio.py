"""Audio file loading utilities."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soundfile as sf


def load_audio(path: str | os.PathLike[str]) -> tuple[np.ndarray, int]:
    """Load an audio file as one-dimensional mono ``float64`` samples and sample rate."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        samples, sample_rate = sf.read(file_path, dtype="float64", always_2d=True)
    except FileNotFoundError:
        raise
    except (sf.SoundFileError, OSError) as exc:
        raise ValueError(f"Unable to read audio file {path}: {exc}") from exc

    if samples.size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    if samples.shape[1] == 1:
        mono = np.ascontiguousarray(samples[:, 0], dtype=np.float64)
    else:
        mono = np.mean(samples, axis=1, dtype=np.float64)

    return mono, int(sample_rate)
