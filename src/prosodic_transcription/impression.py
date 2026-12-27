"""A small trained model that says how an utterance sounds, in plain words.

The model reads the measurements of a :class:`ProsodyLayer` and never the words
themselves. It was trained on acted emotion (CREMA-D), so a statement describes how the
voice sounds and not what the speaker feels. Where the model is unsure it says so.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from functools import cache
from importlib.resources import files

import numpy as np
from numpy.typing import ArrayLike

from prosodic_transcription.layer import STRESS, ProsodyLayer, SpeakerReference, build_layer
from prosodic_transcription.model import Transcript, Word
from prosodic_transcription.notation import TONE_LABELS

__all__ = ["Impression", "JudgedUtterance", "impression_features", "judge", "judge_recording"]

ADJECTIVES = {
    "ANG": "angry",
    "DIS": "disgusted",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}
# A single emotion is stated from this probability, and a pair from this joint probability.
SURE = 0.5
PAIR = 0.6

_UTTERANCE_GAP = 0.5  # seconds
_MIN_UTTERANCES = 3
_MEASURES = ("pitch_st", "pitch_range_st", "level_db", "length_ratio")


@dataclass(frozen=True)
class Impression:
    """How an utterance sounds: a probability for each adjective."""

    probabilities: dict[str, float]

    @property
    def statement(self) -> str:
        """Describe the impression in plain words, or say that it is unclear."""
        (first, p), (second, q) = sorted(
            self.probabilities.items(), key=lambda item: item[1], reverse=True
        )[:2]
        if p >= SURE:
            return f"sounds {first}"
        if p + q >= PAIR:
            return f"sounds {first} or {second}"
        return "no clear emotion"


@dataclass(frozen=True)
class JudgedUtterance:
    """The words and times of an utterance, and how it sounds."""

    text: str
    start: float
    end: float
    impression: Impression


def impression_features(layer: ProsodyLayer) -> list[float]:
    """Summarise the layer of one utterance as a fixed number of values."""
    values: list[float] = []
    for name in _MEASURES:
        raw = [getattr(word, name) for word in layer.words]
        known = [v for v in raw if v is not None] or [0.0]
        first = known[0] if raw[0] is None else raw[0]
        last = known[-1] if raw[-1] is None else raw[-1]
        values += [np.mean(known), np.std(known), min(known), max(known), first, last]
    count = len(layer.words)
    values += [sum(w.stress == s for w in layer.words) / count for s in STRESS]
    values += [sum(w.movement == m for w in layer.words) / count for m in TONE_LABELS]
    values.append(sum(w.pitch_st is None for w in layer.words) / count)
    values.append(sum(w.pause_after for w in layer.words))
    return [float(v) for v in values]


@cache
def _weights() -> dict:
    path = files("prosodic_transcription") / "data" / "impression.json"
    return json.loads(path.read_text(encoding="utf-8"))


def judge(layer: ProsodyLayer) -> Impression:
    """Judge how one utterance sounds.

    The layer must be relative to the speaker's usual voice (see :func:`build_layer`).
    With the utterance itself as the reference, the judgement is close to guessing.
    """
    model = _weights()
    x = (np.array(impression_features(layer)) - model["mean"]) / model["scale"]
    layers = list(zip(model["weights"], model["biases"], strict=True))
    for index, (weights, biases) in enumerate(layers):
        x = x @ np.array(weights) + np.array(biases)
        if index < len(layers) - 1:
            x = np.maximum(x, 0.0)
    scores = [math.exp(v) for v in x - x.max()]
    total = sum(scores)
    return Impression({ADJECTIVES[e]: s / total for e, s in zip(ADJECTIVES, scores, strict=True)})


def _utterances(transcript: Transcript) -> list[tuple[Word, ...]]:
    """Split the words wherever the speaker is silent for ``_UTTERANCE_GAP`` seconds."""
    groups: list[list[Word]] = []
    for word in sorted(transcript.words, key=lambda w: w.start):
        if groups and word.start - groups[-1][-1].end < _UTTERANCE_GAP:
            groups[-1].append(word)
        else:
            groups.append([word])
    return [tuple(g) for g in groups]


def judge_recording(
    transcript: Transcript,
    samples: ArrayLike,
    *,
    reference: SpeakerReference | None = None,
) -> list[JudgedUtterance]:
    """Judge every utterance in a recording of one speaker.

    Without ``reference``, the whole recording is taken as the speaker's usual voice. That
    needs at least three utterances; for a shorter recording the result is empty.
    """
    groups = _utterances(transcript)
    if reference is None:
        if len(groups) < _MIN_UTTERANCES:
            return []
        reference = SpeakerReference.measure(transcript, samples)
    if reference is None:
        return []
    result = []
    for words in groups:
        start, end = words[0].start, words[-1].end
        part = replace(
            transcript,
            words=words,
            pitch=tuple(p for p in transcript.pitch if start <= p.time <= end),
        )
        layer = build_layer(part, samples, reference=reference)
        if layer is not None and any(w.pitch_st is not None for w in layer.words):
            result.append(JudgedUtterance(layer.text, start, end, judge(layer)))
    return result
