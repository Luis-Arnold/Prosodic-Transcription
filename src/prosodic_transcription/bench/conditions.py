"""Render one item's transcript under each experimental condition."""

from __future__ import annotations

import re

from prosodic_transcription.bench.items import Item
from prosodic_transcription.model import ProsodicEvent, Transcript
from prosodic_transcription.notation import strip_punctuation, to_notation

__all__ = ["CONDITIONS", "TEXT_CONDITIONS", "render_condition"]

#: Conditions that give a text model a written transcript.
TEXT_CONDITIONS = (
    "plain",  # recognised words, punctuation removed
    "whisper",  # recognised words with the recogniser's own punctuation
    "annotated",  # spec v0.1 notation from the rule-based labeller
    "annotated_accents",  # ablation: accents only
    "annotated_tones",  # ablation: nuclear tones and boundaries only
    "annotated_pauses",  # ablation: pauses only
    "oracle",  # gold labels rendered in spec v0.1 (stress_reasoning only)
)
#: All conditions; ``audio`` gives an audio-native model the recording.
CONDITIONS = (*TEXT_CONDITIONS, "audio")

_NORMALISE = re.compile(r"[^\w']+")


def _filter(transcript: Transcript, kinds: set[str], *, pauses: bool) -> Transcript:
    return Transcript(
        audio=transcript.audio,
        words=transcript.words,
        pitch=transcript.pitch,
        pauses=transcript.pauses if pauses else (),
        events=tuple(e for e in transcript.events if e.kind in kinds),
        language=transcript.language,
        version=transcript.version,
    )


def _oracle(item: Item, transcript: Transcript) -> str:
    if not item.stressed_words:
        raise ValueError(f"Item {item.id!r} has no gold labels for the oracle condition")
    targets = {_NORMALISE.sub("", w.lower()) for w in item.stressed_words}
    events = tuple(
        ProsodicEvent("accent", "emphasis", word.start, word.end)
        for word in transcript.words
        if _NORMALISE.sub("", word.text.lower()) in targets
    )
    oracle = Transcript(audio=transcript.audio, words=transcript.words, events=events)
    return to_notation(oracle)


def render_condition(item: Item, transcript: Transcript, condition: str) -> str:
    """Return the text a text model sees for ``item`` under ``condition``."""
    if condition == "plain":
        return " ".join(filter(None, (strip_punctuation(w.text) for w in transcript.words)))
    if condition == "whisper":
        return " ".join(w.text.strip() for w in transcript.words)
    if condition == "annotated":
        return to_notation(transcript)
    if condition == "annotated_accents":
        return to_notation(_filter(transcript, {"accent"}, pauses=False))
    if condition == "annotated_tones":
        return to_notation(_filter(transcript, {"tone", "boundary"}, pauses=False))
    if condition == "annotated_pauses":
        return to_notation(_filter(transcript, set(), pauses=True))
    if condition == "oracle":
        return _oracle(item, transcript)
    if condition == "audio":
        raise ValueError("The audio condition has no text rendering")
    raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}")
