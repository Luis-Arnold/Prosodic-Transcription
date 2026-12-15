"""Rule-based labelling of accents, nuclear tones and boundaries (specification v0.1).

The labeller works on a :class:`Transcript` that already has words, a pitch track
and pauses. It is deliberately simple and transparent, so that every label can be
traced to a measurement:

1. **Phrases.** A silent gap after a word of at least ``major_pause`` seconds, or the
   end of the utterance, closes an intonation phrase (major boundary). A gap of at
   least ``minor_pause`` seconds closes an intermediate phrase (minor boundary).
2. **Accents.** Pitch is converted to semitones relative to the speaker's median.
   Each content word gets a prominence score: its peak pitch above the phrase's
   median pitch, plus a bonus for lengthening relative to the utterance. Words
   whose score passes ``accent_threshold`` are accented; the strongest word in an
   utterance becomes ``emphasis`` when it stands well above all others and its
   peak is not at the very end of the word (where it would be a boundary rise).
3. **Nuclear tone.** The nucleus is the last accented word of each phrase (or the
   last content word if none is accented). The pitch from the start of the nucleus
   to the end of the phrase is classified as fall, rise, fall-rise, rise-fall or
   level by comparing its start, end and turning point.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from prosodic_transcription.curve import reference_hz
from prosodic_transcription.model import Pause, PitchPoint, ProsodicEvent, Transcript, Word

__all__ = ["LabellerSettings", "classify_tone", "label_prosody"]

LABELLED_KINDS = frozenset({"accent", "tone", "boundary"})

# Common English function words. They are not accented unless clearly emphasised.
FUNCTION_WORDS = frozenset(
    """
    a an the and or but nor so yet if as of to in on at by for from with into onto upon
    about over under than that this these those there here then
    i me my mine you your yours he him his she her hers it its we us our ours they them
    their theirs who whom whose which what is am are was were be been being do does did
    have has had will would shall should can could may might must not no
    i'm you're he's she's it's we're they're i've you've we've they've i'll you'll he'll
    she'll we'll they'll i'd you'd he'd she'd we'd they'd isn't aren't wasn't weren't
    don't doesn't didn't won't wouldn't can't couldn't shouldn't hasn't haven't hadn't
    """.split()
)

_STRIP = re.compile(r"[^\w']+")


@dataclass(frozen=True)
class LabellerSettings:
    """Thresholds for :func:`label_prosody`. Pauses in seconds, pitch in semitones."""

    minor_pause: float = 0.15
    major_pause: float = 0.5
    accent_threshold: float = 1.5
    emphasis_margin: float = 3.0
    tone_threshold: float = 1.5
    lengthening_weight: float = 2.0


def _normalise(text: str) -> str:
    return _STRIP.sub("", text.lower().replace("’", "'"))


def _is_function_word(word: Word) -> bool:
    token = _normalise(word.text)
    return token == "" or token in FUNCTION_WORDS


def _voiced_semitones(
    pitch: Sequence[PitchPoint], reference: float, start: float, end: float
) -> tuple[np.ndarray, np.ndarray]:
    times = [p.time for p in pitch if p.hz is not None and start <= p.time <= end]
    values = [
        12.0 * math.log2(p.hz / reference)
        for p in pitch
        if p.hz is not None and start <= p.time <= end
    ]
    return np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)


def classify_tone(semitones: Sequence[float], *, threshold: float = 1.5) -> str:
    """Classify a nuclear pitch movement given its voiced values in semitones, in time order.

    Returns one of ``fall``, ``rise``, ``fall-rise``, ``rise-fall`` or ``level``.
    """
    values = np.asarray(semitones, dtype=np.float64)
    if values.size < 3:
        return "level"
    edge = max(1, values.size // 5)
    start = float(np.mean(values[:edge]))
    end = float(np.mean(values[-edge:]))
    inner = values[edge:-edge] if values.size > 2 * edge else values
    peak = float(np.max(inner))
    trough = float(np.min(inner))

    if peak - start >= threshold and peak - end >= threshold:
        return "rise-fall"
    if start - trough >= threshold and end - trough >= threshold:
        return "fall-rise"
    if end - start >= threshold:
        return "rise"
    if start - end >= threshold:
        return "fall"
    return "level"


def _gap_after(words: Sequence[Word], pauses: Sequence[Pause], index: int) -> float:
    """Silence after word ``index``: the word gap or the longest detected pause inside it."""
    word = words[index]
    if index + 1 < len(words):
        gap = max(0.0, words[index + 1].start - word.end)
        window_end = words[index + 1].start
    else:
        return math.inf
    detected = [
        p.end - p.start for p in pauses if p.start >= word.end - 0.05 and p.end <= window_end + 0.05
    ]
    return max([gap, *detected])


def label_prosody(transcript: Transcript, settings: LabellerSettings | None = None) -> Transcript:
    """Return a copy of ``transcript`` with accent, tone and boundary events labelled.

    Existing events of other kinds are kept; existing ``accent``, ``tone`` and
    ``boundary`` events are replaced.
    """
    cfg = settings or LabellerSettings()
    words = tuple(sorted(transcript.words, key=lambda w: (w.start, w.end)))
    kept = tuple(e for e in transcript.events if e.kind not in LABELLED_KINDS)
    if not words:
        return _with_events(transcript, kept)

    reference = reference_hz(transcript.pitch)

    # 1. Phrases.
    phrases: list[tuple[int, int, str]] = []
    phrase_start = 0
    for index in range(len(words)):
        gap = _gap_after(words, transcript.pauses, index)
        if gap >= cfg.major_pause:
            phrases.append((phrase_start, index, "major"))
            phrase_start = index + 1
        elif gap >= cfg.minor_pause:
            phrases.append((phrase_start, index, "minor"))
            phrase_start = index + 1

    events: list[ProsodicEvent] = []
    for _, last, label in phrases:
        t = words[last].end
        events.append(ProsodicEvent("boundary", label, t, t))

    if reference is None:
        return _with_events(transcript, kept + tuple(events))

    # 2. Accents.
    peaks: list[float | None] = []
    late_peak: list[bool] = []
    for word in words:
        _, values = _voiced_semitones(transcript.pitch, reference, word.start, word.end)
        peaks.append(float(np.max(values)) if values.size else None)
        # A peak in the last fifth of a word is usually a boundary rise, not emphasis.
        late_peak.append(bool(values.size) and int(np.argmax(values)) >= 0.8 * (values.size - 1))

    rates = [
        (w.end - w.start) / max(1, len(_normalise(w.text))) for w in words if _normalise(w.text)
    ]
    mean_rate = float(np.mean(rates)) if rates else 0.0

    scores: list[float | None] = []
    for phrase_first, phrase_last, _ in phrases:
        _, phrase_values = _voiced_semitones(
            transcript.pitch, reference, words[phrase_first].start, words[phrase_last].end
        )
        baseline = float(np.median(phrase_values)) if phrase_values.size else 0.0
        for index in range(phrase_first, phrase_last + 1):
            peak = peaks[index]
            if peak is None:
                scores.append(None)
                continue
            word = words[index]
            length = max(1, len(_normalise(word.text)))
            lengthening = 0.0
            if mean_rate > 0:
                lengthening = max(0.0, ((word.end - word.start) / length) / mean_rate - 1.0)
            scores.append(peak - baseline + cfg.lengthening_weight * lengthening)

    accented: dict[int, str] = {}
    for index, score in enumerate(scores):
        if score is None:
            continue
        threshold = cfg.accent_threshold
        if _is_function_word(words[index]):
            threshold += cfg.emphasis_margin
        if score >= threshold:
            accented[index] = "accent"

    valid = [(s, i) for i, s in enumerate(scores) if s is not None]
    if len(valid) >= 2:
        ranked = sorted(valid, reverse=True)
        (best, best_index), (second, _) = ranked[0], ranked[1]
        if (
            best_index in accented
            and not late_peak[best_index]
            and best - second >= cfg.emphasis_margin
        ):
            accented[best_index] = "emphasis"

    for index, label in sorted(accented.items()):
        word = words[index]
        events.append(ProsodicEvent("accent", label, word.start, word.end))

    # 3. Nuclear tones.
    for phrase_first, phrase_last, _ in phrases:
        span = range(phrase_first, phrase_last + 1)
        nucleus = next((i for i in reversed(span) if i in accented), None)
        if nucleus is None:
            nucleus = next((i for i in reversed(span) if not _is_function_word(words[i])), None)
        if nucleus is None:
            continue
        _, values = _voiced_semitones(
            transcript.pitch, reference, words[nucleus].start, words[phrase_last].end
        )
        if values.size < 3:
            continue
        tone = classify_tone(values, threshold=cfg.tone_threshold)
        events.append(ProsodicEvent("tone", tone, words[nucleus].start, words[nucleus].end))

    return _with_events(transcript, kept + tuple(events))


def _with_events(transcript: Transcript, events: tuple[ProsodicEvent, ...]) -> Transcript:
    ordered = tuple(sorted(events, key=lambda e: (e.start, e.end, e.kind, e.label)))
    return Transcript(
        audio=transcript.audio,
        words=transcript.words,
        pitch=transcript.pitch,
        pauses=transcript.pauses,
        events=ordered,
        language=transcript.language,
        version=transcript.version,
    )
