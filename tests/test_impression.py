"""Tests for the small model that says how an utterance sounds."""

import numpy as np
import pytest

from prosodic_transcription.impression import Impression, judge, judge_recording
from prosodic_transcription.layer import SpeakerReference, build_layer
from prosodic_transcription.model import AudioInfo, PitchPoint, Transcript, Word

RATE = 1000
USUAL = SpeakerReference(pitch_hz=150.0, level_db=-20.0, syllable_seconds=0.2)


def _speech(count, hz, level):
    """One-word utterances of 0.4 s, each followed by 0.8 s of silence."""
    samples = np.zeros(int(count * 1.2 * RATE))
    words, pitch = [], []
    for index in range(count):
        start = index * 1.2
        words.append(Word("jacket", start, start + 0.4))
        samples[int(start * RATE) : int((start + 0.4) * RATE)] = level
        pitch += [
            PitchPoint(float(t), hz + 100.0 * (t - start))
            for t in np.arange(start + 0.01, start + 0.39, 0.01)
        ]
    audio = AudioInfo(len(samples) / RATE, RATE)
    return Transcript(audio=audio, words=tuple(words), pitch=tuple(pitch)), samples


@pytest.mark.parametrize(
    ("probabilities", "statement"),
    [
        ({"angry": 0.6, "sad": 0.3, "happy": 0.1}, "sounds angry"),
        ({"angry": 0.45, "sad": 0.1, "happy": 0.45}, "sounds angry or happy"),
        ({"angry": 0.3, "sad": 0.2, "happy": 0.25, "neutral": 0.25}, "no clear emotion"),
    ],
)
def test_statement_admits_doubt(probabilities, statement):
    assert Impression(probabilities).statement == statement


def test_loud_and_soft_speech_are_told_apart():
    loud = judge(build_layer(*_speech(1, 190.0, 0.4), reference=USUAL)).probabilities
    soft = judge(build_layer(*_speech(1, 130.0, 0.02), reference=USUAL)).probabilities
    assert loud["angry"] > loud["sad"]
    assert soft["sad"] > soft["angry"]


def test_recording_is_split_into_utterances_when_it_can_serve_as_reference():
    judged = judge_recording(*_speech(3, 150.0, 0.1))
    assert [round(u.start, 1) for u in judged] == [0.0, 1.2, 2.4]
    assert sum(judged[0].impression.probabilities.values()) == pytest.approx(1.0)


def test_short_recording_needs_a_reference():
    transcript, samples = _speech(1, 150.0, 0.1)
    assert judge_recording(transcript, samples) == []
    assert len(judge_recording(transcript, samples, reference=USUAL)) == 1
