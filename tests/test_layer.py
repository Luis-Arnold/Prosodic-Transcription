"""Tests for the prosody layer aligned to plain text."""

import json

import numpy as np
import pytest

from prosodic_transcription.layer import SpeakerReference, build_layer, count_syllables
from prosodic_transcription.model import AudioInfo, Pause, PitchPoint, Transcript, Word

RATE = 1000


def _recording(pitches=(100.0, 100.0, 200.0), levels=(0.1, 0.1, 0.4)):
    """Three half-second words, with a half-second pause after the second."""
    texts = ("you", "are", "Leaving.")
    spans = [(0.0, 0.5), (0.5, 1.0), (1.5, 2.0)]
    samples = np.zeros(2 * RATE)
    pitch = []
    for (start, end), hz, level in zip(spans, pitches, levels, strict=True):
        samples[int(start * RATE) : int(end * RATE)] = level
        pitch += [PitchPoint(float(t), hz) for t in np.arange(start + 0.01, end - 0.005, 0.01)]
    transcript = Transcript(
        audio=AudioInfo(2.0, RATE),
        words=tuple(Word(t, s, e) for t, (s, e) in zip(texts, spans, strict=True)),
        pitch=tuple(pitch),
        pauses=(Pause(1.0, 1.5),),
    )
    return transcript, samples


def test_words_keep_their_text_and_get_relative_categories():
    layer = build_layer(*_recording())
    assert layer.text == "you are Leaving"
    assert [w.height for w in layer.words] == ["mid", "mid", "very high"]
    assert layer.words[2].pitch_st == pytest.approx(12.0)
    assert layer.words[2].loudness == "loud"
    assert layer.words[2].level_db - layer.words[0].level_db == pytest.approx(12.04, abs=0.01)
    assert [w.pause_after for w in layer.words] == [0.0, 0.5, 0.0]


def test_speaker_reference_shows_a_raised_voice_that_the_recording_alone_hides():
    transcript, samples = _recording(pitches=(200.0,) * 3, levels=(0.4,) * 3)
    usual = SpeakerReference(pitch_hz=100.0, level_db=-20.0, syllable_seconds=0.5)
    assert {w.height for w in build_layer(transcript, samples).words} == {"mid"}
    layer = build_layer(transcript, samples, reference=usual)
    assert {w.height for w in layer.words} == {"very high"}
    assert {w.loudness for w in layer.words} == {"very loud"}


def test_table_rows_are_aligned_with_the_words():
    lines = build_layer(*_recording()).to_table().splitlines()
    assert [line.split()[0] for line in lines] == [
        "text",
        "stress",
        "height",
        "movement",
        "length",
        "loudness",
        "pause",
    ]
    column = lines[0].index("Leaving")
    assert lines[2][column:].strip() == "^^"
    assert lines[6].split() == ["pause", "-", "0.5s", "-"]


def test_dictionary_is_json_with_text_categories_and_measurements():
    data = json.loads(json.dumps(build_layer(*_recording()).to_dict()))
    assert data["text"] == "you are Leaving"
    assert data["words"][2]["height"] == "very high"
    assert data["reference"]["pitch_hz"] == pytest.approx(100.0)


def test_unvoiced_word_has_no_pitch_categories():
    transcript, samples = _recording(pitches=(100.0, None, 100.0))
    word = build_layer(transcript, samples).words[1]
    assert (word.height, word.movement, word.pitch_st) == (None, None, None)


def test_nothing_to_measure_returns_none():
    empty = Transcript(audio=AudioInfo(1.0, RATE))
    assert build_layer(empty, np.zeros(RATE)) is None


def test_average_reference_is_the_median():
    refs = [SpeakerReference(hz, -20.0, 0.2) for hz in (100.0, 110.0, 300.0)]
    assert SpeakerReference.average(refs).pitch_hz == 110.0
    with pytest.raises(ValueError):
        SpeakerReference.average([])


@pytest.mark.parametrize(
    ("word", "count"),
    [
        ("jacket", 2),
        ("exactly", 3),
        ("cold", 1),
        ("happened", 2),
        ("tomorrow", 3),
        ("a", 1),
        ("I", 1),
    ],
)
def test_count_syllables(word, count):
    assert count_syllables(word) == count
