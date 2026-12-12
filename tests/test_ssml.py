"""Tests for SSML 1.1 export."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from prosodic_transcription.model import (
    AudioInfo,
    Pause,
    PitchPoint,
    ProsodicEvent,
    Transcript,
    Word,
)
from prosodic_transcription.ssml import SSML_NAMESPACE, to_ssml

XML_LANG_ATTR = "{http://www.w3.org/XML/1998/namespace}lang"
_AUDIO = AudioInfo(duration=5.0, sample_rate=16000)


def test_empty_transcript() -> None:
    transcript = Transcript(audio=_AUDIO, language="en")
    result = to_ssml(transcript)

    assert (
        result
        == '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en" />'
    )
    parsed = ET.fromstring(result)
    assert parsed.tag == f"{{{SSML_NAMESPACE}}}speak"
    assert parsed.attrib["version"] == "1.1"
    assert parsed.attrib[XML_LANG_ATTR] == "en"
    assert list(parsed) == []
    assert parsed.text is None


def test_plain_words() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="hello", start=0.1, end=0.5),
            Word(text="bright", start=0.6, end=1.0),
            Word(text="world", start=1.1, end=1.5),
        ],
        language="en-US",
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        "hello bright world"
        "</speak>"
    )
    parsed = ET.fromstring(result)
    assert parsed.text == "hello bright world"


def test_words_sorted_by_start_time() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="third", start=1.2, end=1.6),
            Word(text="first", start=0.1, end=0.4),
            Word(text="second", start=0.5, end=1.0),
        ],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        "first second third"
        "</speak>"
    )


def test_one_pause_in_the_middle() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="hello", start=0.0, end=0.5),
            Word(text="world", start=1.0, end=1.5),
        ],
        pauses=[Pause(start=0.5, end=0.9506)],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        'hello <break time="451ms" /> world'
        "</speak>"
    )
    parsed = ET.fromstring(result)
    assert len(parsed) == 1
    assert parsed[0].tag == f"{{{SSML_NAMESPACE}}}break"
    assert parsed[0].attrib == {"time": "451ms"}


def test_pause_at_start_and_end() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="hello", start=0.5, end=1.0),
            Word(text="world", start=1.1, end=1.6),
        ],
        pauses=[
            Pause(start=0.0, end=0.3),
            Pause(start=1.6, end=2.2),
        ],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        '<break time="300ms" /> hello world <break time="600ms" />'
        "</speak>"
    )
    parsed = ET.fromstring(result)
    assert [child.attrib["time"] for child in parsed] == ["300ms", "600ms"]


def test_pause_midpoint_equal_to_word_start_placed_before_word() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="one", start=0.0, end=0.4),
            Word(text="two", start=1.0, end=1.5),
        ],
        pauses=[Pause(start=0.8, end=1.2)],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        'one <break time="400ms" /> two'
        "</speak>"
    )


def test_one_accented_word() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="really", start=0.0, end=0.5),
            Word(text="good", start=0.6, end=1.0),
        ],
        events=[ProsodicEvent(kind="accent", label="H*", start=0.1, end=0.4)],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        '<emphasis level="moderate">really</emphasis> good'
        "</speak>"
    )
    parsed = ET.fromstring(result)
    assert len(parsed) == 1
    assert parsed[0].tag == f"{{{SSML_NAMESPACE}}}emphasis"
    assert parsed[0].attrib == {"level": "moderate"}
    assert parsed[0].text == "really"


def test_two_accents_on_same_word() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="very", start=0.0, end=0.4),
            Word(text="important", start=0.5, end=1.2),
            Word(text="news", start=1.3, end=1.8),
        ],
        events=[
            ProsodicEvent(kind="accent", label="H*", start=0.5, end=0.8),
            ProsodicEvent(kind="accent", label="L+H*", start=0.8, end=1.1),
        ],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        'very <emphasis level="moderate">important</emphasis> news'
        "</speak>"
    )
    parsed = ET.fromstring(result)
    assert len(parsed) == 1
    assert parsed[0].text == "important"


def test_accent_midpoint_boundaries() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="start_hit", start=1.0, end=1.5),
            Word(text="end_miss", start=2.0, end=2.5),
        ],
        events=[
            # Midpoint is 1.0 == start of "start_hit" (included).
            ProsodicEvent(kind="accent", label="H*", start=0.9, end=1.1),
            # Midpoint is 2.5 == end of "end_miss" (excluded).
            ProsodicEvent(kind="accent", label="H*", start=2.4, end=2.6),
        ],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        '<emphasis level="moderate">start_hit</emphasis> end_miss'
        "</speak>"
    )


def test_other_events_and_pitch_are_omitted() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="hello", start=0.0, end=0.5),
            Word(text="world", start=0.6, end=1.0),
        ],
        pitch=[
            PitchPoint(time=0.1, hz=150.0),
            PitchPoint(time=0.2, hz=None),
            PitchPoint(time=0.7, hz=210.5),
        ],
        events=[
            ProsodicEvent(kind="boundary", label="H%", start=0.8, end=1.0),
            ProsodicEvent(kind="tone", label="rise", start=0.1, end=0.4),
        ],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        "hello world"
        "</speak>"
    )


def test_xml_escaping_and_non_ascii_parse() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        words=[
            Word(text="<b>", start=0.0, end=0.4),
            Word(text="R&D", start=0.5, end=0.9),
            Word(text="café", start=1.0, end=1.4),
            Word(text="こんにちは", start=1.5, end=2.0),
        ],
        events=[ProsodicEvent(kind="accent", label="H*", start=0.5, end=0.9)],
        language="fr",
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="fr">'
        '&lt;b&gt; <emphasis level="moderate">R&amp;D</emphasis> café こんにちは'
        "</speak>"
    )
    parsed = ET.fromstring(result)
    assert parsed.attrib[XML_LANG_ATTR] == "fr"
    assert parsed.text == "<b> "
    assert len(parsed) == 1
    assert parsed[0].text == "R&D"
    assert parsed[0].tail == " café こんにちは"


def test_pause_only_transcript() -> None:
    transcript = Transcript(
        audio=_AUDIO,
        pauses=[Pause(start=0.2, end=0.7)],
    )
    result = to_ssml(transcript)

    assert result == (
        '<speak version="1.1" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en">'
        '<break time="500ms" />'
        "</speak>"
    )
    parsed = ET.fromstring(result)
    assert len(parsed) == 1
    assert parsed[0].attrib == {"time": "500ms"}


def test_docstring_documents_lossy_export() -> None:
    doc = (to_ssml.__doc__ or "").lower()
    assert "pitch" in doc
    assert "los" in doc
