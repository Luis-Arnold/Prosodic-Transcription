"""Tests for the prosodic transcript JSON Schema and validator."""

from __future__ import annotations

from typing import Any

import pytest
from jsonschema import Draft202012Validator

from prosodic_transcription import (
    AudioInfo,
    Pause,
    PitchPoint,
    ProsodicEvent,
    Transcript,
    Word,
)
from prosodic_transcription.validation import load_schema, validate_transcript


def _full_transcript_dict() -> dict[str, Any]:
    """Return a valid dictionary produced by a full Transcript.to_dict()."""
    transcript = Transcript(
        audio=AudioInfo(duration=3.25, sample_rate=16000, source="sample.wav"),
        words=[
            Word(text="hello", start=0.1, end=0.5, confidence=0.95),
            Word(text="world", start=0.8, end=1.3, confidence=None),
            Word(text="today", start=1.5, end=2.0, confidence=1.0),
        ],
        pitch=[
            PitchPoint(time=0.0, hz=None),
            PitchPoint(time=0.2, hz=180.5),
        ],
        pauses=[
            Pause(start=0.5, end=0.8),
            Pause(start=1.3, end=1.5),
        ],
        events=[
            ProsodicEvent(kind="accent", label="H*", start=0.1, end=0.5, confidence=0.8),
            ProsodicEvent(kind="boundary", label="L-L%", start=2.0, end=2.0, confidence=None),
        ],
        language="en",
        version="0.1-draft",
    )
    return transcript.to_dict()


def test_schema_passes_draft_2020_12_check() -> None:
    schema = load_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    Draft202012Validator.check_schema(schema)


def test_schema_structure_constraints_and_descriptions() -> None:
    schema = load_schema()

    assert schema["additionalProperties"] is False
    assert schema["properties"]["version"]["const"] == "0.1-draft"

    # Every top-level property has a description.
    for prop_name, prop_schema in schema["properties"].items():
        assert prop_schema.get("description"), f"missing description for {prop_name}"

    # Every object definition forbids additional properties and documents every field.
    for def_name, def_schema in schema["$defs"].items():
        assert def_schema["additionalProperties"] is False, f"{def_name} allows extra keys"
        for prop_name, prop_schema in def_schema["properties"].items():
            assert prop_schema.get("description"), f"missing description for {def_name}.{prop_name}"

    # kind and label remain unrestricted strings noting the undecided category set.
    event_props = schema["$defs"]["ProsodicEvent"]["properties"]
    for field in ("kind", "label"):
        assert event_props[field]["type"] == "string"
        assert "enum" not in event_props[field]
        assert "const" not in event_props[field]
        assert "pattern" not in event_props[field]
        assert "not decided" in event_props[field]["description"].lower()


def test_valid_full_and_minimal_transcripts() -> None:
    assert validate_transcript(_full_transcript_dict()) == []

    minimal = Transcript(audio=AudioInfo(duration=0.0, sample_rate=8000, source=None)).to_dict()
    assert validate_transcript(minimal) == []


def test_missing_key_at_root_and_nested() -> None:
    missing_root = _full_transcript_dict()
    del missing_root["audio"]
    errors = validate_transcript(missing_root)
    assert len(errors) == 1
    assert errors[0].startswith("(root): ")
    assert "'audio'" in errors[0]

    missing_nested = _full_transcript_dict()
    del missing_nested["words"][1]["text"]
    errors = validate_transcript(missing_nested)
    assert len(errors) == 1
    assert errors[0].startswith("words[1]: ")
    assert "'text'" in errors[0]

    # Nullable keys from to_dict() are still required keys.
    missing_nullable = _full_transcript_dict()
    del missing_nullable["audio"]["source"]
    errors = validate_transcript(missing_nullable)
    assert len(errors) == 1
    assert errors[0].startswith("audio: ")
    assert "'source'" in errors[0]


def test_extra_key_at_every_level() -> None:
    extra_root = _full_transcript_dict()
    extra_root["unexpected"] = True
    errors = validate_transcript(extra_root)
    assert len(errors) == 1
    assert errors[0].startswith("(root): ")
    assert "unexpected" in errors[0]

    extra_audio = _full_transcript_dict()
    extra_audio["audio"]["channels"] = 1
    errors = validate_transcript(extra_audio)
    assert len(errors) == 1
    assert errors[0].startswith("audio: ")
    assert "channels" in errors[0]

    extra_word = _full_transcript_dict()
    extra_word["words"][0]["speaker"] = "A"
    errors = validate_transcript(extra_word)
    assert len(errors) == 1
    assert errors[0].startswith("words[0]: ")
    assert "speaker" in errors[0]

    extra_pitch = _full_transcript_dict()
    extra_pitch["pitch"][0]["voiced"] = False
    errors = validate_transcript(extra_pitch)
    assert len(errors) == 1
    assert errors[0].startswith("pitch[0]: ")
    assert "voiced" in errors[0]

    extra_pause = _full_transcript_dict()
    extra_pause["pauses"][0]["duration"] = 0.3
    errors = validate_transcript(extra_pause)
    assert len(errors) == 1
    assert errors[0].startswith("pauses[0]: ")
    assert "duration" in errors[0]

    extra_event = _full_transcript_dict()
    extra_event["events"][0]["tier"] = 1
    errors = validate_transcript(extra_event)
    assert len(errors) == 1
    assert errors[0].startswith("events[0]: ")
    assert "tier" in errors[0]


def test_wrong_types_and_version_constant() -> None:
    bad_rate_type = _full_transcript_dict()
    bad_rate_type["audio"]["sample_rate"] = 16000.5
    errors = validate_transcript(bad_rate_type)
    assert len(errors) == 1
    assert errors[0].startswith("audio.sample_rate: ")

    bad_bool_rate = _full_transcript_dict()
    bad_bool_rate["audio"]["sample_rate"] = True
    errors = validate_transcript(bad_bool_rate)
    assert len(errors) == 1
    assert errors[0].startswith("audio.sample_rate: ")

    bad_version = _full_transcript_dict()
    bad_version["version"] = "0.2-draft"
    errors = validate_transcript(bad_version)
    assert len(errors) == 1
    assert errors[0].startswith("version: ")

    bad_root = validate_transcript(["not", "an", "object"])  # type: ignore[arg-type]
    assert len(bad_root) == 1
    assert bad_root[0].startswith("(root): ")


def test_confidence_out_of_range() -> None:
    data = _full_transcript_dict()
    data["words"][0]["confidence"] = 1.5
    errors = validate_transcript(data)
    assert len(errors) == 1
    assert errors[0].startswith("words[0].confidence: ")
    assert "1.5" in errors[0]

    data_event = _full_transcript_dict()
    data_event["events"][0]["confidence"] = -0.1
    errors = validate_transcript(data_event)
    assert len(errors) == 1
    assert errors[0].startswith("events[0].confidence: ")


@pytest.mark.parametrize(
    ("mutator", "expected_prefix"),
    [
        (lambda d: d["audio"].__setitem__("duration", -0.1), "audio.duration: "),
        (lambda d: d["audio"].__setitem__("sample_rate", 0), "audio.sample_rate: "),
        (lambda d: d["words"][0].__setitem__("start", -1.0), "words[0].start: "),
        (lambda d: d["pitch"][0].__setitem__("time", -0.5), "pitch[0].time: "),
        (lambda d: d["pitch"][1].__setitem__("hz", 0), "pitch[1].hz: "),
        (lambda d: d["pitch"][1].__setitem__("hz", -120.0), "pitch[1].hz: "),
        (lambda d: d["pauses"][0].__setitem__("start", -0.2), "pauses[0].start: "),
        (lambda d: d["events"][0].__setitem__("start", -0.2), "events[0].start: "),
    ],
)
def test_numeric_limits(mutator: Any, expected_prefix: str) -> None:
    data = _full_transcript_dict()
    mutator(data)
    errors = validate_transcript(data)
    assert any(err.startswith(expected_prefix) for err in errors)


def test_end_earlier_than_start_for_words_pauses_and_events() -> None:
    bad_word = _full_transcript_dict()
    bad_word["words"][2]["start"] = 2.5
    bad_word["words"][2]["end"] = 2.0
    assert validate_transcript(bad_word) == ["words[2].end: must not be earlier than start"]

    bad_pause = _full_transcript_dict()
    bad_pause["pauses"][0]["start"] = 1.0
    bad_pause["pauses"][0]["end"] = 0.5
    assert validate_transcript(bad_pause) == ["pauses[0].end: must not be earlier than start"]

    bad_event = _full_transcript_dict()
    bad_event["events"][1]["start"] = 2.2
    bad_event["events"][1]["end"] = 1.9
    assert validate_transcript(bad_event) == ["events[1].end: must not be earlier than start"]


def test_several_problems_reported_at_once_and_sorted() -> None:
    data = _full_transcript_dict()
    data["extra_root"] = 123
    data["version"] = "9.9"
    data["audio"]["sample_rate"] = 0
    data["pitch"][1]["hz"] = 0.0
    data["pauses"][1]["start"] = 2.0
    data["pauses"][1]["end"] = 1.0
    data["events"][0]["start"] = 0.9
    data["events"][0]["end"] = 0.4
    data["words"][0]["confidence"] = 1.5
    data["words"][2]["start"] = -0.5

    errors = validate_transcript(data)
    locations = [error.split(": ", 1)[0] for error in errors]

    assert locations == [
        "(root)",
        "audio.sample_rate",
        "events[0].end",
        "pauses[1].end",
        "pitch[1].hz",
        "version",
        "words[0].confidence",
        "words[2].start",
    ]
    assert "events[0].end: must not be earlier than start" in errors
    assert "pauses[1].end: must not be earlier than start" in errors


def test_sorting_orders_array_indices_numerically() -> None:
    data = _full_transcript_dict()
    data["words"] = [
        {"text": f"w{i}", "start": float(i), "end": float(i) + 0.5, "confidence": None}
        for i in range(12)
    ]
    data["words"][10]["confidence"] = 1.5
    data["words"][2]["confidence"] = 1.5

    errors = validate_transcript(data)
    locations = [error.split(": ", 1)[0] for error in errors]
    assert locations == ["words[2].confidence", "words[10].confidence"]
