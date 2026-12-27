"""Tests for the benchmark harness, using fake models and hand-made transcripts."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from prosodic_transcription.bench.__main__ import main as bench_main
from prosodic_transcription.bench.conditions import render_condition
from prosodic_transcription.bench.items import Item, load_manifest, load_mustard, load_stresstest
from prosodic_transcription.bench.prompts import NOTATION_KEY, build_prompt, parse_answer
from prosodic_transcription.bench.run import (
    read_jsonl,
    run_audio,
    run_text,
    summarise,
    summary_markdown,
    transcribe_items,
    write_jsonl,
)
from prosodic_transcription.bench.scoring import accuracy, bootstrap_ci, mcnemar_p
from prosodic_transcription.model import AudioInfo, Pause, ProsodicEvent, Transcript, Word

_AUDIO = AudioInfo(duration=2.0, sample_rate=16000)


def _transcript() -> Transcript:
    return Transcript(
        audio=_AUDIO,
        words=(Word("You're", 0.1, 0.3), Word("leaving", 0.3, 0.7), Word("now?", 1.0, 1.3)),
        pauses=(Pause(0.7, 1.0),),
        events=(
            ProsodicEvent("accent", "accent", 0.3, 0.7),
            ProsodicEvent("tone", "rise", 1.0, 1.3),
            ProsodicEvent("boundary", "major", 1.3, 1.3),
        ),
    )


def _item(label: str = "question") -> Item:
    return Item(id="a1", task="sentence_type", audio="a1.wav", label=label)


def test_item_validation() -> None:
    with pytest.raises(ValueError, match="Unknown task"):
        Item(id="x", task="emotion", audio="x.wav", label="happy")
    with pytest.raises(ValueError, match="not valid"):
        Item(id="x", task="sarcasm", audio="x.wav", label="maybe")
    with pytest.raises(ValueError, match="two meanings"):
        Item(id="x", task="stress_reasoning", audio="x.wav", label="1", meanings=("a",))


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("plain", "You're leaving now"),
        ("whisper", "You're leaving now?"),
        ("annotated", "You're \u02c8leaving (..) \u2197now \u2016"),
        ("annotated_accents", "You're \u02c8leaving now"),
        ("annotated_tones", "You're leaving \u2197now \u2016"),
        ("annotated_pauses", "You're leaving (..) now"),
    ],
)
def test_render_condition(condition: str, expected: str) -> None:
    assert render_condition(_item(), _transcript(), condition) == expected


def test_oracle_marks_gold_stress_and_needs_labels() -> None:
    item = Item(
        id="s1",
        task="stress_reasoning",
        audio="s1.wav",
        label="2",
        meanings=("not someone else", "not later"),
        stressed_words=("now",),
    )
    assert render_condition(item, _transcript(), "oracle") == "You're leaving \"now"
    with pytest.raises(ValueError, match="gold labels"):
        render_condition(_item(), _transcript(), "oracle")
    with pytest.raises(ValueError, match="Unknown condition"):
        render_condition(_item(), _transcript(), "video")


def test_prompts_include_key_only_for_annotated_conditions() -> None:
    plain = build_prompt(_item(), "plain", "You're leaving now")
    annotated = build_prompt(_item(), "annotated", "You're \u2197now")
    audio = build_prompt(_item(), "audio")
    assert NOTATION_KEY not in plain
    assert NOTATION_KEY in annotated
    assert audio.startswith("Listen to the recording.")
    assert "statement or question" in plain
    with pytest.raises(ValueError):
        build_prompt(_item(), "plain")

    sarcasm = Item(id="m", task="sarcasm", audio="m.wav", label="yes", context=("A: hi",))
    assert build_prompt(sarcasm, "plain", "Great").startswith("Preceding dialogue:\nA: hi")


@pytest.mark.parametrize(
    ("task", "output", "expected"),
    [
        ("sentence_type", "Question.", "question"),
        ("sentence_type", "It is a STATEMENT", "statement"),
        ("stress_reasoning", "2", "2"),
        ("stress_reasoning", "Answer: 1.", "1"),
        ("sarcasm", "Yes, clearly", "yes"),
        ("sarcasm", "unsure", None),
    ],
)
def test_parse_answer(task: str, output: str, expected: str | None) -> None:
    assert parse_answer(task, output) == expected


def test_scoring() -> None:
    assert accuracy([True, False, True, True]) == 0.75
    lo, hi = bootstrap_ci([True] * 8 + [False] * 2)
    assert 0.0 <= lo <= 0.8 <= hi <= 1.0
    assert mcnemar_p([True] * 10, [True] * 10) == 1.0
    assert mcnemar_p([True] * 10, [False] * 10) == pytest.approx(2 / 2**10)
    with pytest.raises(ValueError):
        accuracy([])


class _EchoTextModel:
    name = "fake-text"

    def generate(self, prompt: str) -> str:
        return "question" if "\u2197" in prompt else "statement"


class _AudioModel:
    name = "fake-audio"

    def generate(self, prompt: str, audio_path: str) -> str:
        return "statement"


def test_run_summarise_and_jsonl(tmp_path: Path) -> None:
    items = [
        _item("question"),
        Item(id="a2", task="sentence_type", audio="a2.wav", label="question"),
    ]
    transcripts = {"a1": _transcript(), "a2": _transcript()}
    records = run_text(items, transcripts, ["plain", "annotated", "oracle"], _EchoTextModel())
    records += run_audio(items, _AudioModel())
    assert {(r["condition"], r["correct"]) for r in records} == {
        ("plain", False),
        ("annotated", True),
        ("audio", False),
    }

    out = tmp_path / "r.jsonl"
    write_jsonl(records, out)
    rows = summarise(read_jsonl(out))
    by_condition = {r["condition"]: r for r in rows}
    assert by_condition["annotated"]["accuracy"] == 1.0
    assert by_condition["plain"]["accuracy"] == 0.0
    assert by_condition["annotated"]["p_vs_baseline"] == pytest.approx(0.5)
    table = summary_markdown(rows)
    assert table.startswith("| Task |")
    assert "| sentence_type | fake-text | annotated | 2 | 1.000 |" in table


def test_transcribe_items_caches(tmp_path: Path) -> None:
    calls: list[str] = []

    def transcriber(item: Item) -> Transcript:
        calls.append(item.id)
        return _transcript()

    items = [_item()]
    first = transcribe_items(items, transcriber, tmp_path)
    second = transcribe_items(items, transcriber, tmp_path)
    assert calls == ["a1"]
    assert first["a1"].to_dict() == second["a1"].to_dict()


def test_loaders(tmp_path: Path) -> None:
    manifest = tmp_path / "ivie.csv"
    manifest.write_text("id,audio,label,text\nq1,clips/q1.wav,Question,you're leaving\n")
    (item,) = load_manifest(manifest)
    assert item.label == "question"
    assert item.audio == str(tmp_path / "clips" / "q1.wav")

    rows = [
        {
            "transcription_id": "t7",
            "transcription": "I didn't take it",
            "audio": {"array": np.zeros(1600), "sampling_rate": 16000},
            "possible_answers": ["someone else did", "I borrowed it"],
            "label": 1,
            "stress_pattern": {"words": ["take"], "binary": [0, 0, 1, 0]},
        }
    ]
    (stress,) = load_stresstest(rows, tmp_path / "st")
    assert stress.label == "2"
    assert stress.stressed_words == ("take",)
    assert sf.info(stress.audio).samplerate == 16000

    raw = io.BytesIO()
    sf.write(raw, np.zeros((1600, 2)), 16000, format="WAV")
    rows[0]["audio"] = {"bytes": raw.getvalue(), "path": None}
    (stress,) = load_stresstest(rows, tmp_path / "raw")
    assert sf.info(stress.audio).samplerate == 16000
    assert sf.info(stress.audio).channels == 1

    data = {
        "1_60": {
            "utterance": "Oh, great.",
            "speaker": "CHANDLER",
            "context": ["It broke."],
            "context_speakers": ["ROSS"],
            "show": "FRIENDS",
            "sarcasm": True,
        }
    }
    path = tmp_path / "sarcasm_data.json"
    path.write_text(json.dumps(data))
    (mustard,) = load_mustard(path, tmp_path / "wav")
    assert mustard.label == "yes"
    assert mustard.context == ("ROSS: It broke.",)


def test_summarise_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "r.jsonl"
    write_jsonl(run_text([_item()], {"a1": _transcript()}, ["plain"], _EchoTextModel()), out)
    assert bench_main(["summarise", str(out)]) == 0
    assert "| sentence_type | fake-text | plain | 1 |" in capsys.readouterr().out
