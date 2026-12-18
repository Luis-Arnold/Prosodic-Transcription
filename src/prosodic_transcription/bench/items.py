"""Benchmark items and dataset loaders.

Loaders read data the user has obtained under each dataset's own terms. No audio
is redistributed with this repository; result files carry item IDs only.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "TASKS",
    "Item",
    "load_manifest",
    "load_mustard",
    "load_stresstest",
]

#: Supported tasks and the answer options each one offers.
TASKS: dict[str, tuple[str, ...]] = {
    "sentence_type": ("statement", "question"),
    "stress_reasoning": ("1", "2"),
    "sarcasm": ("no", "yes"),
}


@dataclass(frozen=True)
class Item:
    """One benchmark item.

    ``audio`` is a path to a WAV/FLAC file. ``reference_text`` is the dataset's own
    transcript, used only as a fallback when no speech recogniser is run.
    ``meanings`` holds the two candidate interpretations for ``stress_reasoning``.
    ``stressed_words`` holds gold stress labels (``stress_reasoning`` only) and is
    used for the oracle condition. ``context`` holds preceding dialogue turns for
    ``sarcasm``.
    """

    id: str
    task: str
    audio: str
    label: str
    reference_text: str = ""
    meanings: tuple[str, ...] = ()
    stressed_words: tuple[str, ...] = ()
    context: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"Unknown task {self.task!r}; expected one of {sorted(TASKS)}")
        if self.label not in TASKS[self.task]:
            raise ValueError(
                f"Label {self.label!r} is not valid for task {self.task!r}; "
                f"expected one of {TASKS[self.task]}"
            )
        if self.task == "stress_reasoning" and len(self.meanings) != 2:
            raise ValueError(f"Item {self.id!r}: stress_reasoning needs exactly two meanings")


def load_manifest(path: str | Path, *, task: str = "sentence_type") -> list[Item]:
    """Load items from a CSV manifest with columns ``id,audio,label[,text]``.

    Relative audio paths are resolved against the manifest's directory. This is the
    loader for IViE: list the read declaratives and the declarative questions
    (questions without syntactic markers) with labels ``statement`` and ``question``.
    """
    manifest = Path(path)
    base = manifest.parent
    items: list[Item] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            audio = Path(row["audio"])
            if not audio.is_absolute():
                audio = base / audio
            items.append(
                Item(
                    id=row["id"],
                    task=task,
                    audio=str(audio),
                    label=row["label"].strip().lower(),
                    reference_text=row.get("text", "") or "",
                )
            )
    return items


def load_stresstest(rows: Iterable[Mapping[str, Any]], audio_dir: str | Path) -> list[Item]:
    """Convert StressTest rows into items, writing each clip to ``audio_dir``.

    ``rows`` is the ``test`` split as loaded with
    ``datasets.load_dataset("slprl/StressTest", split="test")`` and cast to 16 kHz.
    Each row has ``transcription_id``, ``transcription``, ``audio``,
    ``possible_answers``, ``label`` and ``stress_pattern``.
    """
    import soundfile as sf

    out = Path(audio_dir)
    out.mkdir(parents=True, exist_ok=True)
    items: list[Item] = []
    for index, row in enumerate(rows):
        item_id = f"{row['transcription_id']}-{index}"
        audio = row["audio"]
        path = out / f"{item_id}.wav"
        if not path.exists():
            sf.write(path, audio["array"], audio["sampling_rate"])
        items.append(
            Item(
                id=item_id,
                task="stress_reasoning",
                audio=str(path),
                label=str(int(row["label"]) + 1),
                reference_text=row["transcription"],
                meanings=tuple(row["possible_answers"]),
                stressed_words=tuple(row["stress_pattern"]["words"]),
            )
        )
    return items


def load_mustard(annotations: str | Path, audio_dir: str | Path) -> list[Item]:
    """Load MUStARD items from ``sarcasm_data.json`` and a folder of ``<id>.wav`` files.

    Extract the audio of each utterance clip first, for example with
    ``ffmpeg -i utterances_final/<id>.mp4 -ac 1 -ar 16000 <id>.wav``. The clips are
    copyrighted broadcast material: use them for evaluation only and never commit
    or publish them.
    """
    data = json.loads(Path(annotations).read_text(encoding="utf-8"))
    base = Path(audio_dir)
    items: list[Item] = []
    for item_id, entry in data.items():
        speakers = entry.get("context_speakers") or []
        lines = entry.get("context") or []
        context = tuple(
            f"{speaker}: {line}" for speaker, line in zip(speakers, lines, strict=False)
        )
        items.append(
            Item(
                id=str(item_id),
                task="sarcasm",
                audio=str(base / f"{item_id}.wav"),
                label="yes" if entry["sarcasm"] else "no",
                reference_text=entry["utterance"],
                context=context,
                metadata={"speaker": entry.get("speaker"), "show": entry.get("show")},
            )
        )
    return items


def iter_ids(items: Iterable[Item]) -> Iterator[str]:
    """Yield item IDs, for publishing item lists without any audio."""
    for item in items:
        yield item.id
