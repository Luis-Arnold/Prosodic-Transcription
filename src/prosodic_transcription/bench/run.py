"""Run the benchmark and summarise results."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from prosodic_transcription.bench.backends import AudioModel, TextModel
from prosodic_transcription.bench.conditions import render_condition
from prosodic_transcription.bench.items import Item
from prosodic_transcription.bench.prompts import build_prompt, parse_answer
from prosodic_transcription.bench.scoring import accuracy, bootstrap_ci, mcnemar_p
from prosodic_transcription.model import Transcript

__all__ = [
    "read_jsonl",
    "run_audio",
    "run_text",
    "summarise",
    "summary_markdown",
    "transcribe_items",
    "write_jsonl",
]

Transcriber = Callable[[Item], Transcript]


def transcribe_items(
    items: Iterable[Item], transcriber: Transcriber, cache_dir: str | Path
) -> dict[str, Transcript]:
    """Transcribe and label every item once, caching each transcript as JSON."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    result: dict[str, Transcript] = {}
    for item in items:
        path = cache / f"{item.id}.json"
        if path.exists():
            result[item.id] = Transcript.from_json(path.read_text(encoding="utf-8"))
            continue
        transcript = transcriber(item)
        path.write_text(transcript.to_json(), encoding="utf-8")
        result[item.id] = transcript
    return result


def _record(item: Item, condition: str, model: str, prompt: str, output: str) -> dict[str, Any]:
    answer = parse_answer(item.task, output)
    return {
        "id": item.id,
        "task": item.task,
        "condition": condition,
        "model": model,
        "prompt": prompt,
        "output": output,
        "answer": answer,
        "label": item.label,
        "correct": answer == item.label,
    }


def run_text(
    items: Sequence[Item],
    transcripts: dict[str, Transcript],
    conditions: Sequence[str],
    model: TextModel,
) -> list[dict[str, Any]]:
    """Ask ``model`` every item under every text condition."""
    records = []
    for condition in conditions:
        for item in items:
            if condition == "oracle" and not item.stressed_words:
                continue
            text = render_condition(item, transcripts[item.id], condition)
            prompt = build_prompt(item, condition, text)
            records.append(_record(item, condition, model.name, prompt, model.generate(prompt)))
    return records


def run_audio(items: Sequence[Item], model: AudioModel) -> list[dict[str, Any]]:
    """Ask an audio-native ``model`` every item, giving it the recording."""
    records = []
    for item in items:
        prompt = build_prompt(item, "audio")
        records.append(
            _record(item, "audio", model.name, prompt, model.generate(prompt, item.audio))
        )
    return records


def write_jsonl(records: Iterable[dict[str, Any]], path: str | Path) -> None:
    with Path(path).open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def summarise(
    records: Iterable[dict[str, Any]], *, baseline: str = "plain"
) -> list[dict[str, Any]]:
    """Accuracy, 95% CI, parse failures and McNemar p against ``baseline`` per group.

    Groups are (task, model, condition). For the ``audio`` condition the baseline is
    taken from every text model on the same task, so the comparison row names it.
    """
    groups: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        groups[(record["task"], record["model"], record["condition"])][record["id"]] = record

    rows = []
    for (task, model, condition), by_id in sorted(groups.items()):
        correct = [r["correct"] for r in by_id.values()]
        lo, hi = bootstrap_ci(correct)
        row: dict[str, Any] = {
            "task": task,
            "model": model,
            "condition": condition,
            "n": len(correct),
            "accuracy": accuracy(correct),
            "ci_low": lo,
            "ci_high": hi,
            "unparsed": sum(1 for r in by_id.values() if r["answer"] is None),
            "p_vs_baseline": None,
        }
        base = groups.get((task, model, baseline))
        if base and condition != baseline:
            shared = sorted(set(base) & set(by_id))
            if shared:
                row["p_vs_baseline"] = mcnemar_p(
                    [by_id[i]["correct"] for i in shared], [base[i]["correct"] for i in shared]
                )
        rows.append(row)
    return rows


def summary_markdown(rows: Sequence[dict[str, Any]]) -> str:
    """Render summary rows as a Markdown table."""
    lines = [
        "| Task | Model | Condition | n | Accuracy | 95% CI | Unparsed | p vs plain |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        p = "" if r["p_vs_baseline"] is None else f"{r['p_vs_baseline']:.3g}"
        lines.append(
            f"| {r['task']} | {r['model']} | {r['condition']} | {r['n']} | "
            f"{r['accuracy']:.3f} | {r['ci_low']:.3f}\u2013{r['ci_high']:.3f} | "
            f"{r['unparsed']} | {p} |"
        )
    return "\n".join(lines) + "\n"
