"""Command line: ``python -m prosodic_transcription.bench``.

Example (IViE, free on a Colab GPU)::

    python -m prosodic_transcription.bench run \\
        --task sentence_type --manifest ivie.csv \\
        --text-model Qwen/Qwen2.5-7B-Instruct --audio-model Qwen/Qwen2-Audio-7B-Instruct \\
        --out results/ivie.jsonl
    python -m prosodic_transcription.bench summarise results/ivie.jsonl
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from prosodic_transcription.bench.conditions import TEXT_CONDITIONS
from prosodic_transcription.bench.items import Item, load_manifest, load_mustard, load_stresstest
from prosodic_transcription.bench.run import (
    read_jsonl,
    run_audio,
    run_text,
    summarise,
    summary_markdown,
    transcribe_items,
    write_jsonl,
)


def _load_items(args: argparse.Namespace) -> list[Item]:
    if args.task == "sentence_type":
        return load_manifest(args.manifest)
    if args.task == "stress_reasoning":
        from datasets import Audio, load_dataset

        rows = load_dataset("slprl/StressTest", split="test").cast_column(
            "audio", Audio(sampling_rate=16000)
        )
        return load_stresstest(rows, Path(args.work_dir) / "stresstest_audio")
    return load_mustard(args.mustard_json, args.mustard_audio)


def _cmd_run(args: argparse.Namespace) -> int:
    from prosodic_transcription.asr import load_model
    from prosodic_transcription.pipeline import transcribe_file

    items = _load_items(args)
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} items for task {args.task}.", file=sys.stderr)

    whisper = load_model(args.whisper)
    transcripts = transcribe_items(
        items,
        lambda item: transcribe_file(item.audio, model=whisper),
        Path(args.work_dir) / f"transcripts_{args.task}",
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    conditions = [c for c in args.conditions.split(",") if c]
    if args.text_model:
        from prosodic_transcription.bench.backends import TransformersTextModel

        model = TransformersTextModel(args.text_model, load_in_4bit=args.load_in_4bit)
        write_jsonl(run_text(items, transcripts, conditions, model), out)
    if args.audio_model:
        from prosodic_transcription.bench.backends import Qwen2AudioModel

        write_jsonl(run_audio(items, Qwen2AudioModel(args.audio_model)), out)
    print(f"Wrote results to {out}.", file=sys.stderr)
    return 0


def _cmd_summarise(args: argparse.Namespace) -> int:
    records = []
    for path in args.results:
        records.extend(read_jsonl(path))
    sys.stdout.write(summary_markdown(summarise(records)))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m prosodic_transcription.bench")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Transcribe, label and query models.")
    run.add_argument("--task", choices=("sentence_type", "stress_reasoning", "sarcasm"))
    run.add_argument("--manifest", help="CSV manifest (sentence_type).")
    run.add_argument("--mustard-json", help="sarcasm_data.json (sarcasm).")
    run.add_argument("--mustard-audio", help="Folder of <id>.wav files (sarcasm).")
    run.add_argument("--whisper", default="small.en")
    run.add_argument("--text-model", default=None)
    run.add_argument("--audio-model", default=None)
    run.add_argument("--conditions", default=",".join(TEXT_CONDITIONS))
    run.add_argument("--load-in-4bit", action="store_true")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--work-dir", default="work")
    run.add_argument("--out", required=True)
    run.set_defaults(func=_cmd_run)

    summ = sub.add_parser("summarise", help="Print a results table.")
    summ.add_argument("results", nargs="+")
    summ.set_defaults(func=_cmd_summarise)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
