"""Command-line interface for prosodic transcription."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from prosodic_transcription.asr import load_model
from prosodic_transcription.audio import load_audio
from prosodic_transcription.impression import judge_recording
from prosodic_transcription.layer import SpeakerReference, build_layer
from prosodic_transcription.model import Transcript
from prosodic_transcription.notation import to_notation
from prosodic_transcription.pipeline import transcribe_file
from prosodic_transcription.ssml import to_ssml
from prosodic_transcription.textgrid import to_textgrid

__all__ = ["build_parser", "main"]

_FORMATS = ("json", "textgrid", "ssml", "text", "text-ascii", "layer", "layer-json")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for ``prosodic-transcription``."""
    parser = argparse.ArgumentParser(
        prog="prosodic-transcription",
        description=(
            "Transcribe an audio file into JSON, TextGrid, SSML, or inline prosodic notation "
            "(text, or text-ascii for plain-text fallback symbols), or as plain text with an "
            "aligned prosody layer (layer, or layer-json with raw measurements)."
        ),
    )
    parser.add_argument(
        "input",
        metavar="INPUT",
        help="Path to the input audio file.",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="OUTPUT",
        default=None,
        help="Path to write the output file (default: standard output).",
    )
    parser.add_argument(
        "--format",
        choices=_FORMATS,
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--model",
        default="small.en",
        help="Whisper model name for speech recognition (default: small.en).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Where to run speech recognition (default: auto, which falls back to the CPU).",
    )
    parser.add_argument(
        "--speaker-audio",
        metavar="FILE",
        nargs="+",
        default=[],
        help="Other recordings of the same speaker, to learn their usual voice (layer formats).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser


def _single_line(text: str) -> str:
    """Collapse embedded newlines and repeated whitespace into single spaces."""
    return " ".join(text.split())


def _error(message: str) -> None:
    """Print a single-line error message to standard error."""
    print(f"Error: {_single_line(message)}", file=sys.stderr)


def _progress(message: str) -> None:
    """Print a progress message to standard error immediately."""
    print(message, file=sys.stderr, flush=True)


def _format_transcript(transcript: Transcript, fmt: str) -> str:
    """Render a transcript in the requested format with a trailing newline."""
    if fmt == "json":
        rendered = transcript.to_json()
    elif fmt == "textgrid":
        rendered = to_textgrid(transcript)
    elif fmt == "ssml":
        rendered = to_ssml(transcript)
    elif fmt == "text":
        rendered = to_notation(transcript)
    elif fmt == "text-ascii":
        rendered = to_notation(transcript, fallback=True)
    else:
        raise ValueError(f"Unsupported format: {fmt!r}")

    if not rendered.endswith("\n"):
        rendered += "\n"
    return rendered


def _format_layer(
    transcript: Transcript, path: Path, fmt: str, reference: SpeakerReference | None = None
) -> str:
    """Render the plain text with its aligned prosody layer and how each utterance sounds."""
    samples, _ = load_audio(path)
    layer = build_layer(transcript, samples, reference=reference)
    if layer is None:
        raise ValueError("no words with measurable pitch were found")
    judged = judge_recording(transcript, samples, reference=reference)
    if fmt == "layer":
        lines = [layer.to_table(), ""]
        lines += [
            f"{u.start:.1f}-{u.end:.1f} s  {u.text} [{u.impression.statement}]" for u in judged
        ]
        if not judged:
            lines.append(
                "Tone of voice not judged: this needs three utterances, or --speaker-audio "
                "with other recordings of the same speaker."
            )
        return "\n".join(lines) + "\n"
    impressions = [
        {
            "text": u.text,
            "start": u.start,
            "end": u.end,
            "statement": u.impression.statement,
            "probabilities": u.impression.probabilities,
        }
        for u in judged
    ]
    data = {**layer.to_dict(), "impressions": impressions}
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def _measure_speaker(paths: Sequence[str], model: Any) -> SpeakerReference:
    """Measure a speaker's usual voice from other recordings."""
    references = []
    for path in paths:
        samples, _ = load_audio(Path(path))
        reference = SpeakerReference.measure(
            transcribe_file(path, model=model, label=False), samples
        )
        if reference is not None:
            references.append(reference)
    if not references:
        raise ValueError("no speech was found in the recordings given with --speaker-audio")
    return SpeakerReference.average(references)


def _write_stdout(text: str) -> None:
    """Write text to standard output encoded as UTF-8."""
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is not None:
        sys.stdout.flush()
        buffer.write(text.encode("utf-8"))
        buffer.flush()
    else:
        sys.stdout.write(text)
        sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``prosodic-transcription`` command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output is not None else None

    if not input_path.exists():
        _error(f"Input file not found: {input_path}. Check the path and try again.")
        return 1

    if output_path is not None and output_path.exists() and not args.force:
        _error(
            f"Output file already exists: {output_path}. "
            "Pass --force to overwrite it or choose a different path."
        )
        return 1

    _progress(f"Loading speech model {args.model} (downloaded on first use)...")
    try:
        model = load_model(args.model, device=args.device)
    except ImportError as exc:
        detail = _single_line(str(exc))
        if "asr" in detail.lower():
            _error(detail)
        else:
            _error(
                f"Missing speech recognition dependency ({detail}). "
                'Install the "asr" extra: pip install "prosodic_transcription[asr]"'
            )
        return 1
    except Exception as exc:  # the recogniser raises many types: bad name, network, device
        _error(
            f"Could not load speech model {args.model}: {exc}. "
            "Check the model name and your internet connection."
        )
        return 1

    _progress(f"Transcribing {input_path.name}...")
    try:
        try:
            transcript = transcribe_file(input_path, model=model)
        except RuntimeError as exc:
            # A graphics card without the CUDA libraries fails only once recognition starts.
            if args.device != "auto":
                _error(f"Speech recognition failed: {exc}. Try --device cpu.")
                return 1
            _progress(f"Speech recognition failed ({_single_line(str(exc))}). Trying the CPU...")
            model = load_model(args.model, device="cpu")
            transcript = transcribe_file(input_path, model=model)
    except FileNotFoundError:
        _error(f"Input file not found: {input_path}. Check the path and try again.")
        return 1
    except ValueError as exc:
        detail = _single_line(str(exc)).rstrip(".")
        _error(f"Could not read audio file {input_path}: {detail}. Provide a valid audio file.")
        return 1

    word_count = len(transcript.words)
    pause_count = len(transcript.pauses)
    word_noun = "word" if word_count == 1 else "words"
    pause_noun = "pause" if pause_count == 1 else "pauses"
    print(
        f"Transcribed {input_path.name} ({transcript.audio.duration:.2f}s): "
        f"{word_count} {word_noun}, {pause_count} {pause_noun}.",
        file=sys.stderr,
    )
    if word_count == 0:
        print(
            f"No words were recognised in {input_path.name}. Pitch and pauses are still included; "
            "check that the recording contains clear English speech.",
            file=sys.stderr,
        )

    if args.format.startswith("layer"):
        try:
            reference = _measure_speaker(args.speaker_audio, model) if args.speaker_audio else None
            rendered = _format_layer(transcript, input_path, args.format, reference)
        except (FileNotFoundError, ValueError) as exc:
            _error(f"Could not build the prosody layer for {input_path.name}: {exc}.")
            return 1
    else:
        rendered = _format_transcript(transcript, args.format)

    if output_path is None:
        _write_stdout(rendered)
    else:
        try:
            output_path.write_text(rendered, encoding="utf-8", newline="\n")
        except OSError as exc:
            detail = _single_line(str(exc))
            _error(
                f"Could not write output file {output_path}: {detail}. "
                "Check the path and permissions."
            )
            return 1
        print(f"Wrote {args.format} output to {output_path}.", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
