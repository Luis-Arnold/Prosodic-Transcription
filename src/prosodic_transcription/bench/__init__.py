"""Benchmark: can a text-only model use prosody when it is written down?

The benchmark compares, on the same items, a text model given a plain transcript,
the same model given the spec v0.1 annotated transcript, and an audio-native model
given the recording. See ``docs/experiment.md`` for the design.
"""

from prosodic_transcription.bench.conditions import CONDITIONS, render_condition
from prosodic_transcription.bench.items import TASKS, Item
from prosodic_transcription.bench.prompts import build_prompt, parse_answer
from prosodic_transcription.bench.scoring import accuracy, bootstrap_ci, mcnemar_p

__all__ = [
    "CONDITIONS",
    "TASKS",
    "Item",
    "accuracy",
    "bootstrap_ci",
    "build_prompt",
    "mcnemar_p",
    "parse_answer",
    "render_condition",
]
