"""Prompt templates and answer parsing. Prompts are fixed and published with results."""

from __future__ import annotations

import re

from prosodic_transcription.bench.items import TASKS, Item

__all__ = ["NOTATION_KEY", "build_prompt", "parse_answer"]

NOTATION_KEY = (
    "The transcript marks intonation as follows. "
    "\u02c8 before a word: the word is accented. "
    '" before a word: strong or contrastive emphasis. '
    "Before the main accented word of a phrase: \u2198 falling pitch, \u2197 rising pitch, "
    "\u2198\u2197 fall then rise, \u2197\u2198 rise then fall, \u2192 level pitch. "
    "| marks a minor phrase break and \u2016 a major one. "
    "(.) (..) (...) mark short, medium and long pauses."
)

_QUESTIONS = {
    "sentence_type": (
        "Was this utterance spoken as a statement or as a question? "
        "Answer with one word: statement or question."
    ),
    "sarcasm": ("Is the final utterance sarcastic? Answer with one word: yes or no."),
}


def _stress_question(item: Item) -> str:
    first, second = item.meanings
    return (
        "Which meaning did the speaker intend?\n"
        f"1. {first}\n"
        f"2. {second}\n"
        "Answer with one digit: 1 or 2."
    )


def build_prompt(item: Item, condition: str, text: str | None = None) -> str:
    """Build the prompt for ``item``. ``text`` is the rendered transcript (text conditions)."""
    parts: list[str] = []
    if condition == "audio":
        parts.append("Listen to the recording.")
    else:
        if text is None:
            raise ValueError("Text conditions need a rendered transcript")
        if condition.startswith("annotated") or condition == "oracle":
            parts.append(NOTATION_KEY)
        parts.append(f"Transcript of a spoken utterance:\n{text}")
    if item.context:
        parts.insert(0, "Preceding dialogue:\n" + "\n".join(item.context))
    question = _stress_question(item) if item.task == "stress_reasoning" else _QUESTIONS[item.task]
    parts.append(question)
    return "\n\n".join(parts)


def parse_answer(task: str, output: str) -> str | None:
    """Return the first valid option in ``output``, or ``None`` if there is none."""
    options = TASKS[task]
    lowered = output.lower()
    pattern = r"\b(" + "|".join(re.escape(o) for o in options) + r")\b"
    match = re.search(pattern, lowered)
    return match.group(1) if match else None
