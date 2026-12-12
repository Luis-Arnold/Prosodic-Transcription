"""JSON Schema loading and validation for prosodic transcripts."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Iterable, Mapping
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator

_SPAN_COLLECTIONS = ("words", "pauses", "events")

__all__ = ["load_schema", "validate_transcript"]


def load_schema() -> dict[str, Any]:
    """Load the draft prosodic transcript JSON Schema from package resources."""
    schema_file = resources.files("prosodic_transcription").joinpath(
        "schema", "transcript.schema.json"
    )
    return json.loads(schema_file.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _get_validator() -> Draft202012Validator:
    """Build and cache the Draft 2020-12 validator for the transcript schema."""
    return Draft202012Validator(load_schema())


def _format_location(path: Iterable[str | int]) -> str:
    """Format a JSON instance path as ``words[2].start`` or ``(root)``."""
    parts: list[str] = []
    for segment in path:
        if isinstance(segment, int):
            parts.append(f"[{segment}]")
        elif parts:
            parts.append(f".{segment}")
        else:
            parts.append(segment)
    return "".join(parts) if parts else "(root)"


def _location_sort_key(path: tuple[str | int, ...]) -> tuple[tuple[int, int | str], ...]:
    """Build a deterministic sort key comparing path keys lexically and indices numerically."""
    return tuple(
        (0, segment) if isinstance(segment, int) else (1, str(segment)) for segment in path
    )


def _is_finite_number(value: Any) -> bool:
    """Return True when ``value`` is a finite ``int`` or ``float`` (excluding ``bool``)."""
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)


def _check_span_ordering(data: Any) -> list[tuple[tuple[str | int, ...], str]]:
    """Find ``end < start`` violations in ``words``, ``pauses``, and ``events``."""
    if not isinstance(data, Mapping):
        return []
    problems: list[tuple[tuple[str | int, ...], str]] = []
    for field in _SPAN_COLLECTIONS:
        items = data.get(field)
        if not isinstance(items, list):
            continue
        for index, item in enumerate(items):
            if not isinstance(item, Mapping):
                continue
            start = item.get("start")
            end = item.get("end")
            if _is_finite_number(start) and _is_finite_number(end) and end < start:
                problems.append(((field, index, "end"), "must not be earlier than start"))
    return problems


def validate_transcript(data: dict[str, Any]) -> list[str]:
    """Validate a transcript dictionary against the JSON Schema and span invariants.

    Returns an empty list when valid, otherwise one ``"<location>: <message>"``
    string per problem, sorted by location.
    """
    validator = _get_validator()
    problems: list[tuple[tuple[str | int, ...], str]] = [
        (tuple(error.absolute_path), error.message) for error in validator.iter_errors(data)
    ]
    problems.extend(_check_span_ordering(data))
    problems.sort(key=lambda item: (_location_sort_key(item[0]), item[1]))
    return [f"{_format_location(path)}: {message}" for path, message in problems]
