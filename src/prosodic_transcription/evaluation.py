"""Event matching and evaluation metrics for prosodic annotations."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from prosodic_transcription.model import ProsodicEvent

__all__ = [
    "Scores",
    "detection_scores",
    "label_accuracy",
    "label_confusions",
    "match_events",
]

_TOLERANCE_EPS = 1e-9
_TIE_ROUND_DIGITS = 11


def _validate_tolerance(tolerance: float) -> float:
    """Validate that a matching tolerance is finite and non-negative."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, int | float):
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance!r}")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance!r}")
    return float(tolerance)


def _validate_count(name: str, value: int) -> int:
    """Validate that an evaluation count is a non-negative integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    return value


def _midpoint(event: ProsodicEvent) -> float:
    """Return the temporal midpoint of an event in seconds."""
    return 0.5 * (event.start + event.end)


@dataclass(frozen=True)
class Scores:
    """Detection counts and derived precision, recall, and F1 metrics."""

    true_positives: int
    false_positives: int
    false_negatives: int

    def __post_init__(self) -> None:
        _validate_count("true_positives", self.true_positives)
        _validate_count("false_positives", self.false_positives)
        _validate_count("false_negatives", self.false_negatives)

    @property
    def precision(self) -> float | None:
        """Share of predicted events that matched a reference event."""
        denom = self.true_positives + self.false_positives
        if denom == 0:
            return None
        return self.true_positives / denom

    @property
    def recall(self) -> float | None:
        """Share of reference events that matched a predicted event."""
        denom = self.true_positives + self.false_negatives
        if denom == 0:
            return None
        return self.true_positives / denom

    @property
    def f1(self) -> float | None:
        """Harmonic mean of precision and recall, computed from counts."""
        denom = 2 * self.true_positives + self.false_positives + self.false_negatives
        if denom == 0:
            return None
        return (2 * self.true_positives) / denom


def match_events(
    reference: Iterable[ProsodicEvent],
    predicted: Iterable[ProsodicEvent],
    *,
    tolerance: float = 0.1,
) -> tuple[tuple[int, int], ...]:
    """Greedily match reference and predicted events of the same kind.

    Two events can match when they have the same ``kind`` and their midpoints
    differ by at most ``tolerance`` seconds (allowing ``1e-9`` for rounding).
    Pairs are chosen greedily by smallest midpoint difference, breaking ties by
    lower reference index and then lower predicted index. Returned pairs are
    sorted by reference index.
    """
    tol = _validate_tolerance(tolerance)
    ref_events = tuple(reference)
    pred_events = tuple(predicted)
    if not ref_events or not pred_events:
        return ()

    ref_by_kind: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for idx, event in enumerate(ref_events):
        ref_by_kind[event.kind].append((idx, _midpoint(event)))

    pred_by_kind: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for idx, event in enumerate(pred_events):
        pred_by_kind[event.kind].append((idx, _midpoint(event)))

    max_diff = tol + _TOLERANCE_EPS
    matches: list[tuple[int, int]] = []

    for kind, ref_items in ref_by_kind.items():
        pred_items = pred_by_kind.get(kind)
        if not pred_items:
            continue

        pred_items.sort(key=lambda item: item[1])
        pred_mids = [mid for _, mid in pred_items]
        candidates: list[tuple[float, int, int]] = []

        for ref_idx, ref_mid in ref_items:
            search_radius = max_diff + _TOLERANCE_EPS * max(1.0, abs(ref_mid), max_diff)
            lo = bisect_left(pred_mids, ref_mid - search_radius)
            hi = bisect_right(pred_mids, ref_mid + search_radius)
            for pred_idx, pred_mid in pred_items[lo:hi]:
                diff = abs(ref_mid - pred_mid)
                if diff <= max_diff:
                    candidates.append((round(diff, _TIE_ROUND_DIGITS), ref_idx, pred_idx))

        candidates.sort()
        used_ref: set[int] = set()
        used_pred: set[int] = set()
        for _, ref_idx, pred_idx in candidates:
            if ref_idx in used_ref or pred_idx in used_pred:
                continue
            used_ref.add(ref_idx)
            used_pred.add(pred_idx)
            matches.append((ref_idx, pred_idx))

    matches.sort(key=lambda pair: pair[0])
    return tuple(matches)


def detection_scores(
    reference: Iterable[ProsodicEvent],
    predicted: Iterable[ProsodicEvent],
    *,
    tolerance: float = 0.1,
) -> dict[str, Scores]:
    """Compute per-kind detection scores, ignoring event labels."""
    ref_events = tuple(reference)
    pred_events = tuple(predicted)
    matches = match_events(ref_events, pred_events, tolerance=tolerance)

    ref_counts: dict[str, int] = defaultdict(int)
    for event in ref_events:
        ref_counts[event.kind] += 1

    pred_counts: dict[str, int] = defaultdict(int)
    for event in pred_events:
        pred_counts[event.kind] += 1

    tp_counts: dict[str, int] = defaultdict(int)
    for ref_idx, _ in matches:
        tp_counts[ref_events[ref_idx].kind] += 1

    kinds = sorted(ref_counts.keys() | pred_counts.keys())
    return {
        kind: Scores(
            true_positives=tp_counts[kind],
            false_positives=pred_counts[kind] - tp_counts[kind],
            false_negatives=ref_counts[kind] - tp_counts[kind],
        )
        for kind in kinds
    }


def label_accuracy(
    reference: Iterable[ProsodicEvent],
    predicted: Iterable[ProsodicEvent],
    *,
    tolerance: float = 0.1,
) -> dict[str, float | None]:
    """Compute per-kind label accuracy over matched event pairs."""
    ref_events = tuple(reference)
    pred_events = tuple(predicted)
    matches = match_events(ref_events, pred_events, tolerance=tolerance)

    kinds = sorted({event.kind for event in ref_events} | {event.kind for event in pred_events})
    matched_counts: dict[str, int] = defaultdict(int)
    correct_counts: dict[str, int] = defaultdict(int)

    for ref_idx, pred_idx in matches:
        ref_event = ref_events[ref_idx]
        pred_event = pred_events[pred_idx]
        matched_counts[ref_event.kind] += 1
        if ref_event.label == pred_event.label:
            correct_counts[ref_event.kind] += 1

    return {
        kind: (None if matched_counts[kind] == 0 else correct_counts[kind] / matched_counts[kind])
        for kind in kinds
    }


def label_confusions(
    reference: Iterable[ProsodicEvent],
    predicted: Iterable[ProsodicEvent],
    *,
    tolerance: float = 0.1,
) -> dict[tuple[str, str, str], int]:
    """Count ``(kind, reference_label, predicted_label)`` tuples among matched pairs."""
    ref_events = tuple(reference)
    pred_events = tuple(predicted)
    matches = match_events(ref_events, pred_events, tolerance=tolerance)

    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for ref_idx, pred_idx in matches:
        ref_event = ref_events[ref_idx]
        pred_event = pred_events[pred_idx]
        counts[(ref_event.kind, ref_event.label, pred_event.label)] += 1

    return dict(sorted(counts.items()))
