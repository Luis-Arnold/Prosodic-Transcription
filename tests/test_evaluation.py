"""Tests for event matching and evaluation metrics."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from prosodic_transcription.evaluation import (
    Scores,
    detection_scores,
    label_accuracy,
    label_confusions,
    match_events,
)
from prosodic_transcription.model import ProsodicEvent


def _event(kind: str, label: str, start: float, end: float) -> ProsodicEvent:
    """Create a ProsodicEvent with concise positional arguments."""
    return ProsodicEvent(kind=kind, label=label, start=start, end=end)


def test_handmade_two_kinds_miss_false_alarm_and_wrong_label() -> None:
    reference = [
        _event("boundary", "H-H%", 1.20, 1.30),  # mid 1.25 -> matched, right label
        _event("accent", "H*", 0.10, 0.20),  # mid 0.15 -> matched, right label
        _event("accent", "L*", 0.50, 0.60),  # mid 0.55 -> matched, wrong label
        _event("accent", "H*", 0.90, 1.00),  # mid 0.95 -> missed (FN)
    ]
    predicted = [
        _event("accent", "H*", 0.12, 0.22),  # mid 0.17 -> matches ref 1
        _event("accent", "H*", 0.53, 0.63),  # mid 0.58 -> matches ref 2 (wrong label)
        _event("boundary", "H-H%", 1.21, 1.31),  # mid 1.26 -> matches ref 0
        _event("boundary", "L-L%", 1.80, 1.90),  # mid 1.85 -> false alarm (FP)
    ]

    assert match_events(reference, predicted) == ((0, 2), (1, 0), (2, 1))

    scores = detection_scores(reference, predicted)
    assert list(scores.keys()) == ["accent", "boundary"]
    assert scores["accent"] == Scores(true_positives=2, false_positives=0, false_negatives=1)
    assert scores["accent"].precision == pytest.approx(1.0)
    assert scores["accent"].recall == pytest.approx(2 / 3)
    assert scores["accent"].f1 == pytest.approx(0.8)

    assert scores["boundary"] == Scores(true_positives=1, false_positives=1, false_negatives=0)
    assert scores["boundary"].precision == pytest.approx(0.5)
    assert scores["boundary"].recall == pytest.approx(1.0)
    assert scores["boundary"].f1 == pytest.approx(2 / 3)

    accuracy = label_accuracy(reference, predicted)
    assert list(accuracy.keys()) == ["accent", "boundary"]
    assert accuracy["accent"] == pytest.approx(0.5)
    assert accuracy["boundary"] == pytest.approx(1.0)

    confusions = label_confusions(reference, predicted)
    assert confusions == {
        ("accent", "H*", "H*"): 1,
        ("accent", "L*", "H*"): 1,
        ("boundary", "H-H%", "H-H%"): 1,
    }


def test_two_predictions_near_one_reference_match_nearer_one() -> None:
    reference = [_event("accent", "H*", 0.45, 0.55)]  # mid 0.50

    predicted_far_first = [
        _event("accent", "L*", 0.53, 0.63),  # mid 0.58, diff 0.08
        _event("accent", "H*", 0.47, 0.57),  # mid 0.52, diff 0.02
    ]
    assert match_events(reference, predicted_far_first) == ((0, 1),)
    assert detection_scores(reference, predicted_far_first) == {
        "accent": Scores(true_positives=1, false_positives=1, false_negatives=0)
    }
    assert label_accuracy(reference, predicted_far_first) == {"accent": 1.0}

    predicted_near_first = [
        _event("accent", "H*", 0.47, 0.57),  # mid 0.52, diff 0.02
        _event("accent", "L*", 0.53, 0.63),  # mid 0.58, diff 0.08
    ]
    assert match_events(reference, predicted_near_first) == ((0, 0),)


def test_tie_breaking_prefers_lower_reference_then_lower_predicted() -> None:
    # Equal distance from one reference to two predictions -> lower predicted index wins.
    ref_single = [_event("accent", "H*", 0.50, 0.50)]
    pred_tie = [
        _event("accent", "L*", 0.55, 0.55),  # diff 0.05
        _event("accent", "H*", 0.45, 0.45),  # diff 0.05
    ]
    assert match_events(ref_single, pred_tie) == ((0, 0),)

    # Binary-exact tie also breaks toward the lower predicted index.
    pred_exact_tie = [
        _event("accent", "L*", 0.5625, 0.5625),  # diff 0.0625
        _event("accent", "H*", 0.4375, 0.4375),  # diff 0.0625
    ]
    assert match_events(ref_single, pred_exact_tie) == ((0, 0),)

    # Equal distance from two references to one prediction -> lower reference index wins.
    ref_tie = [
        _event("accent", "H*", 0.55, 0.55),  # diff 0.05
        _event("accent", "L*", 0.45, 0.45),  # diff 0.05
    ]
    pred_single = [_event("accent", "H*", 0.50, 0.50)]
    assert match_events(ref_tie, pred_single) == ((0, 0),)


def test_greedy_smallest_distance_and_sorted_output_order() -> None:
    # Greedy picks (1, 0) with diff 0.03, blocking (0, 0) (diff 0.05) and (1, 1) (diff 0.07).
    reference = [
        _event("accent", "H*", 0.00, 0.00),
        _event("accent", "H*", 0.08, 0.08),
    ]
    predicted = [
        _event("accent", "H*", 0.05, 0.05),
        _event("accent", "H*", 0.15, 0.15),
    ]
    assert match_events(reference, predicted, tolerance=0.1) == ((1, 0),)

    # Even when ref 1 matches with smaller diff than ref 0, output is sorted by reference index.
    ref_unsorted = [
        _event("accent", "H*", 1.00, 1.00),
        _event("accent", "H*", 0.20, 0.20),
    ]
    pred_unsorted = [
        _event("accent", "H*", 0.20, 0.20),  # diff 0.00 with ref 1
        _event("accent", "H*", 1.05, 1.05),  # diff 0.05 with ref 0
    ]
    assert match_events(ref_unsorted, pred_unsorted, tolerance=0.1) == ((0, 1), (1, 0))


def test_distance_exactly_on_tolerance_and_just_outside() -> None:
    # 0.8 - 0.7 == 0.10000000000000009 in float64; allowed by 1e-9 rounding margin.
    ref = [_event("accent", "H*", 0.65, 0.75)]  # mid 0.70
    pred_on_edge = [_event("accent", "H*", 0.75, 0.85)]  # mid 0.80
    pred_just_over = [_event("accent", "H*", 0.75, 0.850002)]  # mid 0.800001

    assert match_events(ref, pred_on_edge, tolerance=0.1) == ((0, 0),)
    assert match_events(ref, pred_just_over, tolerance=0.1) == ()

    # Zero tolerance matches identical midpoints (even with different spans or float sum rounding).
    ref_zero = [_event("accent", "H*", 0.2, 0.4)]  # mid 0.3
    pred_same_mid = [_event("accent", "H*", 0.1 + 0.2, 0.1 + 0.2)]  # mid 0.30000000000000004
    pred_shifted = [_event("accent", "H*", 0.3001, 0.3001)]

    assert match_events(ref_zero, pred_same_mid, tolerance=0.0) == ((0, 0),)
    assert match_events(ref_zero, pred_shifted, tolerance=0.0) == ()


def test_different_kinds_at_same_time_do_not_match() -> None:
    reference = [_event("accent", "H*", 0.4, 0.6)]
    predicted = [_event("boundary", "H*", 0.4, 0.6)]

    assert match_events(reference, predicted) == ()
    assert detection_scores(reference, predicted) == {
        "accent": Scores(true_positives=0, false_positives=0, false_negatives=1),
        "boundary": Scores(true_positives=0, false_positives=1, false_negatives=0),
    }
    assert label_accuracy(reference, predicted) == {"accent": None, "boundary": None}
    assert label_confusions(reference, predicted) == {}


def test_empty_inputs_both_and_either_side() -> None:
    assert match_events([], []) == ()
    assert detection_scores([], []) == {}
    assert label_accuracy([], []) == {}
    assert label_confusions([], []) == {}

    events = [
        _event("boundary", "L-L%", 1.0, 1.1),
        _event("accent", "H*", 0.2, 0.3),
        _event("accent", "L*", 0.5, 0.6),
    ]

    # Empty predicted -> all false negatives.
    assert match_events(events, []) == ()
    fn_scores = detection_scores(events, [])
    assert list(fn_scores.keys()) == ["accent", "boundary"]
    assert fn_scores["accent"] == Scores(true_positives=0, false_positives=0, false_negatives=2)
    assert fn_scores["accent"].precision is None
    assert fn_scores["accent"].recall == 0.0
    assert fn_scores["accent"].f1 == 0.0
    assert fn_scores["boundary"] == Scores(true_positives=0, false_positives=0, false_negatives=1)
    assert label_accuracy(events, []) == {"accent": None, "boundary": None}
    assert label_confusions(events, []) == {}

    # Empty reference -> all false positives.
    assert match_events([], events) == ()
    fp_scores = detection_scores([], events)
    assert list(fp_scores.keys()) == ["accent", "boundary"]
    assert fp_scores["accent"] == Scores(true_positives=0, false_positives=2, false_negatives=0)
    assert fp_scores["accent"].precision == 0.0
    assert fp_scores["accent"].recall is None
    assert fp_scores["accent"].f1 == 0.0
    assert fp_scores["boundary"] == Scores(true_positives=0, false_positives=1, false_negatives=0)
    assert label_accuracy([], events) == {"accent": None, "boundary": None}
    assert label_confusions([], events) == {}


def test_label_confusions_accumulates_repeated_pairs_and_accepts_iterables() -> None:
    reference = [
        _event("accent", "H*", 0.1, 0.2),
        _event("accent", "H*", 0.5, 0.6),
        _event("accent", "L*", 0.9, 1.0),
    ]
    predicted = [
        _event("accent", "L*", 0.12, 0.22),
        _event("accent", "L*", 0.52, 0.62),
        _event("accent", "L*", 0.92, 1.02),
    ]

    assert label_confusions((e for e in reference), (e for e in predicted)) == {
        ("accent", "H*", "L*"): 2,
        ("accent", "L*", "L*"): 1,
    }
    assert label_accuracy((e for e in reference), (e for e in predicted)) == {
        "accent": pytest.approx(1 / 3)
    }


def test_scores_dataclass_properties_and_immutability() -> None:
    empty = Scores(true_positives=0, false_positives=0, false_negatives=0)
    assert empty.precision is None
    assert empty.recall is None
    assert empty.f1 is None

    all_wrong = Scores(true_positives=0, false_positives=2, false_negatives=3)
    assert all_wrong.precision == 0.0
    assert all_wrong.recall == 0.0
    assert all_wrong.f1 == 0.0

    mixed = Scores(true_positives=3, false_positives=1, false_negatives=2)
    assert mixed.precision == pytest.approx(0.75)
    assert mixed.recall == pytest.approx(0.6)
    assert mixed.f1 == pytest.approx(6 / 9)

    with pytest.raises(FrozenInstanceError):
        mixed.true_positives = 4  # type: ignore[misc]
    with pytest.raises(AttributeError):
        mixed.precision = 1.0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        mixed.recall = 1.0  # type: ignore[misc]
    with pytest.raises(AttributeError):
        mixed.f1 = 1.0  # type: ignore[misc]

    for kwargs in (
        {"true_positives": -1, "false_positives": 0, "false_negatives": 0},
        {"true_positives": 0, "false_positives": -1, "false_negatives": 0},
        {"true_positives": 0, "false_positives": 0, "false_negatives": -1},
        {"true_positives": True, "false_positives": 0, "false_negatives": 0},
    ):
        with pytest.raises(ValueError):
            Scores(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_tolerance",
    [-0.1, -1e-9, float("nan"), float("inf"), float("-inf"), True, False, "0.1"],
)
def test_invalid_tolerance_raises_value_error(bad_tolerance: object) -> None:
    ref = [_event("accent", "H*", 0.1, 0.2)]
    pred = [_event("accent", "H*", 0.1, 0.2)]

    for func in (match_events, detection_scores, label_accuracy, label_confusions):
        with pytest.raises(ValueError, match="tolerance"):
            func(ref, pred, tolerance=bad_tolerance)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="tolerance"):
            func([], [], tolerance=bad_tolerance)  # type: ignore[arg-type]
