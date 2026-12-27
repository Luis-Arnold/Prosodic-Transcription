"""Can a language model improve the trained weights by editing them?

Claude Opus 5.6 read the trained linear weights and the mistakes on the validation
speakers, and proposed the edits below. Each edit stays only if it raises accuracy on the
validation speakers. The test speakers are scored once, after the last decision.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from impression_model import guess, linear, load, split, written_weights
from scipy.stats import binomtest
from sklearn.preprocessing import StandardScaler
from written_weights import WRITTEN

ROW = {name: i for i, name in enumerate([*WRITTEN, "bias"])}
ANG, DIS, FEA, HAP, NEU, SAD = range(6)


def add(w, changes):
    w = w.copy()
    for name, emotion, value in changes:
        w[ROW[name], emotion] += value
    return w


def small_to_zero(w, limit):
    w = w.copy()
    body = w[:-1]
    body[np.abs(body) < limit] = 0.0
    return w


def shrink_rows(w, prefixes, factor):
    w = w.copy()
    for name, row in ROW.items():
        if name.startswith(prefixes):
            w[row] *= factor
    return w


EDITS = {
    "favour disgust, which is guessed too rarely": lambda w: add(w, [("bias", DIS, 0.15)]),
    "favour happiness, often taken for anger": lambda w: add(
        w, [("bias", HAP, 0.15), ("bias", ANG, -0.1)]
    ),
    "favour sadness, often taken for disgust or neutral": lambda w: add(w, [("bias", SAD, 0.15)]),
    "high pitch separates happiness from anger": lambda w: add(
        w, [("pitch_st mean", HAP, 0.15), ("pitch_st mean", ANG, -0.1)]
    ),
    "lively pitch marks happiness": lambda w: add(
        w, [("pitch_range_st mean", HAP, 0.1), ("pitch_st sd", HAP, 0.1)]
    ),
    "slow speech marks disgust against neutral": lambda w: add(
        w, [("length_ratio mean", DIS, 0.15), ("length_ratio mean", NEU, -0.25)]
    ),
    "flat, soft speech marks sadness against disgust": lambda w: add(
        w, [("pitch_range_st mean", SAD, -0.15), ("level_db mean", SAD, -0.1)]
    ),
    "a high voice floor marks fear": lambda w: add(w, [("pitch_st min", FEA, 0.15)]),
    "remove weights close to zero as noise": lambda w: small_to_zero(w, 0.05),
    "trust the unstable movement symbols less": lambda w: shrink_rows(w, ("movement",), 0.5),
    "soften the large first and last loudness weights": lambda w: shrink_rows(
        w, ("level_db first", "level_db last"), 0.8
    ),
    "move a fifth of the way to the written weights": lambda w: 0.8 * w + 0.2 * written_weights(),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("features", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, actors, _, y = load(args.features)
    train, val, test = split(actors)
    x = StandardScaler().fit(data["speaker"][train]).transform(data["speaker"])

    def score(w):
        return float(np.mean(guess(x[val], w) == y[val]))

    fits = [linear(x[train], y[train], None, s) for s in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
    trained = max(fits, key=score)
    current, log = trained, []
    for reason, edit in EDITS.items():
        candidate = edit(current)
        kept = score(candidate) > score(current)
        log.append({"edit": reason, "validation": score(candidate), "kept": kept})
        current = candidate if kept else current

    before, after = (guess(x[test], w) == y[test] for w in (trained, current))
    better, worse = int((after & ~before).sum()), int((before & ~after).sum())
    report = {
        "validation before": score(trained),
        "validation after": score(current),
        "test before": float(before.mean()),
        "test after": float(after.mean()),
        "newly right": better,
        "newly wrong": worse,
        "p": float(binomtest(better, better + worse).pvalue) if better + worse else 1.0,
        "edits": log,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
