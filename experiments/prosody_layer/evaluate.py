"""Quick feasibility test: does a prosody layer beside the text keep how it was said?

CREMA-D has 91 actors saying the same sentences in six emotions, so the words alone
cannot identify the emotion. A classifier that never sees the test actors guesses the
emotion from the transcript only. See README.md for how to get the recordings.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
from pocketsphinx import Decoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prosodic_transcription.audio import load_audio
from prosodic_transcription.labeller import label_prosody
from prosodic_transcription.layer import (
    HEIGHTS,
    LENGTHS,
    LOUDNESS,
    STRESS,
    SpeakerReference,
    build_layer,
)
from prosodic_transcription.model import AudioInfo, Transcript, Word
from prosodic_transcription.notation import BOUNDARY_LABELS, TONE_LABELS, to_notation
from prosodic_transcription.pauses import detect_pauses
from prosodic_transcription.pitch import extract_pitch

SENTENCES = {
    "DFA": "don't forget a jacket",
    "IWW": "i wonder what this is about",
    "MTI": "maybe tomorrow it will be cold",
    "TIE": "that is exactly what happened",
}
ALL_SENTENCES = {
    **SENTENCES,
    "IEO": "it's eleven o'clock",
    "IOM": "i'm on my way to the meeting",
    "ITH": "i think i have a doctor's appointment",
    "ITS": "i think i've seen this before",
    "IWL": "i would like a new alarm clock",
    "TAI": "the airplane is almost full",
    "TSI": "the surface is slick",
    "WSI": "we'll stop in a couple of minutes",
}
EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
MOVEMENTS = tuple(TONE_LABELS)
SYMBOLS = {
    "stress": STRESS,
    "height": HEIGHTS,
    "movement": MOVEMENTS,
    "length": LENGTHS,
    "loudness": LOUDNESS,
}
NUMBERS = ("pitch_st", "pitch_range_st", "level_db", "length_ratio", "pause_after")


@cache
def aligner() -> Decoder:
    """Load the acoustic model once per process."""
    return Decoder(samprate=16000, loglevel="FATAL", lm=None)


def analyse(path: Path):
    """Align the known sentence to one recording and measure it; ``None`` if that fails."""
    samples, rate = load_audio(path)
    if rate != 16000:
        raise ValueError(f"{path.name}: expected 16 kHz audio, got {rate}")
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
    decoder = aligner()
    decoder.reinit_feat()  # forget the previous recording, so that the order does not matter
    decoder.set_align_text(ALL_SENTENCES[path.stem.split("_")[1]])
    decoder.start_utt()
    decoder.process_raw(pcm, full_utt=True)
    decoder.end_utt()
    if decoder.hyp() is None:
        return None
    words = tuple(
        Word(s.word.split("(")[0], s.start_frame / 100, (s.end_frame + 1) / 100)
        for s in decoder.seg()
        if not s.word.startswith(("<", "["))
    )
    if [w.text for w in words] != ALL_SENTENCES[path.stem.split("_")[1]].split():
        return None
    transcript = Transcript(
        audio=AudioInfo(len(samples) / rate, rate, path.name),
        words=words,
        pitch=extract_pitch(samples, rate),
        pauses=detect_pauses(samples, rate),
    )
    reference = SpeakerReference.measure(transcript, samples)
    return None if reference is None else (path, transcript, reference)


def describe(job):
    """Return the notation and both versions of the layer for one recording."""
    path, transcript, reference = job
    samples, _ = load_audio(path)
    labelled = label_prosody(transcript)
    return {
        "id": path.stem,
        "notation": to_notation(labelled),
        "events": [(e.kind, e.label) for e in labelled.events],
        "own": build_layer(transcript, samples),
        "speaker": build_layer(transcript, samples, reference=reference),
    }


def symbol_features(layer, properties=tuple(SYMBOLS)) -> list[float]:
    """Share of words with each symbol, and the symbols of the first and last word."""
    values: list[float] = []
    for name in properties:
        if name == "pause":
            values.append(sum(w.pause_after > 0 for w in layer.words))
            continue
        labels = [getattr(w, name) for w in layer.words]
        for option in SYMBOLS[name]:
            values += [
                labels.count(option) / len(labels),
                labels[0] == option,
                labels[-1] == option,
            ]
    return [float(v) for v in values]


def number_features(layer) -> list[float]:
    """Mean, spread, first and last value of each raw measurement."""
    values: list[float] = []
    for name in NUMBERS:
        raw = [getattr(w, name) for w in layer.words]
        known = [v for v in raw if v is not None] or [0.0]
        first, last = (known[0] if v is None else v for v in (raw[0], raw[-1]))
        values += [np.mean(known), np.std(known), first, last]
    return [float(v) for v in values]


def notation_features(events) -> list[float]:
    """Counts of each v0.1 mark, and the last tone."""
    tones = [label for kind, label in events if kind == "tone"]
    options = [("accent", "accent"), ("accent", "emphasis")]
    options += [("tone", t) for t in MOVEMENTS] + [("boundary", b) for b in BOUNDARY_LABELS]
    return [float(events.count(o)) for o in options] + [
        float(bool(tones) and tones[-1] == t) for t in MOVEMENTS
    ]


MODELS = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(alpha=10, max_iter=2000)),
    "forest": RandomForestClassifier(300, min_samples_leaf=3, random_state=0),
}


def guess_emotion(model, features, target, actors) -> np.ndarray:
    """Guess every recording with a classifier that was not trained on its actor."""
    return cross_val_predict(MODELS[model], features, target, groups=actors, cv=GroupKFold(10))


def human_accuracy(responses: Path, ids: set[str]) -> tuple[float, int]:
    """Share of single voice-only listener answers that name the acted emotion."""
    right = total = 0
    with responses.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["queryType"] == "1" and row["clipName"] in ids:
                total += 1
                right += row["respEmo"] == row["dispEmo"]
    return right / total, total


def interval(correct: np.ndarray, actors: np.ndarray) -> list[float]:
    """95% bootstrap interval that resamples whole actors."""
    rng = np.random.default_rng(0)
    groups = [correct[actors == a] for a in np.unique(actors)]
    sums = np.array([g.sum() for g in groups])
    sizes = np.array([g.size for g in groups])
    picks = rng.integers(0, len(groups), (2000, len(groups)))
    scores = sums[picks].sum(1) / sizes[picks].sum(1)
    return [float(v) for v in np.percentile(scores, [2.5, 97.5])]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("--responses", type=Path, required=True, help="finishedResponses.csv")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the results")
    args = parser.parse_args()

    paths = sorted(p for p in args.wav_dir.glob("*.wav") if p.stem.split("_")[1] in SENTENCES)
    with ProcessPoolExecutor() as pool:
        measured = [m for m in pool.map(analyse, paths, chunksize=16) if m is not None]
        # The reference uses all of an actor's clips and none of the emotion labels.
        by_actor = defaultdict(list)
        for path, _, reference in measured:
            by_actor[path.stem[:4]].append(reference)
        usual = {actor: SpeakerReference.average(refs) for actor, refs in by_actor.items()}
        jobs = [(path, transcript, usual[path.stem[:4]]) for path, transcript, _ in measured]
        rows = list(pool.map(describe, jobs, chunksize=16))
    print(f"Aligned {len(rows)} of {len(paths)} recordings.", file=sys.stderr)

    ids = [r["id"] for r in rows]
    actors = np.array([i[:4] for i in ids])
    target = np.array([EMOTIONS.index(i.split("_")[2]) for i in ids])
    sentence = np.array([[float(i.split("_")[1] == s) for s in SENTENCES] for i in ids])

    def with_words(features):
        return np.hstack([sentence, np.array(features)])

    def layer_symbols(version, properties):
        return with_words([symbol_features(r[version], properties) for r in rows])

    every = (*SYMBOLS, "pause")
    conditions = {
        "words only": sentence,
        "v0.1 notation": with_words([notation_features(r["events"]) for r in rows]),
        "layer, recording as reference": with_words(
            [symbol_features(r["own"], every) for r in rows]
        ),
        "layer, speaker as reference": layer_symbols("speaker", every),
        "raw numbers, speaker as reference": with_words(
            [number_features(r["speaker"]) for r in rows]
        ),
    }
    for name in every:
        conditions[f"only {name}"] = with_words(
            [symbol_features(r["speaker"], (name,)) for r in rows]
        )

    results: dict = {"recordings": len(rows), "of": len(paths), "chance": 1 / 6, "conditions": {}}
    with ProcessPoolExecutor() as pool:
        runs = {
            (name, model): pool.submit(guess_emotion, model, features, target, actors)
            for name, features in conditions.items()
            for model in MODELS
        }
        for (name, model), run in runs.items():
            guess = run.result()
            correct = guess == target
            results["conditions"].setdefault(name, {})[model] = {
                "accuracy": float(correct.mean()),
                "interval": interval(correct, actors),
                "confusion": confusion_matrix(target, guess).tolist(),
            }
            print(f"{name} ({model}): {correct.mean():.3f}", file=sys.stderr)

    # Sanity check: with the emotions shuffled within each actor, the score must fall to chance.
    rng = np.random.default_rng(0)
    shuffled = target.copy()
    for actor in np.unique(actors):
        where = np.flatnonzero(actors == actor)
        shuffled[where] = rng.permutation(shuffled[where])
    best = conditions["layer, speaker as reference"]
    guess = guess_emotion("logistic", best, shuffled, actors)
    results["shuffled"] = float((guess == shuffled).mean())
    results["listeners"], results["listener_answers"] = human_accuracy(args.responses, set(ids))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    with (args.out / "layers.jsonl").open("w", encoding="utf-8") as handle:
        for r in rows:
            record = {"id": r["id"], "notation": r["notation"], **r["speaker"].to_dict()}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k != "conditions"}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
