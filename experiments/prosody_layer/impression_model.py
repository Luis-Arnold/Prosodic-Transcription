"""Train and test the small model behind ``prosodic_transcription.impression``.

measure   turn all CREMA-D recordings into features (needs PocketSphinx)
test      cross-validate on speakers and sentences that were not trained on
compare   trained weights against weights written by a language model
train     fit on everything and write the weights into the package
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from written_weights import WRITTEN

EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
VERSIONS = ("speaker", "recording")
WEIGHTS = Path(__file__).parents[2] / "src/prosodic_transcription/data/impression.json"
# Softens the network's confidence, which is too high for new speakers and sentences.
TEMPERATURE = 1.25
SIZES = (6, 12, 30, 60, 120, 300, 600, 1200)
DRAWS = 20


def measure(wav_dir: Path, out: Path) -> None:
    from evaluate import analyse, describe

    from prosodic_transcription.impression import impression_features
    from prosodic_transcription.layer import SpeakerReference

    paths = sorted(wav_dir.glob("*.wav"))
    with ProcessPoolExecutor() as pool:
        measured = [m for m in pool.map(analyse, paths, chunksize=16) if m is not None]
        by_actor = defaultdict(list)
        for path, _, reference in measured:
            by_actor[path.stem[:4]].append(reference)
        usual = {actor: SpeakerReference.average(refs) for actor, refs in by_actor.items()}
        jobs = [(path, transcript, usual[path.stem[:4]]) for path, transcript, _ in measured]
        rows = list(pool.map(describe, jobs, chunksize=16))
    np.savez_compressed(
        out,
        ids=np.array([r["id"] for r in rows]),
        speaker=np.array([impression_features(r["speaker"]) for r in rows]),
        recording=np.array([impression_features(r["own"]) for r in rows]),
    )
    print(f"Measured {len(rows)} of {len(paths)} recordings.")


def load(path: Path):
    data = np.load(path)
    actors, sentences, emotions = np.array([i.split("_")[:3] for i in data["ids"]]).T
    return data, actors, sentences, np.array([EMOTIONS.index(e) for e in emotions])


def linear(x, y, prior=None, strength=0.01):
    """Fit softmax regression that is pulled towards ``prior`` (zero if not given)."""
    k = len(EMOTIONS)
    start = np.zeros((x.shape[1] + 1, k)) if prior is None else prior
    x1 = np.hstack([x, np.ones((len(x), 1))])
    truth = np.eye(k)[y]

    def loss(flat):
        w = flat.reshape(start.shape)
        z = x1 @ w
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        value = -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)) + strength * np.sum(
            (w - start) ** 2
        )
        return value, (x1.T @ (p - truth) / len(y) + 2 * strength * (w - start)).ravel()

    return minimize(loss, start.ravel(), jac=True, method="L-BFGS-B").x.reshape(start.shape)


def guess(x, w) -> np.ndarray:
    return (x @ w[:-1] + w[-1]).argmax(1)


def network(seed: int = 0) -> MLPClassifier:
    return MLPClassifier((32,), alpha=1.0, early_stopping=True, max_iter=300, random_state=seed)


def fold(job):
    """Train without some speakers and some sentences, and guess exactly their recordings."""
    x, y, train, test = job
    scaler = StandardScaler().fit(x[train])
    a, b = scaler.transform(x[train]), scaler.transform(x[test])
    return (
        test,
        guess(b, linear(a, y[train])),
        network().fit(a, y[train]).predict_proba(b),
    )


def test(features: Path, out: Path) -> None:
    data, actors, sentences, y = load(features)
    rng = np.random.default_rng(0)
    actor_folds = np.array_split(rng.permutation(np.unique(actors)), 5)
    sentence_folds = np.array_split(rng.permutation(np.unique(sentences)), 4)
    report = {"recordings": len(y)}
    for version in VERSIONS:
        jobs = []
        for a in actor_folds:
            for s in sentence_folds:
                new_actor, new_sentence = np.isin(actors, a), np.isin(sentences, s)
                jobs.append(
                    (data[version], y, ~new_actor & ~new_sentence, new_actor & new_sentence)
                )
        plain, probability = np.zeros(len(y), int), np.zeros((len(y), len(EMOTIONS)))
        with ProcessPoolExecutor() as pool:
            for where, by_line, by_network in pool.map(fold, jobs):
                plain[where], probability[where] = by_line, by_network
        probability **= 1 / TEMPERATURE
        probability /= probability.sum(1, keepdims=True)
        chosen = probability.argmax(1)
        ranked = np.sort(probability, 1)
        order = probability.argsort(1)
        sure = ranked[:, -1] >= 0.5
        pair = ~sure & (ranked[:, -1] + ranked[:, -2] >= 0.6)
        in_pair = (order[:, -1] == y) | (order[:, -2] == y)
        by_actor = [np.mean((chosen == y)[actors == a]) for a in np.unique(actors)]
        table = np.zeros((6, 6), int)
        np.add.at(table, (y, chosen), 1)
        report[version] = {
            "linear": float(np.mean(plain == y)),
            "network": float(np.mean(chosen == y)),
            "network 95%": float(1.96 * np.std(by_actor) / np.sqrt(len(by_actor))),
            "one emotion stated": float(sure.mean()),
            "right when one is stated": float((chosen == y)[sure].mean()),
            "two emotions stated": float(pair.mean()),
            "right when two are stated": float(in_pair[pair].mean()),
            "mean confidence": float(ranked[:, -1].mean()),
            "confusion": table.tolist(),
        }
        if version == "speaker":
            np.savez(out.with_suffix(".npz"), ids=data["ids"], probability=probability)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report))


def split(actors):
    """Divide the speakers: most for training, 14 for choices, 21 for one final score."""
    order = np.random.default_rng(1).permutation(np.unique(actors))
    return (np.isin(actors, part) for part in (order[35:], order[21:35], order[:21]))


def written_weights() -> np.ndarray:
    return np.vstack([np.array(list(WRITTEN.values())), np.zeros(len(EMOTIONS))])


def learn(job):
    """Fit on a few labelled recordings, choosing the strength on the validation speakers."""
    size, draw, x, y, val_x, val_y, test_x, test_y = job
    rng = np.random.default_rng([size, draw])
    if size < len(y):
        picks = [rng.choice(np.flatnonzero(y == e), size // 6, replace=False) for e in range(6)]
        x, y = x[np.concatenate(picks)], y[np.concatenate(picks)]
    scores = {}
    for name, prior in (("trained", None), ("written, then trained", written_weights())):
        fits = [linear(x, y, prior, s) for s in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
        best = max(fits, key=lambda w: np.mean(guess(val_x, w) == val_y))
        scores[name] = float(np.mean(guess(test_x, best) == test_y))
    return size, scores


def compare(features: Path, out: Path) -> None:
    data, actors, _, y = load(features)
    train, val, test = split(actors)
    x = StandardScaler().fit(data["speaker"][train]).transform(data["speaker"])
    parts = (x[train], y[train], x[val], y[val], x[test], y[test])
    right = guess(x[test], written_weights()) == y[test]
    report = {
        "test recordings": int(test.sum()),
        "written": float(right.mean()),
        "written on validation": float(np.mean(guess(x[val], written_weights()) == y[val])),
        "by examples": {},
    }
    jobs = [(n, d, *parts) for n in SIZES for d in range(DRAWS)] + [(int(train.sum()), 0, *parts)]
    scores = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor() as pool:
        for size, result in pool.map(learn, jobs):
            for name, value in result.items():
                scores[size][name].append(value)
    for size, result in scores.items():
        report["by examples"][size] = {
            n: [float(np.mean(v)), float(np.std(v))] for n, v in result.items()
        }
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


def train(features: Path) -> None:
    data, _, _, y = load(features)
    scaler = StandardScaler().fit(data["speaker"])
    model = network().fit(scaler.transform(data["speaker"]), y)
    weights = [*model.coefs_[:-1], model.coefs_[-1] / TEMPERATURE]
    biases = [*model.intercepts_[:-1], model.intercepts_[-1] / TEMPERATURE]
    text = json.dumps(
        {
            "source": "Trained on CREMA-D (Cao et al. 2014), Open Database License",
            "mean": scaler.mean_.round(5).tolist(),
            "scale": scaler.scale_.round(5).tolist(),
            "weights": [w.round(4).tolist() for w in weights],
            "biases": [b.round(4).tolist() for b in biases],
        }
    )
    WEIGHTS.parent.mkdir(exist_ok=True)
    WEIGHTS.write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {WEIGHTS} ({len(text) // 1000} kB).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("measure", "test", "compare", "train"))
    parser.add_argument("features", type=Path, help="Feature file (.npz)")
    parser.add_argument("--wav-dir", type=Path, help="For measure: the AudioWAV folder")
    parser.add_argument("--out", type=Path, help="For test and compare: the result file (.json)")
    args = parser.parse_args()
    if args.command == "measure":
        measure(args.wav_dir, args.features)
    elif args.command == "train":
        train(args.features)
    else:
        {"test": test, "compare": compare}[args.command](args.features, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
