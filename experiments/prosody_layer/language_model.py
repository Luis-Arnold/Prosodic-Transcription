"""Can a language model read the prosody layer without training?

    statements write prompts with the small model's statement for the same recordings
    build      choose recordings from layers.jsonl (made by evaluate.py) and write the prompts
    run        let a local model answer every prompt; needs torch and transformers only
    summarise  score the answers

The model picks one of six emotions. Its answer is the option letter with the highest
probability, so there is always exactly one answer. The order of the options is shuffled
for each recording and is the same in every condition.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

EMOTIONS = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happiness",
    "NEU": "neutral",
    "SAD": "sadness",
}
LETTERS = "ABCDEF"
PER_EMOTION = 60
EXAMPLE_ACTORS = 6

NOTATION_KEY = (
    "The transcript marks intonation. ˈ before a word: accented. "
    '" before a word: strong emphasis. Before the main word of a phrase: ↘ falling pitch, '
    "↗ rising, ↘↗ fall then rise, ↗↘ rise then fall, → level. "
    "| is a minor phrase break and ‖ a major one. (.) (..) (...) are pauses."
)
LAYER_KEY = (
    "Below the text, each row describes the word above it, relative to this speaker's usual voice. "
    "stress: - none, ˈ accented, ˈˈ emphasised. "
    "height: pitch from __ very low, _ low, - usual, ^ high, to ^^ very high. "
    "movement: ↘ falling pitch, ↗ rising, ↘↗ fall then rise, ↗↘ rise then fall, → level. "
    "length: < short, - usual, > long. "
    "loudness: pp very soft, p soft, - usual, f loud, ff very loud. "
    "pause: seconds of silence after the word. ? means not measurable."
)
WORDS_KEY = "How each word was spoken, relative to this speaker's usual voice:"


def in_words(word: dict) -> str:
    """Describe one word of the layer in plain English."""
    parts = []
    if word["height"]:
        parts.append(f"{word['height'].replace('mid', 'usual')} pitch")
    if word["movement"]:
        parts.append(f"{word['movement']} movement")
    parts.append(f"{word['loudness'] or 'unknown'} loudness")
    parts.append(f"{word['length']} length")
    if word["stress"] != "none":
        parts.append("stressed" if word["stress"] == "accent" else "strongly stressed")
    if word["pause_after"]:
        parts.append(f"then a pause of {word['pause_after']:.1f} s")
    return f"- {word['text']}: " + ", ".join(parts)


def render(record: dict) -> dict[str, str]:
    """Return the transcript of one recording for every condition."""
    from prosodic_transcription.layer import ProsodyLayer, SpeakerReference, WordProsody

    layer = ProsodyLayer(
        tuple(WordProsody(**w) for w in record["words"]), SpeakerReference(**record["reference"])
    )
    described = "\n".join(in_words(w) for w in record["words"])
    return {
        "words only": record["text"],
        "v0.1 notation": f"{NOTATION_KEY}\n\n{record['notation']}",
        "layer in symbols": f"{LAYER_KEY}\n\n{layer.to_table()}",
        "layer in words": f"{record['text']}\n\n{WORDS_KEY}\n{described}",
    }


def ask(transcript: str, order: list[str]) -> str:
    """Return the question for one transcript, with the options in the given order."""
    options = "\n".join(
        f"{letter}. {EMOTIONS[e]}" for letter, e in zip(LETTERS, order, strict=True)
    )
    return (
        "An actor spoke a sentence with one of six emotions. The words themselves do not "
        "reveal which one.\n\n"
        f"Transcript:\n{transcript}\n\n"
        f"Which emotion did the actor express?\n{options}\n"
        "Answer with one letter."
    )


def build(layers: Path, out: Path) -> None:
    records = [json.loads(line) for line in layers.open(encoding="utf-8")]
    rng = random.Random(0)
    actors = sorted({r["id"][:4] for r in records})
    held_out = set(rng.sample(actors, EXAMPLE_ACTORS))
    groups = defaultdict(list)
    for record in records:
        groups[record["id"].split("_")[2], record["id"][:4] in held_out].append(record)

    # One labelled example per emotion, each from a different actor who is not tested.
    examples = []
    for emotion, actor in zip(EMOTIONS, rng.sample(sorted(held_out), EXAMPLE_ACTORS), strict=True):
        pool = [r for r in groups[emotion, True] if r["id"][:4] == actor]
        examples.append((emotion, render(rng.choice(pool))["layer in words"]))
    rng.shuffle(examples)
    shown = "\n\n".join(f"Example ({EMOTIONS[e]}):\n{text}" for e, text in examples)

    chosen = [r for e in EMOTIONS for r in rng.sample(groups[e, False], PER_EMOTION)]
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for record in chosen:
            order = rng.sample(list(EMOTIONS), len(EMOTIONS))
            prompts = {name: ask(text, order) for name, text in render(record).items()}
            prompts["layer in words, six examples"] = (
                f"{shown}\n\nNow a new speaker.\n\n{prompts['layer in words']}"
            )
            item = {"id": record["id"], "order": order, "prompts": prompts}
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_statements(items: Path, probabilities: Path, out: Path) -> None:
    """Use statements from models that never met the speaker or the sentence."""
    import numpy as np

    from prosodic_transcription.impression import ADJECTIVES, Impression

    data = np.load(probabilities)
    known = {
        str(i): Impression(dict(zip(ADJECTIVES.values(), map(float, p), strict=True)))
        for i, p in zip(data["ids"], data["probability"], strict=True)
    }
    written = 0
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for line in items.open(encoding="utf-8"):
            item = json.loads(line)
            if item["id"] not in known:
                continue
            impression = known[item["id"]]
            plain = item["prompts"]["words only"]
            text = plain.split("Transcript:\n")[1].split("\n")[0]
            written += 1
            said = f"{text}\n[Tone of voice: {impression.statement}]"
            prompts = {
                "words only": plain,
                "words with the statement": ask(said, item["order"]),
            }
            best = max(impression.probabilities, key=impression.probabilities.get)
            row = {"id": item["id"], "order": item["order"], "small_model": best}
            handle.write(json.dumps({**row, "prompts": prompts}, ensure_ascii=False) + "\n")
    print(f"Wrote {written} items.")


def run(items: Path, model_id: str, out: Path) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
        ),
    )
    letters = [tokenizer.encode(x, add_special_tokens=False) for x in LETTERS]
    if any(len(ids) != 1 for ids in letters):
        raise SystemExit("This tokenizer splits the option letters.")
    letters = [ids[0] for ids in letters]

    rows = [json.loads(line) for line in items.open(encoding="utf-8")]
    with out.open("w", encoding="utf-8", newline="\n") as handle:
        for number, item in enumerate(rows, 1):
            for name, prompt in item["prompts"].items():
                inputs = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                ).to(model.device)
                with torch.no_grad():
                    logits = model(**inputs).logits[0, -1].float()
                scores = torch.log_softmax(logits, dim=-1)[letters].tolist()
                answer = {
                    "id": item["id"],
                    "condition": name,
                    "model": model_id,
                    "scores": dict(zip(item["order"], scores, strict=True)),
                }
                handle.write(json.dumps(answer) + "\n")
            if number % 20 == 0:
                print(f"{number}/{len(rows)}", file=sys.stderr, flush=True)


def summarise(answers: Path) -> None:
    results = defaultdict(dict)
    for line in answers.open(encoding="utf-8"):
        row = json.loads(line)
        results[row["condition"]][row["id"]] = row["scores"]
    baseline = None
    for name, scores in results.items():
        guesses = {i: max(s, key=s.get) for i, s in scores.items()}
        right = {i: g == i.split("_")[2] for i, g in guesses.items()}
        n, share = len(right), sum(right.values()) / len(right)
        margin = 1.96 * math.sqrt(share * (1 - share) / n)
        # Second reading: remove the model's general preference for some emotions.
        usual = {e: sum(s[e] for s in scores.values()) / n for e in EMOTIONS}
        adjusted = sum(
            max(EMOTIONS, key=lambda e, s=s: s[e] - usual[e]) == i.split("_")[2]
            for i, s in scores.items()
        )
        # Probability mass on the six letters shows whether the model answers in the asked form.
        mass = sum(sum(math.exp(v) for v in s.values()) for s in scores.values()) / n
        line = f"{name}: {share:.1%} ±{margin:.1%}, preference removed {adjusted / n:.1%}, n={n}"
        if baseline is None:
            baseline = right
        else:
            gain = sum(right[i] and not baseline[i] for i in right)
            loss = sum(baseline[i] and not right[i] for i in right)
            tail = sum(math.comb(gain + loss, k) for k in range(min(gain, loss) + 1))
            line += f", p={min(1.0, 2 * tail / 2 ** (gain + loss)):.2g} against words only"
        print(line)
        print(f"  answers {dict(Counter(guesses.values()))}, on letters {mass:.0%}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("build")
    command.add_argument("layers", type=Path)
    command.add_argument("--out", type=Path, required=True)
    command = commands.add_parser("statements")
    command.add_argument("items", type=Path)
    command.add_argument("probabilities", type=Path)
    command.add_argument("--out", type=Path, required=True)
    command = commands.add_parser("run")
    command.add_argument("items", type=Path)
    command.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    command.add_argument("--out", type=Path, required=True)
    command = commands.add_parser("summarise")
    command.add_argument("answers", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        build(args.layers, args.out)
    elif args.command == "statements":
        build_statements(args.items, args.probabilities, args.out)
    elif args.command == "run":
        run(args.items, args.model, args.out)
    else:
        summarise(args.answers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
