# Experiment: does written intonation let a text model use prosody?

## Question

Given the same items, does a text-only language model reading our annotated transcript match or beat (a) the same model reading a plain transcript and (b) an audio-native model hearing the recording?

## Conditions

| Condition | What the model sees | Role |
| --- | --- | --- |
| `plain` | Recognised words, punctuation removed | Floor |
| `whisper` | Recognised words with Whisper's punctuation | Checks whether Whisper's question marks already carry prosody |
| `annotated` | Spec v0.1 notation from the rule-based labeller | Main condition |
| `annotated_accents`, `annotated_tones`, `annotated_pauses` | One part of the notation only | Shows which cue carries the gain |
| `oracle` | Gold stress rendered in spec v0.1 (StressTest only) | Ceiling for the notation |
| `audio` | The recording | Audio-native comparison |

Every condition uses the same question wording. Annotated conditions add a fixed one-paragraph key to the notation. Decoding is greedy with at most 8 new tokens; the first valid option in the output is the answer, and an output with no valid option counts as wrong.

## Tasks and data

| Task | Data | Labels | Terms |
| --- | --- | --- | --- |
| `sentence_type` | IViE read declaratives and declarative questions | statement, question | Free after registration; non-commercial research only; do not redistribute |
| `stress_reasoning` | StressTest test split | which of two meanings (1, 2) | Code MIT; dataset CC BY-NC 4.0: non-commercial use only, cite, and do not redistribute here |
| `sarcasm` | MUStARD (690 utterances, with dialogue context) | yes, no | Copyrighted TV clips; evaluation only; publish IDs and outputs only |

## Models (open weights, free to run)

- Speech recognition: Whisper `small.en` through faster-whisper.
- Text model: Qwen2.5-7B-Instruct, 4-bit.
- Audio-native model: Qwen2-Audio-7B-Instruct, 4-bit.

Paid models (GPT-4o audio, Gemini) are left out of v0.1 by decision; the StressTest paper's published numbers for gpt-4o-audio are cited for context instead.

## Statistics

Accuracy with a 95% percentile bootstrap interval (2,000 resamples), and an exact two-sided McNemar test for each condition against `plain` on the same items.

## Running it

Open `notebooks/run_benchmark.ipynb` in Google Colab on a free T4 GPU, or run on any CUDA machine:

```sh
pip install "prosodic_transcription[asr,bench] @ git+https://github.com/Luis-Arnold/Prosodic-Transcription"
python -m prosodic_transcription.bench run --task stress_reasoning --load-in-4bit \
    --text-model Qwen/Qwen2.5-7B-Instruct --out results/stresstest.jsonl
python -m prosodic_transcription.bench run --task stress_reasoning --load-in-4bit \
    --audio-model Qwen/Qwen2-Audio-7B-Instruct --conditions "" --out results/stresstest.jsonl
python -m prosodic_transcription.bench summarise results/*.jsonl
```

## Known limitations

- The labeller is rule-based and has only been checked on synthetic pitch tracks; report its agreement on a hand-checked sample before quoting the annotated results.
- IViE is read speech; results may not carry over to conversation.
- Seven-billion-parameter models in 4-bit are weaker than commercial models; the comparison is between open models of similar size.
