# Prosodic-Transcription

The idea is a system that listens to speech and writes down not only what was said but how it was said. It extends a phonetic alphabet, the International Phonetic Alphabet (IPA), with a consistent set of symbols for intonation, emphasis, pauses and tone, and produces that notation automatically from audio, either live or from recordings.

## Status

Version 0.1.0 is the first release. The notation is at specification v0.1 (draft), described in the [technical report](paper/technical-report-v0.1.0.pdf). Benchmark results are not yet available, and nothing has been published on PyPI.

## Example

The same words, said as a statement and as a question, differ only in the nuclear tone:

| Spoken as | Plain transcript | Prosodic transcript |
| --- | --- | --- |
| Statement | You're leaving now | You're ˈleaving ↘now ‖ |
| Question | You're leaving now | You're ˈleaving ↗now ‖ |

The symbols are defined in the [specification v0.1 draft](docs/spec/v0.1.md).

## Usage

```sh
pip install "prosodic_transcription[asr] @ git+https://github.com/Luis-Arnold/Prosodic-Transcription"
prosodic-transcription clip.wav --format text        # You're ˈleaving ↗now ‖
prosodic-transcription clip.wav --format text-ascii  # You're 'leaving /now ||
prosodic-transcription clip.wav --format json        # words, pitch, pauses, events
```

The words can also stay as ordinary text, with the prosody written underneath each one:

```sh
prosodic-transcription clip.wav --format layer       # aligned rows of symbols
prosodic-transcription clip.wav --format layer-json  # categories and raw measurements
```

[experiments/prosody_layer](experiments/prosody_layer/README.md) explains the symbols and reports a first feasibility test.

Other formats are `textgrid` (Praat) and `ssml`.

## Benchmark

`python -m prosodic_transcription.bench` compares a text model given a plain transcript, the same model given the annotated transcript, and an audio-native model given the recording. It uses open models only. See [docs/experiment.md](docs/experiment.md), or run [notebooks/run_benchmark.ipynb](notebooks/run_benchmark.ipynb) on a free Colab GPU.

## Two layers

The phonetic layer carries the pitch curve measured across the recording. The phonological layer carries categorical prosodic annotations aligned to time spans in the speech.

## Development

The package requires Python 3.10 or later and uses `uv` to manage its environment and dependencies.

```sh
git clone https://github.com/Luis-Arnold/Prosodic-Transcription.git
cd Prosodic-Transcription
uv sync
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the checks run in continuous integration and the process for contributing changes.

## Roadmap

Planned work is tracked in the [roadmap (issue #1)](https://github.com/Luis-Arnold/Prosodic-Transcription/issues/1).

## Licence

The code in this repository is licensed under the MIT licence; see [LICENSE](LICENSE) for the full text. The specification and dataset are planned under CC BY 4.0.
