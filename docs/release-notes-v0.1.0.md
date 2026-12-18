# v0.1.0

First public release, accompanying the preprint *Reading the Tune* (arXiv link to be added).

## What is included

- **Specification v0.1** ([docs/spec/v0.1.md](spec/v0.1.md), CC BY 4.0): pitch accents, strong emphasis, five nuclear tones, two boundary strengths and pauses, written with IPA, extIPA and ASCII symbols, each with a plain-text fallback.
- **Pipeline**: audio to words, pitch curve, pauses and labelled prosodic events.
  `prosodic-transcription clip.wav --format text` prints `You're ˈleaving ↗now ‖`.
  Other formats: JSON, Praat TextGrid, SSML, expressive tags, SVG preview.
- **Rule-based labeller** with every threshold exposed in `LabellerSettings`.
- **Benchmark** (`python -m prosodic_transcription.bench`) and a Colab notebook that reproduces the paper's results on a free GPU with open models.
- **Results**: prompts, model outputs and item IDs under `experiments/results/`. No audio is redistributed.

## Install

```sh
pip install "prosodic_transcription[asr] @ git+https://github.com/Luis-Arnold/Prosodic-Transcription@v0.1.0"
```

## Known limitations

English only. The labeller is rule-based; its agreement with manual labels is reported in the paper. Live (streaming) transcription is not yet supported.
