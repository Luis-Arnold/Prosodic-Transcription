# v0.1.0

First public release. The accompanying technical report, *Reading the Tune: An IPA-Based Intonation Layer for Transcripts*, is attached as a PDF. It describes the notation, the pipeline and the benchmark protocol. Benchmark results are not yet included and will follow in a later release.

## What is included

- **Specification v0.1** ([docs/spec/v0.1.md](spec/v0.1.md), CC BY 4.0): pitch accents, strong emphasis, five nuclear tones, two boundary strengths and pauses, written with IPA, extIPA and ASCII symbols, each with a plain-text fallback.
- **Pipeline**: audio to words, pitch curve, pauses and labelled prosodic events.
  `prosodic-transcription clip.wav --format text` prints `You're ˈleaving ↗now ‖`.
  Other formats: JSON, Praat TextGrid, SSML, expressive tags, SVG preview.
- **Rule-based labeller** with every threshold exposed in `LabellerSettings`.
- **Benchmark** (`python -m prosodic_transcription.bench`) and a Colab notebook that runs it on a free GPU with open models. No audio is redistributed.

## Install

```sh
pip install "prosodic_transcription[asr] @ git+https://github.com/Luis-Arnold/Prosodic-Transcription@v0.1.0"
```

## Known limitations

English only. The labeller is rule-based and has so far been checked only on synthetic pitch tracks. The model backends and the notebook have not yet been run end to end against real models. Live (streaming) transcription is not yet supported.
