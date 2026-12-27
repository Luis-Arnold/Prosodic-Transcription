# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- A prosody layer beside ordinary text (`build_layer`, `--format layer` and `--format layer-json`): stress, pitch height, pitch movement, length, loudness and pauses for each word, with the raw measurements.
- A small trained model (`judge_recording`) that adds a statement such as "sounds angry" to each utterance in the layer formats, and `--speaker-audio` to supply the speaker's usual voice. It was trained on acted emotion.
- `--device` for speech recognition. The default falls back to the CPU when the CUDA libraries are missing.
- A quick feasibility test of the layer on CREMA-D in `experiments/prosody_layer`.
- The benchmark writes each condition as soon as it is complete and continues an interrupted run. `--whisper-device cpu` keeps GPU memory free for the language models.

### Fixed

- The pipeline cuts detected silence from the edges of words. Whisper counts silence as part of the neighbouring word, so the silence at the start of a recording was written as a pause after the first word, and real phrase breaks were hidden.
- The StressTest loader decodes audio with `soundfile`, so it no longer needs `torchcodec`.

## [0.1.0] - 2026-12-18

### Added

- The `prosodic_transcription` package scaffold, continuous integration workflow, and shared transcript data model with JSON serialisation are now in place.
- The README skeleton, contribution guidelines, changelog, and GitHub issue and pull request templates have been added.
- A draft of the notation specification v0.1 and `to_notation`, which renders a transcript as inline notation with optional plain-text fallback symbols.
- A rule-based labeller (`label_prosody`) that marks pitch accents, nuclear tones and phrase boundaries from the pitch track and pauses. The pipeline now runs it by default, and the CLI gains `--format text` and `--format text-ascii` for inline notation.

- A benchmark harness (`python -m prosodic_transcription.bench`) with dataset loaders for IViE, StressTest and MUStARD, seven text conditions plus an audio-native condition, fixed prompts, open-model backends, bootstrap intervals and McNemar tests, and a Colab notebook for a free run.
- A technical report (`paper/technical-report.md`, PDF attached to the release), a paper draft (`paper/main.tex`), release notes, a citation file, Zenodo metadata, a publishing checklist and a Medium article draft.

### Changed

- TextGrid export spreads overlapping events over extra tiers (`events 2`, `events 3`, ...) and writes zero-length events, such as phrase boundaries, to an `event points` point tier. Import reads these tiers back.
- Inline notation drops punctuation at the edges of words, as specification rule 7 requires.
