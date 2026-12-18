# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The `prosodic_transcription` package scaffold, continuous integration workflow, and shared transcript data model with JSON serialisation are now in place.
- The README skeleton, contribution guidelines, changelog, and GitHub issue and pull request templates have been added.
- A draft of the notation specification v0.1 and `to_notation`, which renders a transcript as inline notation with optional plain-text fallback symbols.
- A rule-based labeller (`label_prosody`) that marks pitch accents, nuclear tones and phrase boundaries from the pitch track and pauses. The pipeline now runs it by default, and the CLI gains `--format text` and `--format text-ascii` for inline notation.

### Changed

- TextGrid export spreads overlapping events over extra tiers (`events 2`, `events 3`, ...) and writes zero-length events, such as phrase boundaries, to an `event points` point tier. Import reads these tiers back.

