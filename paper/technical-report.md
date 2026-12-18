---
title: "Reading the Tune: An IPA-Based Intonation Layer for Transcripts"
subtitle: "Technical report accompanying release v0.1.0"
author: "Luis Arnold"
date: "18 December 2026"
---

## Abstract

Transcripts record what was said and discard how it was said, so a text-only language model cannot tell *You're leaving now.* from *You're leaving now?* when the words are identical. Audio-native models hear the difference, but they do not show which cues they used, they cannot serve text-only pipelines, and recent studies find that they underuse the prosody they represent internally. This report proposes a compact, readable intonation layer for transcripts, built only from IPA, extIPA and ASCII symbols: pitch accents, strong emphasis, five nuclear tones, two boundary strengths and pauses, each with a plain-text fallback. It describes an open pipeline that produces the notation automatically from audio, using Whisper, Praat and a transparent rule-based labeller, and a benchmark protocol that compares a text model given a plain transcript, the same model given the annotated transcript, and an audio-native model given the recording. The specification, pipeline and benchmark are released as version 0.1.0. Benchmark results are not part of this report; they will follow in a revised version.

## 1. Motivation

Intonation distinguishes questions from statements, signals contrast and conveys attitude. Speech recognisers return words, so this information is lost before a text model sees it. Audio-native models such as GPT-4o audio, Gemini and Qwen2-Audio take the waveform directly, but two problems remain. First, nobody can inspect which tonal cues the model used. Second, much language processing runs on text: logs, retrieval indices, transcripts for analysis, and models that do not accept audio.

There is also published evidence that audio models use prosody poorly. On StressTest, gpt-4o-audio chose the stress-dependent meaning correctly 58.7% of the time, while a cascade of a stress detector and a text model reached 82.5%, and a text model given gold stress labels reached 86.2% [5]. Probing studies find that audio-language models encode prosody in their hidden states but only partly use it in their answers [6]. Both results suggest that writing prosody down, rather than leaving it implicit in the audio, may help.

This report contributes three things: a minimal two-layer notation (specification v0.1); an open pipeline that produces it from audio; and a benchmark protocol, with code, to test whether text models can use it.

## 2. Related work

ToBI [1] is the standard phonological annotation for English intonation, and AuToBI [2] predicts it automatically. Its labels are designed for trained linguists rather than for general readers or language models. The British tonetic tradition writes nuclear tones inline with arrows, and the IPA provides global rise and fall marks and phrase boundaries [3]. WhiStress adds sentence-stress detection to Whisper [4], and StressTest shows that text models given stress labels outperform audio models on stress reasoning [5]. The present work generalises that idea from stress alone to tone, phrasing and pauses, in one notation that is meant to be read.

## 3. The notation

The notation has two layers. The **phonetic layer** is the measured pitch curve, in semitones relative to the speaker's median, stored in JSON and shown in an SVG preview. The **phonological layer** is written inline in ordinary spelling, using the symbols in Table 1.

| Category | Symbol | Fallback | Nearest ToBI |
| --- | --- | --- | --- |
| Pitch accent | ˈ before the word | `'` | H\*, L+H\*, L\* |
| Strong emphasis | `"` before the word | `"` | L+H\* with expanded range |
| Nuclear fall | ↘ | `\` | H\* L-L% |
| Nuclear rise | ↗ | `/` | L\* H-H% |
| Fall-rise | ↘↗ | `\/` | H\* L-H% |
| Rise-fall | ↗↘ | `/\` | L+H\* L-L% |
| Level | → | `-` | H\* H-L% |
| Minor / major boundary | \| ‖ | `|` `||` | Break index 3 / 4 |
| Pauses | (.) (..) (...) | same | — |

*Table 1. Phonological layer of specification v0.1.*

A nuclear tone mark stands before the last accented word of a phrase and implies its accent. Boundary marks follow the phrase. Orthographic punctuation is not written, so that sentence type is carried only by the notation:

> You're ˈleaving ↘now ‖ (statement)\
> You're ˈleaving ↗now ‖ (question)

The full specification, with rules, examples and the JSON event format, is in `docs/spec/v0.1.md` (CC BY 4.0).

## 4. Pipeline

Words and timings come from Whisper [7] (`small.en`, through faster-whisper); pitch comes from Praat [8] through Parselmouth [9]; pauses come from an energy threshold. The labeller is deliberately transparent, so that every label can be traced to a measurement:

- **Phrasing.** A word gap of at least 0.5 s, or the end of the utterance, closes an intonation phrase (‖). A gap of at least 0.15 s closes an intermediate phrase (|).
- **Accents.** A word is accented when its peak pitch exceeds the phrase median by 1.5 semitones, with a bonus for lengthening. Function words need a further 3 semitones. The strongest word becomes strong emphasis when it stands at least 3 semitones above every other word, provided its peak is not a word-final boundary rise.
- **Nuclear tones.** The nucleus is the last accented word of the phrase. The pitch from its start to the end of the phrase is classified as fall, rise, fall-rise, rise-fall or level, by comparing its start, end and turning point against a 1.5-semitone threshold.

All thresholds are exposed as settings. In this release the labeller has been checked only on synthetic pitch tracks in the test suite. Its agreement with manual labels on real speech has not yet been measured.

The command `prosodic-transcription clip.wav --format text` prints the inline notation. Other outputs are JSON, Praat TextGrid, SSML, expressive tags and an SVG preview.

## 5. Benchmark protocol

The benchmark asks whether a text-only model reading the annotated transcript matches or exceeds the same model reading a plain transcript, and an audio-native model hearing the recording.

**Tasks.** *Sentence type*: IViE read declaratives against declarative questions without syntactic markers [10]. *Stress reasoning*: the StressTest items, each with two candidate meanings [5]. *Sarcasm*: the 690 MUStARD utterances with their dialogue context [11].

**Conditions.** A text model receives the plain recognised words; Whisper's punctuated output, which tests whether its question marks already carry the cue; the annotated transcript; or one part of the notation (accents only, tones and boundaries only, pauses only). On StressTest it also receives the gold stress written in the notation, as a ceiling. An audio-native model receives the recording.

**Models.** Open weights only, so that the benchmark can be run at no cost on a free cloud GPU: Qwen2.5-7B-Instruct [12] as the text model and Qwen2-Audio-7B-Instruct [13] as the audio-native model, both in 4-bit.

**Scoring.** Prompts are identical apart from the transcript and a fixed key to the notation. Decoding is greedy, and unparsable answers count as wrong. The harness reports accuracy with 95% bootstrap intervals and exact McNemar tests against the plain condition.

The harness (`python -m prosodic_transcription.bench`) and a notebook for Google Colab (`notebooks/run_benchmark.ipynb`) implement this protocol.

## 6. Status and limitations

This is a proposal with a working tool, not an evaluated result. No benchmark numbers are reported here, and none should be inferred. The notation covers English only, the labeller is rule-based and unvalidated on real speech, and the planned comparison uses open 7B models rather than the strongest commercial systems. IViE is read speech, and MUStARD sarcasm depends heavily on dialogue context. The datasets are used under their own terms: no audio is redistributed with this release.

## 7. Availability

Code (MIT), specification (CC BY 4.0), prompts and benchmark harness: <https://github.com/Luis-Arnold/Prosodic-Transcription>. Proposals to change the notation are made through GitHub issues.

## References

1. K. Silverman, M. Beckman, J. Pitrelli, M. Ostendorf, C. Wightman, P. Price, J. Pierrehumbert and J. Hirschberg. ToBI: A standard for labeling English prosody. *Proc. ICSLP*, 1992.
2. A. Rosenberg. AuToBI: A tool for automatic ToBI annotation. *Proc. Interspeech*, 2010.
3. International Phonetic Association. *Handbook of the International Phonetic Association.* Cambridge University Press, 1999.
4. I. Yosha, D. Shteyman and Y. Adi. WhiStress: Enriching transcriptions with sentence stress detection. *Proc. Interspeech*, 2025. arXiv:2505.19103.
5. I. Yosha, G. Maimon and Y. Adi. StressTest: Can YOUR speech LM handle the stress? *Findings of ACL*, 2026. arXiv:2505.22765.
6. L. Peng and B. Nuchged. Represented but ignored: A causal account of prosodic underuse in audio-language models. arXiv:2608.19211, 2026.
7. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey and I. Sutskever. Robust speech recognition via large-scale weak supervision. *Proc. ICML*, 2023.
8. P. Boersma and D. Weenink. Praat: doing phonetics by computer. <https://www.praat.org>.
9. Y. Jadoul, B. Thompson and B. de Boer. Introducing Parselmouth: A Python interface to Praat. *Journal of Phonetics* 71, 1–15, 2018.
10. E. Grabe, B. Post and F. Nolan. Modelling intonational variation in English: the IViE system. *Proc. Prosody 2000*, 2001.
11. S. Castro, D. Hazarika, V. Pérez-Rosas, R. Zimmermann, R. Mihalcea and S. Poria. Towards multimodal sarcasm detection (an *obviously* perfect paper). *Proc. ACL*, 2019.
12. Qwen Team. Qwen2.5 technical report. arXiv:2412.15115, 2025.
13. Y. Chu et al. Qwen2-Audio technical report. arXiv:2407.10759, 2024.
