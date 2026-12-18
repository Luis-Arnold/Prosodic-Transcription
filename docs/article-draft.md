# Your voice assistant hears your tone. It just cannot show its work.

## A small, readable notation that writes down how something was said, and an open tool that produces it from audio

Say "You're leaving now" aloud twice: once as a plain statement, once as a surprised question. The words do not change. Only the melody does, and the melody is exactly what a transcript throws away.

That loss matters more than it used to. A great deal of language technology still runs on text: meeting transcripts, call-centre logs, search indices, and the many language models that never see audio. Each of them receives the words and nothing about how they were said.

## Audio models hear it, but quietly

Models that take audio directly, such as GPT-4o's voice mode, Gemini or Qwen2-Audio, do receive the melody. Two problems remain.

First, nobody can see which cues they picked up. There is no record to check, quote or correct.

Second, research suggests that they use those cues poorly. On StressTest, a benchmark where the meaning of a sentence depends on which word is stressed, GPT-4o's audio model chose the right meaning 58.7% of the time. A plain text model that was simply told which words were stressed reached 86.2% (Yosha, Maimon and Adi, 2025). A separate study found that audio-language models encode prosody internally but only partly use it in their answers (Peng and Nuchged, 2026).

So what if we wrote the melody down?

## A notation for how something was said

The International Phonetic Alphabet already has symbols for rising and falling pitch, for stress and for phrase breaks. I assembled a small, consistent set of them into a notation that sits on top of ordinary spelling:

```
You're ˈleaving ↘now ‖     (statement)
You're ˈleaving ↗now ‖     (question)
```

The symbols:

- ˈ marks an accented word, and " a strongly emphasised one.
- ↘ ↗ ↘↗ ↗↘ → mark falling, rising, fall-rise, rise-fall or level pitch on the main word of a phrase.
- | and ‖ mark minor and major phrase breaks.
- (.) (..) (...) mark short, medium and long pauses.

Every symbol has a keyboard fallback, such as \ and / for the arrows, so the notation survives any system that strips special characters:

```
You're 'leaving /now ||
```

## From audio to notation, automatically

An open-source pipeline produces the notation from a recording. Whisper finds the words, Praat measures the pitch, and a short set of transparent rules decides where the accents, tones and breaks are. A word is accented when its pitch peak stands clearly above the rest of the phrase; the last accented word carries the phrase's tone; a long enough silence ends a phrase. Every label can be traced back to a measurement, and every threshold can be changed.

```
pip install "prosodic_transcription[asr] @ git+https://github.com/Luis-Arnold/Prosodic-Transcription@v0.1.0"
prosodic-transcription my_recording.wav --format text
```

The same transcript can also be exported as JSON, as a Praat TextGrid for linguists, or as SSML for speech synthesis.

## Why a readable layer is useful

Because the intonation is written down, you can see what a model saw. If it misreads a question, you can check whether the arrow was wrong or whether the model ignored it. The same transcript works in any text pipeline, can be searched, and can be corrected by hand.

## What has not been shown yet

I want to be plain about the status. Version 0.1.0 is a proposal with a working tool, not a finished result. The labeller has so far been tested only on synthetic pitch contours, not measured against human annotators on real speech, and the notation covers English only.

The experiment that decides whether this is useful is designed and released, but not yet run. It compares, on the same recordings, a text model given a plain transcript, the same model given the annotated transcript, and an audio model given the recording itself, on three tasks: telling statements from questions with identical words, choosing the meaning a speaker intended through stress, and detecting sarcasm. It uses only open models, so anyone can run it for free on a cloud GPU. I will publish the numbers, whatever they show, together with a paper.

## Try it, and tell me what is wrong with it

The specification, the code and the benchmark are on GitHub, released as version 0.1.0: https://github.com/Luis-Arnold/Prosodic-Transcription/releases/tag/v0.1.0

The four-page technical report describes the notation, the pipeline and the experiment design: https://github.com/Luis-Arnold/Prosodic-Transcription/blob/main/paper/technical-report-v0.1.0.pdf

If you work on prosody, speech or language models, I would value your criticism of the notation itself. It is version 0.1, and its symbol set is meant to change through open proposals on GitHub.
