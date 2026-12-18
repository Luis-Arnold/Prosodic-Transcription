# Your voice assistant hears your tone. It just cannot show its work.

*Draft for Medium. Numbers in [brackets] come from the benchmark results.*

Say "You're leaving now" aloud twice: once as a plain statement, once as a surprised question. The words do not change. Only the melody does, and the melody is exactly what a transcript throws away.

That loss matters more than it used to. A great deal of language technology still runs on text: meeting transcripts, call-centre logs, search indices, and the many language models that never see audio. Each of them receives the words and nothing about how they were said.

## Audio models hear it, but quietly

Models that take audio directly, such as GPT-4o's voice mode, Gemini Live or Qwen2-Audio, do receive the melody. Two problems remain. First, nobody can see which cues they picked up: there is no record to check, quote or correct. Second, recent research suggests that they use those cues poorly. On a benchmark that hinges on which word a speaker stressed, GPT-4o's audio model chose the right meaning only 58.7% of the time, while a plain text model that was simply *told* which words were stressed did far better.

So what if we wrote the melody down?

## A notation for how something was said

The International Phonetic Alphabet already has symbols for rising and falling pitch, for stress and for phrase breaks. We assembled a small, consistent set of them into a notation that sits on top of ordinary spelling:

| Spoken as | Transcript |
| --- | --- |
| Statement | You're ˈleaving ↘now ‖ |
| Question | You're ˈleaving ↗now ‖ |

ˈ marks an accented word, ↘ and ↗ mark the falling or rising pitch on the main word of the phrase, ‖ marks the end of the phrase, and (.) (..) (...) mark pauses. Every symbol has a keyboard fallback, such as `\` and `/` for the arrows, so the notation survives any system that strips special characters.

An open-source pipeline produces this automatically: Whisper finds the words, Praat measures the pitch, and a short set of transparent rules decides where the accents, tones and breaks are. Every label can be traced back to a measurement.

## Does it help?

We tested three tasks: telling statements from questions that use identical words, choosing the meaning a speaker intended through stress, and detecting sarcasm. The same open text model received either the plain transcript or the annotated one, and an open audio model received the recording.

- With a plain transcript, the text model reached [X%].
- With the annotated transcript, it reached [Y%].
- The audio model, listening to the recording, reached [Z%].

[One sentence on the most striking result, for example which task gained most and which symbol carried it.]

## Why a readable layer is useful

Because the intonation is written down, you can see what the model saw. If it misreads a question, you can check whether the arrow was wrong or the model ignored it. The same transcript works in any text pipeline, can be searched, and can be corrected by hand.

## Try it

```sh
pip install "prosodic_transcription[asr] @ git+https://github.com/Luis-Arnold/Prosodic-Transcription"
prosodic-transcription my_recording.wav --format text
```

The specification, code, prompts and results are open: [GitHub link]. The paper is on arXiv: [arXiv link].

## What comes next

A live mode that annotates speech as you talk, more languages, and a hand-checked dataset so that the labeller can be measured and improved. If you work on prosody, speech or language models, I would value your criticism of the notation itself: it is version 0.1, and its symbol set is meant to change through open proposals.
