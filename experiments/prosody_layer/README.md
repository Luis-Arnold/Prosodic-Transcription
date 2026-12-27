# Prosody layer: a quick feasibility test

**Question.** If the words stay as ordinary text and the prosody is written beside them, does the written form keep how something was said?

**Answer.** To a useful degree, for acted emotion. From the layer alone, a classifier names the emotion of an unfamiliar speaker in 58.0% of recordings. The words alone give 17.4%, which is chance.

## The layer

```text
text      that  is  exactly  what  happened
stress    -     -   ˈˈ       -     ˈ
height    _     __  __       _     ^
movement  →     →   ↗↘       →     →
length    -     -   >        >     >
loudness  pp    pp  f        p     p
pause     -     -   -        -     -
```

| Row | Symbols | Limits |
| --- | --- | --- |
| stress | `-` none, `ˈ` accent, `ˈˈ` emphasis | from the v0.1 rule-based labeller |
| height | `__` `_` `-` `^` `^^`, very low to very high | 1.5 and 4 semitones from the reference |
| movement | `↘` `↗` `↘↗` `↗↘` `→` | 1.5 semitones within the word |
| length | `<` short, `-` normal, `>` long | below 0.75 or from 1.33 times the reference syllable |
| loudness | `pp` `p` `-` `f` `ff` | 3 and 9 dB from the reference |
| pause | seconds after the word | from 0.15 s |

`?` marks a value that could not be measured. The limits were chosen by hand before the test and were not tuned. The JSON form also holds the raw measurements. The reference is the speaker's usual voice if one is supplied, and otherwise the recording itself.

## Method

- **Data.** [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D): 91 actors, four sentences, six acted emotions, 2,177 recordings. The words are the same for every emotion, so only the delivery can reveal it. 2,042 recordings could be aligned; of the 135 left out, 51 are sad.
- **Alignment.** The known sentence is aligned to the audio with PocketSphinx. Speech recognition errors are therefore not part of this test.
- **Reading the layer.** Logistic regression (reported here) and a random forest guess the emotion from the transcript. In 10-fold cross-validation no actor appears in both training and test data.
- **Speaker reference.** The median pitch, level and syllable duration of all of an actor's recordings, without using the emotion labels.

## Results

| What the classifier reads | Correct | 95% interval |
| --- | --- | --- |
| Words only | 17.4% | 17.1 to 17.8 |
| Words with v0.1 inline notation | 23.8% | 22.2 to 25.4 |
| Words with the layer, recording as reference | 40.7% | 38.5 to 42.9 |
| Words with the layer, speaker as reference | 58.0% | 55.6 to 60.3 |
| Raw measurements, speaker as reference | 60.6% | 58.2 to 63.0 |

With the emotion labels shuffled, the layer scores 16.2%. The random forest gives the same order (`results.json`). Of the single properties, loudness (42.9%) and pitch height (37.1%) carry the most; pauses carry nothing in these short sentences (17.8%).

Single listeners who heard the same recordings named the acted emotion in 39.9% of 20,117 answers. This gives a sense of difficulty and is not a contest: the listeners had no training on these actors and labels, and the classifier had both training examples and the speaker's usual voice.

## Can a language model read it without training?

Not this one. `Qwen2.5-7B-Instruct` (4-bit) read 360 of the recordings, 60 for each emotion, with a key to the notation, and chose one of the six emotions. Guessing gives 16.7%.

| What the model reads | Correct | After removing its general preference |
| --- | --- | --- |
| Words only | 16.7% | 19.7% |
| v0.1 inline notation | 16.4% | 16.9% |
| Layer in symbols | 16.7% | 18.3% |
| Layer described in plain words | 19.4% | 23.6% |
| Layer in plain words, with six labelled examples | 21.1% | 24.4% |

The margin of error is about 4 points. No condition differs significantly from words only. With symbols the model answered "neutral" for every recording. The second column subtracts the model's average score for each emotion before choosing. The trained classifier names 61.4% of the same 360 recordings correctly, so the information is in the layer and this model does not use it.

The answers are in `language_model_answers.jsonl`; `language_model.py summarise` prints the table. The prompts in `language_model_items.jsonl` contain transcripts derived from CREMA-D, which is under the Open Database License.

## A small model that says how it sounds

`prosodic_transcription.impression` turns the layer of an utterance into a plain statement such as "sounds angry", "sounds sad or disgusted" or "no clear emotion". It is a network with one hidden layer of 32 units and 11 kB of weights. It reads 34 summary values of the layer and never the words.

It was tested on 6,962 aligned recordings with twelve sentences. Every guess comes from a model trained without that speaker and without that sentence, which is stricter than the test above.

| | |
| --- | --- |
| Correct emotion out of six | 51.6% (±1.6) |
| States one emotion | 40.9% of recordings, right in 65.6% of them |
| States two emotions | 40.1% of recordings, one of them right in 73.8% |
| States no clear emotion | the remaining 19.0% |
| Without the speaker's usual voice | 33.6% correct, so the program then makes no statement |

Anger is recognised best and disgust worst. "Happy" and "angry" are often confused, because both are loud and high.

**A language model can use the statement.** `Qwen2.5-7B-Instruct` read the words with the statement for the same 360 recordings as above, and chose the right emotion in 47.2% of them (±5.2), against 16.7% with the words only. The small model itself is right in 57.5% of them; some is lost where it states two emotions or none. The statements came from models that had not met the speaker or the sentence.

**Real recordings remain unproven.** On two sitcom clips and one acted sentence with real speech recognition, some statements did not fit the words: "Ooh these are cute" was described as "disgusted or angry". A fluent 20-second clip received no statement, because it has no breaks of half a second.

## Weights written by a language model

Two side experiments after [weight-space programming](https://arxiv.org/abs/2611.13758), with a linear model on the same 34 values and 1,603 recordings of 21 separate speakers. Another 14 speakers were used for choices.

**Writing the weights from knowledge alone.** Claude Opus 5.6 wrote all weights (`written_weights.py`) before any training on these features. They were committed first. They score 43.0% without a single labelled example.

| Labelled examples | Trained from zero | Trained from the written weights |
| --- | --- | --- |
| 0 | 16.7% (guessing) | 43.0% |
| 6 | 27.7% | 42.7% |
| 30 | 36.0% | 43.9% |
| 120 | 44.4% | 46.9% |
| 600 | 51.7% | 51.7% |
| 4,292 | 55.5% | 55.1% |

Values are means of 20 random draws. The strength of the regularisation was chosen on the 14 speakers for both columns.

**Improving trained weights.** Claude read the trained weights and their mistakes and proposed twelve edits (`edit_weights.py`). Two raised the score of the 14 speakers, from 54.5% to 54.9%. On the 21 test speakers they lowered it from 55.5% to 53.4% (p < 0.001). One attempt with one language model does not settle the question, but it agrees with the paper, where no model improved a well-trained network.

## What this does not show

- Whether a larger language model, or one trained on the layer, can read it.
- Whether the layer captures meaning, such as question or statement, or which word is contrasted.
- Whether it works on spontaneous speech. These are actors reading short sentences. The small model's statements have not been checked on natural conversation.

## Running it

Download `finishedResponses.csv` and the `DFA`, `IWW`, `MTI` and `TIE` files of `AudioWAV` from CREMA-D (Open Database License), then:

```sh
uv run --with pocketsphinx --with scikit-learn python experiments/prosody_layer/evaluate.py \
    path/to/AudioWAV --responses path/to/finishedResponses.csv --out results
```

For the small model, use all of `AudioWAV`:

```sh
cd experiments/prosody_layer
python impression_model.py measure features.npz --wav-dir path/to/AudioWAV
python impression_model.py test features.npz --out impression_test.json
python impression_model.py compare features.npz --out impression_compare.json
python edit_weights.py features.npz --out impression_edits.json
python impression_model.py train features.npz
```
