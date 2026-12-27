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

## What this does not show

- Whether a larger language model, or one trained on the layer, can read it.
- Whether the layer captures meaning, such as question or statement, or which word is contrasted.
- Whether it works on spontaneous speech. These are actors reading short sentences.

## Running it

Download `finishedResponses.csv` and the `DFA`, `IWW`, `MTI` and `TIE` files of `AudioWAV` from CREMA-D (Open Database License), then:

```sh
uv run --with pocketsphinx --with scikit-learn python experiments/prosody_layer/evaluate.py \
    path/to/AudioWAV --responses path/to/finishedResponses.csv --out results
```
