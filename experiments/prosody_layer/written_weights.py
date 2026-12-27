"""Weights written by a language model (Claude Opus 5.6), not learned.

A linear network on the standardised features of ``impression_features``. Every number
was chosen from general knowledge of how emotions sound: anger is loud, sadness soft,
fear and happiness high, neutral speech flat and quick, disgust slow and low. They were
written and committed before any model was trained or scored on these features. Claude had
earlier seen the summary results of ``evaluate.py`` and a few single transcripts.

Columns: anger, disgust, fear, happiness, neutral, sadness.
"""

WRITTEN = {
    # Pitch height in semitones from the speaker's usual pitch.
    "pitch_st mean": (0.35, -0.35, 0.60, 0.55, -0.45, -0.30),
    "pitch_st sd": (0.15, 0.10, -0.15, 0.25, -0.25, -0.15),
    "pitch_st min": (0.05, -0.20, 0.35, 0.15, -0.10, -0.05),
    "pitch_st max": (0.25, -0.15, 0.25, 0.45, -0.40, -0.35),
    "pitch_st first": (0.10, -0.10, 0.20, 0.15, -0.15, -0.10),
    "pitch_st last": (-0.05, -0.15, 0.35, 0.10, -0.20, 0.00),
    # Pitch movement within a word: lively for happiness and anger, flat for the rest.
    "pitch_range_st mean": (0.20, 0.10, -0.15, 0.30, -0.20, -0.20),
    "pitch_range_st sd": (0.05, 0.05, -0.05, 0.10, -0.10, -0.05),
    "pitch_range_st min": (0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
    "pitch_range_st max": (0.10, 0.05, -0.05, 0.15, -0.15, -0.10),
    "pitch_range_st first": (0.05, 0.00, 0.00, 0.05, -0.05, 0.00),
    "pitch_range_st last": (0.05, 0.05, -0.05, 0.10, -0.05, -0.05),
    # Loudness: the strongest single cue for anger against sadness.
    "level_db mean": (0.90, -0.15, 0.05, 0.30, -0.25, -0.75),
    "level_db sd": (0.15, 0.05, -0.05, 0.05, -0.15, -0.05),
    "level_db min": (0.20, -0.10, 0.05, 0.10, 0.05, -0.25),
    "level_db max": (0.60, -0.10, 0.00, 0.20, -0.25, -0.45),
    "level_db first": (0.20, 0.00, 0.00, 0.10, -0.05, -0.20),
    "level_db last": (0.20, -0.05, 0.05, 0.05, -0.05, -0.15),
    # Length: slow for disgust, a little slow for sadness, quick for neutral and fear.
    "length_ratio mean": (0.05, 0.55, -0.25, -0.10, -0.45, 0.20),
    "length_ratio sd": (0.05, 0.15, -0.05, 0.00, -0.15, 0.00),
    "length_ratio min": (0.00, 0.10, -0.05, 0.00, -0.10, 0.05),
    "length_ratio max": (0.10, 0.25, -0.10, 0.00, -0.25, 0.05),
    "length_ratio first": (0.05, 0.10, 0.00, 0.00, -0.10, 0.00),
    "length_ratio last": (0.00, 0.15, -0.05, 0.05, -0.15, 0.05),
    "stress none": (-0.05, 0.00, 0.00, -0.05, 0.05, 0.05),
    "stress accent": (0.05, 0.00, 0.00, 0.05, 0.00, -0.05),
    "stress emphasis": (0.10, 0.05, 0.00, 0.05, -0.10, -0.05),
    "movement fall": (0.10, 0.05, -0.05, 0.00, 0.00, 0.00),
    "movement rise": (-0.05, 0.00, 0.10, 0.05, 0.00, -0.05),
    "movement fall-rise": (0.00, 0.05, 0.00, 0.00, 0.00, 0.00),
    "movement rise-fall": (0.05, 0.05, -0.05, 0.10, -0.05, -0.05),
    "movement level": (-0.10, -0.05, 0.05, -0.10, 0.10, 0.10),
    # Unmeasurable pitch points to a creaky, breathy or whispered voice.
    "unvoiced words": (-0.10, 0.10, 0.00, -0.15, 0.00, 0.20),
    "pauses": (0.05, 0.10, 0.00, -0.05, -0.10, 0.05),
}
