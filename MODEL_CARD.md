# Model card

## What the model is

| Model | Job | Origin |
|---|---|---|
| `unificado.onnx` (version 2026-12-25, about 8 MB) | 295 words, or no sign | Trained by this project only on PopSign ASL v2.1. Weights: CC BY 4.0 |

Input: MediaPipe Holistic landmarks (points of hands, upper body, lips and eyes) of one sign. Output: a word and a score.

SHA-256 of the file: in `config/asl/config.json`. The app checks it.

«TV», which the previous version knew, is not in this model.

The tables below also show our previous setup (a third-party model for 250 words plus our own for 46 more), only for comparison. It is not part of this repository.

## Intended use

Learning, demos, research and feedback: live subtitles for **single signs** from a fixed list of 295 words.

## Not for

- Translating ASL. The model does not understand ASL grammar.
- Replacing an interpreter.
- Medical, legal, emergency, police, work or school decisions.
- Identifying people or watching people.

SeeMyWords shows single words. It is not a translator.

## Data

- PopSign ASL v2.1 phone videos: 24,444 training-split clips from **58 signers**. 8 of those signers were kept apart to choose settings; the other 50 trained the model.
- Tested with 4,399 test-split clips from **10 other signers**.

See [CREDITS.md](CREDITS.md) for licences.

## Results

Same test clips for both (295 words; 3,709 clips of the first 249 words, 690 of the 46 added later, 5,695 windows with no sign). «Shown» means the word reaches the screen at the default subtitle threshold.

| Measure | This model (threshold 0.77) | Previous setup (0.55) |
|---|---|---|
| First 249 words, shown right | 75.0 % | 77.8 % |
| 46 added words, shown right | 78.7 % | 73.5 % |
| First 249 words, shown wrong | 6.0 % | 5.5 % |
| 46 added words, shown wrong | 2.6 % | 8.3 % |
| A word when nobody is signing | 2.5 % | 3.5 % |
| First 249 words, best guess right | 83.3 % | 85.2 % |
| 46 added words, best guess right | 82.9 % | 76.2 % |

- The threshold was chosen on the 8 validation signers for at most 3.5 % false words (3.48 % there).
- Only 10 test signers: the real accuracy for another person can easily be 5 to 10 points higher or lower.
- The previous setup's score for the first 250 words is probably optimistic (its base model may have seen several clips).
- These are prepared clips, cut to one sign. Live webcam use can be worse.
- **Not tested with Deaf signers in live use.** Tested only on Windows 11.

## Limits and bias

- **Few signers.** 58 signers in the training data and 10 in the test cannot show the variety of real signing: age, skin tone, body, clothes, region, variants such as Black ASL, speed and style.
- **Phone video.** Data was recorded with phone cameras. A webcam has another angle and distance.
- **Lighting and background.** Dark rooms, strong light behind you and hands near the face can fail.
- **Left-handed signers.** We have not measured accuracy for them. It may be worse.
- **One sign at a time.** Fingerspelling, classifiers, facial grammar, space and movement between signs are not supported.
- Some signs look alike and get mixed up.
- The list of words came from the datasets, not from Deaf users of this app.
- One word in English or Spanish cannot carry the full meaning of a sign.

## Your own signs

Signs that you teach are compared with your own examples, using inner layers of the model. Nothing is retrained. Expect mistakes, especially for other people.

Measured on prepared clips: you teach 3 or 5 examples of each word, then other clips of the same person are tested. «Never seen» words were left out of a copy of the model trained only for this test.

| Words taught, examples | Words never seen: this layer / previous layer |
|---|---|
| 5 words, 3 examples | 73 % / 78 % |
| 5 words, 5 examples | 81 % / 86 % |
| 20 words, 3 examples | 55 % / 47 % |
| 20 words, 5 examples | 64 % / 56 % |

About 1 or 2 of every 100 other signs are wrongly taken as one of your words. 4 signers; live use was not measured.

When the app gets a new model, your words are kept: they are read again from your examples. If a word's examples no longer look alike to the new model, the word is kept and marked as doubtful in **My signs**. On 4 signers, 89 held-out clips: 88.8 % recognised before the model change and 88.8 % after.

## Feedback

Tell us about errors with the **Wrong word** issue template.
