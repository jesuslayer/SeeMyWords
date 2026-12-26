# Privacy

*Simple words first. SeeMyWords is made to keep your data on your computer.*

## What stays on your computer

- The camera picture is processed on your computer. The app does **not** send it anywhere.
- The app has no accounts, no ads and no analytics of its own.
- Video is saved **only** when you press record.

Files the app can make:

| File | What is inside |
|---|---|
| Recorded session (`salidas\*.mp4`, `*.srt`) | Video and subtitles |
| Text file for OBS | The current subtitle |
| Test mode file (`*.csv`) | Words, times and numbers. No video |
| Signs you teach (`%USERPROFILE%\SeeMyWords\mis_senas\`) | Movement data (points). No video |
| `%USERPROFILE%\SeeMyWords\ajustes.json` | Your settings |
| Recordings for developers (`data\`) | Movement data (points). No video |
| Backup copy (a `.zip` where you choose) | Made only when you press **Save a copy** |
| Share file (`seemywords_*.zip`) | Made only when you choose to share |

With the installed app, all these files are inside `%USERPROFILE%\SeeMyWords`. There is also a small technical log there (`.log`), with errors and no video; it is not sent anywhere. If you run the app from source, recordings, subtitles and test files stay in the app folder.

## Your signs and settings are outside the app folder

They are in your user folder, `%USERPROFILE%\SeeMyWords` (for example `C:\Users\<you>\SeeMyWords`). Updating, moving or deleting the app does **not** remove them. The **My signs** window shows the folder and has a button to open it. (If the app cannot write there, it keeps them inside the app folder and tells you.)

## Backup copy

**My signs** > **Save a copy** makes one `.zip` with your words, their recordings and whether each is on. **Restore from a copy** adds them back and removes nothing.

The backup is for **you**. It is not a contribution and nothing is sent. It has no name of you or your computer and no file paths, but it holds the words you typed and your movement data, **including all face points**. Do not share it or post it. To help others, use **Share** instead.

## Delete everything

1. Close the app.
2. Delete the folder `%USERPROFILE%\SeeMyWords`.
3. Delete `mis_senas`, `ajustes.json`, `salidas` and `data` inside the app folder, and inside older copies of the app folder. If you skip this, old signs can be copied back at the next start.
4. Delete the backup and share files you saved in other places.

Other things that use the internet: installing Python packages, downloading model files, and the optional developer tools that download datasets. MediaPipe and other packages are made by other people. We did not check them for their own network use.

## What a share file contains

- For each take: **points** of your hands, body and face position, frame by frame.
- **No video, no photos, no sound.**
- Face: only a few reference points are kept, not the full face mesh. The body points also include rough positions of nose, eyes, ears and mouth.
- The word you typed, and your note about the variant.
- Your level (Deaf, native or fluent, learner), main hand, sign language and region (if you write them), and app language.
- Your consent, that you are 18 or older, the licence (CC BY 4.0), the app version, the date, and timing of the frames.
- A random **contribution code**, like `SMW-XXXX-XXXX-XXXX`. It is not made from your name or your computer.

Do not write your name or other private things in the word or note fields.

## Movement data may identify you

Points are not video, but **they may still identify a person**: body shape, proportions and the way you move and sign are personal. People who know you might recognise your signing. We cannot promise that a share file is anonymous.

## Sharing

- Nothing is sent automatically. You choose the file and you send it.
- An upload page is **not open yet**.
- A file attached to a public GitHub issue is **public**. Anyone can copy it.
- Share only your own signing. You must be 18 or older.

## Removal

Keep your contribution code. To ask for removal, open an issue with the code.

We will delete the file from our collection and leave it out of future training and releases.

**Limits.** We **cannot**:

- take it out of models that are already released,
- delete copies that other people already downloaded,
- remove it from the public history of a website in every case,
- prove who you are: the code is the only link. Whoever has the code can ask for removal.

The licence CC BY 4.0 cannot be taken back for copies already shared.

## Other people on camera

The face mask covers **one** person. Ask everyone in the picture before you record or stream. Hiding a face also removes meaning for people who sign.
