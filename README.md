# SeeMyWords

**I always had the words. Now you can see them.**

[Español](README.es.md)

![SeeMyWords main window: a big coral "Live subtitles" button, then "Teach a sign", "My signs" and "Camera only"](docs/main.png)

![Teach a sign window: "What word is it?", a box to type the word, and a Next button](docs/teach.png)

SeeMyWords is a Windows app. It watches your webcam. You sign one word in American Sign Language (ASL). The word appears as a live subtitle.

It runs on your own computer. Your video stays on your computer.

This project is early. **Deaf signers have not tested it yet.** The maintainer is hearing and does not sign. We want to build this **with** Deaf signers. The name, the direction and the features are open to your feedback.

## What it does

- Shows live subtitles for single signs, one at a time.
- Knows a list of 295 words. You can teach it your own signs too.
- Shows subtitles in English or Spanish. The app can be in English or Spanish.
- Lets you teach your own sign: type the word, sign it 5 times. It works right away on your computer.
- Can hide your face with a simple mask or pixels.
- Can save a video and a subtitle file (.srt). Only when you press record.
- Can write the subtitle to a text file, for OBS.
- Has three looks: Ocean, Pink paper and Dark (control "Style" in the side panel).

## What it does NOT do

- It does **not** understand ASL grammar. ASL is a full language. This app only knows single signs from a list.
- It does **not** translate conversations or sentences.
- It is **not** an interpreter. It does not replace an interpreter.
- **Do not use it for medical, legal or emergency situations.**

The model learned from PopSign clips, which were recorded for an educational game. Please read [MODEL_CARD.md](MODEL_CARD.md).

## Results

We tested on PopSign video clips from 10 signers who are not in our training data. These are not real live use: 4,399 clips with a sign, and 5,695 moments without one. With so few signers, the real numbers could be about 10 points higher or lower.

| Test | Result |
|---|---|
| Correct word shown, 249 words with fewer training clips | 75.0 % |
| Correct word shown, the other 46 words | 78.7 % |
| A word appears when nobody is signing | 2.5 % |

Please note:

- When it is not sure, the app shows nothing.
- With your webcam, results may be **worse**.
- Deaf signers have **not** tested it.
- It was tested **only on Windows 11**.

## Install

For most people. No Python needed.

**What your PC needs**

| | Minimum (use **Fast** quality) | Recommended (**Normal** quality) |
|---|---|---|
| Windows | 10, version 1903 or newer, 64-bit | 11, 64-bit |
| Processor | Intel Core i5 of 8th generation, or similar | Intel Core i5 of 12th generation, AMD Ryzen 5 5600, or newer |
| Memory | 8 GB | 8 GB or more |
| Free disk space | 1 GB | 1 GB |
| Webcam | 640 x 480, 30 pictures per second | The same, with good light |

No graphics card is needed. After you install it, no internet is needed. It does not run on Mac, Linux, phones or tablets.

This table is an **estimate**. We only tested one Windows 11 PC (Intel Core i9-13900HX), and we limited the app to its slower cores to copy an older PC. There, Fast quality ran at about 15 pictures per second, the least we recommend. If your PC is too slow, the app tells you. Tell us how it runs on your PC: tick **Technical details (FPS)** in the **Show** card to see the speed.

1. Download [**SeeMyWords-Setup.exe**](https://github.com/jesuslayer/SeeMyWords/releases/download/v0.3.1/SeeMyWords-Setup.exe) (132 MB). All versions are on the [Releases page](https://github.com/jesuslayer/SeeMyWords/releases).
2. Open it. No administrator password is needed.
3. Start **SeeMyWords** from the Start menu. The sign model is already inside.

### The blue "Windows protected your PC" screen

The installer is **not signed yet**, so Windows SmartScreen does not know who made it and shows this screen. Some antivirus programs may warn too.

Check the file first. In PowerShell, in your Downloads folder, run:

```powershell
Get-FileHash .\SeeMyWords-Setup.exe -Algorithm SHA256
```

The long code must be the same as in `SHA256SUMS.txt` on the Releases page (capital or small letters do not matter). This shows the file arrived complete and unchanged. It does not prove who made it.

Only if you downloaded it from this project's Releases page **and** the code matches: press **More info**, then **Run anyway**. Otherwise, delete the file.

To remove the app, use Windows **Settings** > **Apps**. Your signs and settings are **not** deleted.

## Model files (only to install from source)

Model files are **not** in this Git repository. They are too large for it.

| File | Where to put it | Where to get it |
|---|---|---|
| `unificado.onnx` (295 words) | `config/asl/` | [Download unificado.onnx](https://github.com/jesuslayer/SeeMyWords/releases/download/v0.1.0/unificado.onnx) |

Without this file, the app cannot recognize signs.

The app checks that the file is the right one. Its SHA-256 is:
`add0e609bf1c8d4ebbe82c68b78323f847c638e8421333cdc90bb1c0c696f3ba`

## Install from source (developers)

You need Windows 11, a webcam, [Python 3.11](https://www.python.org/downloads/) and [Git](https://git-scm.com/). The download is large (more than 1 GB is possible).

1. Get the code. Use the green **Code** button, or run `git clone https://github.com/jesuslayer/SeeMyWords.git`. Or download the ZIP and unzip it.
2. Open PowerShell inside the project folder.
3. Run these lines:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

4. Put `unificado.onnx` in `config\asl` (see above).
5. Open `SeeMyWords.bat`, or run `.\.venv\Scripts\python.exe app.py`.

The app starts in English. To change the language, scroll down the side panel to the language list.

`requirements.txt` includes `requirements-app.txt` (what the app needs to run) and adds the training tools. To run the app only, `requirements-app.txt` is enough.

To build the installer (needs [uv](https://docs.astral.sh/uv/) and [Inno Setup 6](https://jrsoftware.org/isinfo.php)):

```powershell
uv run --no-project --managed-python --python 3.11 tools\construir.py
```

## Use

1. Put good light on your face and hands.
2. Sit so the camera sees you from the chest up. Both hands must stay in the picture.
3. Press **Live subtitles**.
4. Sign one word. Pause, or lower your hands. Then sign the next one.

**Camera:** choose it by name in the **Camera** list. Programs that pretend to be a camera (OBS, for example) are in the list too.

**Quality:** use **Normal**. **High** is slower and may miss signs.

## Teach your own sign

1. Type the word.
2. Press **Record** once. Make the sign, then lower your hands. The next takes start by themselves, 5 in total. Press **Pause** or the space bar to stop.
3. Press **Finish**. It works right away on your computer.

It is **not perfect**. We simulated it with PopSign clips and words the model had never seen. With 5 words taught and 5 examples each, it found the word in 81 % of tries (588). With 20 words, 64 % (2,265). It took other signs by mistake in about 1 to 2 % of the tries. Nobody has tested it live yet.

Sharing is optional. Nothing is sent by the app. See [PRIVACY.md](PRIVACY.md).

## Your signs stay yours

- Your signs and settings are saved in `%USERPROFILE%\SeeMyWords`, not in the app folder. **Updating or deleting the app does not remove them.**
- Back them up: **My signs** > **Save a copy**. To get them back, also on a new computer: **Restore from a copy**. Restoring only adds.
- Coming from an older version that kept them inside the app folder? Unzip the new version over the old folder, or copy `mis_senas` and `ajustes.json` into the new folder **before** you start it. The app copies them to your user folder and leaves the originals.
- To delete everything, see [PRIVACY.md](PRIVACY.md).

## Hiding your face

In ASL, facial expression is part of the grammar. If you hide your face, **people who sign lose meaning** when they watch your video. You choose.

The mask covers one person only. Check the picture before you share it.

## Help wanted

- **Deaf ASL signers:** tell us what is wrong, what is missing, and if this is useful at all.
- **Fluent signers:** check that shared signs have the right label.
- **Everyone:** teach a sign and share it. No programming needed.
- **Developers:** other languages, installer, better tests, accessibility.

Start here: [CONTRIBUTING.md](CONTRIBUTING.md). For testing with a person: [GUIA_PRUEBA_USUARIO.md](GUIA_PRUEBA_USUARIO.md).

## For developers

Code comments are mostly in Spanish. These tests do not open the camera:

```powershell
.\.venv\Scripts\python.exe app.py --selftest
.\.venv\Scripts\python.exe tools\prueba_mascara.py
.\.venv\Scripts\python.exe tools\revisar_publicacion.py
```

`tools/prueba_fase2.py`, `prueba_fase4.py` and `prueba_mi_frase.py` need dataset files (and, for the last one, a personal vocabulary) that are not in this repository.

## Licence and credits

Code: [Apache License 2.0](LICENSE). Data and models from other people have their own licences. See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE).
