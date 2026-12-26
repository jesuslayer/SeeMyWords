# How to help

Thank you. You do not need to write code to help. Simple English is welcome. Spanish is welcome too.

We want to work **with** Deaf signers. If something here is wrong or disrespectful, please tell us.

## 1. Without programming

### Tell us what you think

Open an issue and choose **I'm Deaf and want to give feedback**, **Wrong word** or **New sign**. You can also say: "this project should not do this". That is useful.

### Teach a sign and share the file

1. Open the app.
2. Type the word.
3. Sign it 5 times.
4. Try it. It works right away on your computer.
5. Read [PRIVACY.md](PRIVACY.md).
6. If you want to share it, use the share option in the app. It makes a file, `seemywords_SMW-....zip`. **Nothing is sent automatically.**
7. Keep your contribution code. You need it to ask for removal.
8. An upload page is not open yet. For now you can attach the file to a **New sign** issue.

Please:

- Share only **your own** signing. Never record another person without their clear permission.
- You must be 18 or older to share. Do not share files about children.
- Do not copy signs from videos of other people.
- Tell us, if you want: are you Deaf, a fluent signer, or a learner? Which hand is your main hand? Which region or variant is your sign?
- Attach a share file to a public issue only if you accept that **anyone can download it**.

### Check labels

Fluent signers can help: watch how a word is signed and tell us if the label is right.

## 2. With programming

1. Fork the project and make a small change for one thing.
2. Install as in [README.md](README.md).
3. Before you send it, run:

```powershell
.\.venv\Scripts\python.exe app.py --selftest
.\.venv\Scripts\python.exe tools\prueba_mascara.py
.\.venv\Scripts\python.exe tools\revisar_publicacion.py
```

Rules for code:

- Do not add network calls in the app without asking first.
- Do not add models, videos, images or recordings to Git.
- Do not add personal paths, names or keys.
- Test privacy features with invented data, not with real people.
- New packages: pin the version and write the licence in [CREDITS.md](CREDITS.md).
- Comments: short and simple. New text in the app needs English and Spanish.

By sending code, you agree that it is under the [Apache License 2.0](LICENSE).

## 3. How contributions are reviewed

Shared signs are **not** used for training right away. All of these happen first:

1. **Consent.** The person who signed says clearly that we may use and publish it, and under which licence. No consent, no use.
2. **Checks.** We check the file: right format, no video or images, enough hand data.
3. **A fluent signer confirms the label.** If nobody can confirm it, we do not train with it.

The maintainer does not sign. The maintainer will **not** decide alone if a sign is correct.

After these steps, a sign may be used in a future model. We cannot promise that every sign will be used.

Please follow our [Code of Conduct](CODE_OF_CONDUCT.md).
