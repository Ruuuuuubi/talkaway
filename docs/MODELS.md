# Models: which to use, and which were tested

On **Automatic**, the normal setting, the app picks the models for your computer and your two languages. This page
explains the choice and lists everything that was tested, so nobody has to test it again.

## Which to use

| Your computer | Speech to text | Translation | Download |
| --- | --- | --- | --- |
| **Windows, graphics card with 8 GB or more** (AMD, NVIDIA) | Cohere Transcribe 2 + Whisper turbo | NLLB 1.3B | about 6 GB |
| **Graphics card with less memory** (AMD, NVIDIA, Intel Arc) | Cohere Nano + Whisper turbo | NLLB 1.3B | about 4.5 GB |
| **Built-in graphics** (Intel) | Cohere Nano + Whisper turbo | NLLB 1.3B, or 600M with less than 16 GB of memory | about 3 GB |
| **Built-in graphics** (AMD), or **no graphics card** | Cohere Nano and TinyASR + Whisper small | NLLB 600M | about 1.5 GB |

**An old or cheap computer** (8 GB of memory or less, or two processor cores) uses the last row, with lighter voices. If
the newer model writes both of your languages, the app does not load Whisper for writing at all. Measured on 2026-12-27 on
a Linux server that was limited to two cores and 2 GB for the app: 3.0 s for a sentence of about 3 s, with 1.7 GB of memory. Two cores
of an ARM server took 6.6 s and 2.5 GB. Two cores of a fast desktop with Windows took 4.3 s for about 5 s of speech, with 2.5 GB. A real old laptop was not tested, and will be slower.

Why two speech models: Whisper hears about 100 languages and finds out which one is spoken. The newer models
write the text better, but only in their own languages. The app uses each for what it does best, by itself.

- **Cohere Transcribe 2** and **Cohere Nano** write Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean,
  Polish, Portuguese, Spanish and Vietnamese.
- **Parakeet v3** writes Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German,
  Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak,
  Slovenian, Spanish, Swedish and Ukrainian. Since 2027-01-01 Automatic uses it only for Maltese, and TinyASR for the others that Cohere
  does not know. You can still choose it in Options: it is the fastest.
- **TinyASR** (since 2027-01-01) writes 71 languages, in packs of about 35 MB. Without a graphics card the app uses it for all that Cohere does not know.
  These are new, as Parakeet does not know them either:
  Afrikaans, Albanian, Amharic, Armenian, Assamese, Azerbaijani, Bashkir, Belarusian, Bengali, Bosnian, Burmese, Cantonese, Georgian, Gujarati,
  Hebrew, Hindi, Icelandic, Indonesian, Kannada, Kazakh, Khmer, Lao, Macedonian, Malay, Malayalam, Marathi, Mongolian, Norwegian,
  Persian, Punjabi, Serbian, Sinhala, Tajik, Tamil, Tatar, Telugu, Thai, Turkish, Turkmen, Urdu and Uzbek.
- **Cohere knows only one of your two languages?** It writes that one, and TinyASR or Whisper writes the other.
- **You have a fast processor but no graphics card?** You can choose Cohere Transcribe 2 in Options. It takes about
  0.7 s for a 5 s sentence on a fast desktop, and 2.6 GB of memory.
- **None of them knows your language and you have no graphics card?** This is so for Swahili, Hausa, Yoruba, Somali and Nepali, among
  others. Whisper small makes many mistakes in smaller languages. In a test with Hindi, "lives in a small house near the river" became "watches in a hot tub near the
  river". Try Whisper turbo on the processor: 1.3 s for a 5 s sentence on a fast desktop, about 5 s on a laptop.

What is measured and what is not: the figures below come from one Windows desktop (Ryzen 9 5900X, Radeon
RX 9070 XT). Intel built-in graphics were measured with Whisper on a Core Ultra 7 258V laptop. **AMD built-in
graphics and NVIDIA cards were not tested.** With less than 3 GB of graphics memory of its own, the app uses the
processor, which was as fast as the graphics card for the small model; you can choose the graphics in Options. **Options -> Speed test** measures your own computer.

## Speech to text: results

180 recordings of real people reading (the public FLEURS set: 30 sentences each in English, German, French,
Spanish, Polish and Dutch), on 2026-12-22 and 2026-12-27. "Wrong words" counts every word that is missing, added or different,
including harmless spelling differences. Noise is background noise 10 dB below the voice.

| Model | Runs on | Wrong words, quiet | Wrong words, noise | Time for 5 s of speech | Added memory |
| --- | --- | --- | --- | --- | --- |
| **Cohere Transcribe 2** | graphics card and processor | **2.7 %** | **4.1 %** | 0.5 s | 1.8 GB on the card, 0.6 GB |
| Cohere Transcribe 2 | processor | the same model | the same model | 0.7 s | 2.6 GB |
| **Cohere Transcribe 2 Nano** | processor | 4.7 % | 7.9 % | 0.2 to 0.3 s | 0.8 GB |
| **Parakeet TDT 0.6B v3** | processor | 5.2 % | 10.3 % | **0.15 s** | 1.2 GB |
| **Whisper large-v3** | graphics card | 3.9 % | 10.1 % | 3.1 s | 6 GB on the card (estimate) |
| **Whisper large-v3 turbo** | graphics card | 4.7 % | 13.6 % | 0.4 s | about 2.7 GB on the card |
| Whisper large-v3 turbo | processor | 4.7 % | 13.7 % | 1.3 s | 1.9 GB |
| TinyASR | processor, one core | 8.3 % | 16.7 % | 0.6 s | 0.1 GB |
| Whisper small | processor | 11.6 % | 27.2 % | 0.5 s | 0.8 GB |
| Nemotron 3.5 streaming 0.6B | processor | 12.5 % | 29.9 % | 1.2 s | 0.9 GB |

Thirty sentences per language is a small test: treat differences under about one percentage point as equal.

### Languages that Whisper barely knows

30 recordings of real people per language (FLEURS), on 2027-01-01. Above 100 % a model also invents words. For Thai and
Burmese, which have no spaces between words, letters are counted.

| Language | TinyASR, quiet | TinyASR, noise | Whisper turbo, quiet | Whisper turbo, noise | Whisper small, quiet |
| --- | --- | --- | --- | --- | --- |
| Hindi | **14 %** | 17 % | 37 % | not finished | 82 % |
| Bengali | **14 %** | 14 % | 90 % | not finished | 102 % |
| Amharic | **16 %** | 21 % | 137 % | not finished | 118 % |
| Persian | **9 %** | 10 % | 31 % | 35 % | not tested |
| Tamil | **27 %** | 33 % | 67 % | 85 % | not tested |
| Kazakh | **8 %** | 11 % | 17 % | 42 % | not tested |
| Latvian | **8 %** | 11 % | 20 % | 32 % | not tested |
| Thai (letters) | **6 %** | 10 % | not tested | not tested | not tested |
| Burmese (letters) | **5 %** | 11 % | not tested | not tested | not tested |

TinyASR gave no text for one of these 540 recordings. It takes 1 to 1.5 s for 5 s of speech on one core of a fast desktop, and its process about 0.2 GB of memory. On a real old
computer it was not tested. For the other languages the choice follows the
[comparison by TinyASR's own developer](https://dkaraush.github.io/tinyasr/benchmark.html), which agrees with these
tests on which languages Whisper barely knows.

**Which language was spoken?** TinyLID (4 MB, part of TinyASR) told the first seven languages from English in 209 of 210 quiet
recordings and 204 of 210 with noise. Whisper small: 209 and 192. The difference comes from Amharic and Kazakh. So for these languages TinyLID decides.

### TinyASR or Parakeet?

30 FLEURS recordings per language, wrong words in quiet and with noise, on 2027-01-01:

| Language | TinyASR | Parakeet v3 |
| --- | --- | --- |
| Bulgarian | **8.5 / 14.3 %** | 10.2 / 18.9 % |
| Czech | **9.6 / 16.8 %** | 10.2 / 24.2 % |
| Hungarian | **15.0 / 18.6 %** | 18.4 / 22.2 % |
| Romanian | **11.5 / 21.5 %** | 14.5 / 30.0 % |
| Russian | 4.9 / 12.2 % | **4.1 / 10.6 %** |
| Swedish | 17.7 / 26.9 % | 16.4 / 29.2 % |
| Average | **11.2 / 18.4 %** | 12.3 / 22.5 % |
| Download | **35 MB** | 630 MB |
| Added memory | **0.2 GB** | 1.2 GB |
| Time for 5 s of speech | 0.4 to 1.2 s | **0.2 s** |

So TinyASR is the better choice for most of these languages, above all where memory and internet are scarce.

## Translation: results

chrF compares a translation with one written by a person, from 0 to 100. Higher is better, but a free and
correct translation also loses points, so small differences mean little.

| Model | Everyday sentences | Longer sentences (FLEURS) | Time, everyday / longer | Added memory | Licence |
| --- | --- | --- | --- | --- | --- |
| **NLLB-200 1.3B** | 77.7 | **60.8** | 1.0 / 2.0 s | 1.4 GB | non-commercial |
| **NLLB-200 600M** | 72.8 | 58.1 | **0.5 / 1.1 s** | 0.7 GB | non-commercial |
| MADLAD-400 3B | **77.9** | not tested | 1.7 s | 2.9 GB | Apache-2.0 |
| Hy-MT3 1.8B | 68.5 | 58.6 | 1.0 / 1.8 s | 1.9 GB | Apache-2.0 |

Everyday: 16 sentences in ten directions between five languages. Longer: 15 sentences in twelve directions between
six languages. Processor only.

**Every one of these models makes serious mistakes now and then.** In these tests both NLLB
models turned a German departure time of 8:30 ("halb neun") into 9:30, and "allergic to nuts" once became "allergic
to polyps". That is why the app carries a warning about medical and emergency use.

## Tested and not used

Please do not suggest these again unless something has changed, such as a new version or format.

| Model | For | Result |
| --- | --- | --- |
| Hy-MT3 1.8B (4-bit ONNX) | translation | No better than NLLB 600M on everyday sentences, and no faster than NLLB 1.3B. Gives nonsense on the graphics card through DirectML. The original, larger versions were not tested. |
| MADLAD-400 3B (CTranslate2, 8-bit) | translation | As good as NLLB 1.3B, but slower, twice the memory, and sometimes left out or invented part of a sentence. |
| Nemotron 3.5 streaming 0.6B (4-bit ONNX) | speech | Far more wrong words than Whisper turbo. Does not load on DirectML. |
| TinyASR (Telegram) for English, German, French, Spanish, Polish and Dutch | speech | Clearly better than Whisper small with a tenth of the memory, but not as good as Cohere Nano or Parakeet. In use for other languages, see above, and you can choose it in Options for a very weak computer. |
| TinyASR on an AI chip (NPU) | speech | Has no version for it. It needs only one processor core. |
| Whisper large-v3 turbo on an Intel NPU | speech | Compiles, but the first run stops with a driver time-out (Core Ultra 7 258V, Linux). |
| Whisper small on a graphics card | speech | No faster than on the processor. |
| Whisper versions trained for one language | speech | Better in that language, but one that was tried wrote every other language as its own. |
| Hibiki-Zero | speech to speech | NVIDIA only, four languages into English only. Not run. |
| MOSS-TTS-Nano | voice | About 2 s slower per sentence than Piper, 2 GB of memory, few smaller languages. |

**Looked at, not tested:** MiLMMT-46 4B (needs llama.cpp), Hy-MT2 1.8B (36 languages, too few), Supertonic 3
(voices, 31 languages), Hy-MT3 7B and 30B. Cohere Nano on
a graphics card is no faster than on the processor (0.24 to 0.86 s against 0.20 s).

## Use a model that is not in the list

**Options -> Models and speed -> Add another model.** Paste a Hugging Face link. The app checks it before
downloading anything, and shows the size and licence. These formats work:

| Kind | Format | Example |
| --- | --- | --- |
| Whisper | OpenVINO | `OpenVINO/whisper-medium-int8-ov` |
| Whisper | ONNX, fp16 (Windows graphics cards) | repositories named `onnx-community/whisper-...` |
| NLLB-200 | CTranslate2 | repositories with `ct2` in the name |

The original PyTorch version of a model does not work; look for a converted copy. Only weight and settings files
are downloaded, never program code. To remove an added model, delete it in the Storage tab.

## Suggest a better model

Open an issue with the link, the licence, the languages, and what makes it better than the ones above. It has
to run on Windows without a separate program, and the licence has to allow free use.
