<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/talkaway-dark.svg">
    <img src="docs/logo/talkaway-light.svg" alt="TalkAway" width="460">
  </picture>
</h1>

**Talk with someone who speaks another language. Your own computer does the translating.**

You speak, it listens, and it says the translation aloud. The other person answers in their language, and you
hear yours. There is no account and no subscription, and nobody else hears the conversation: everything
runs on a computer you own. Your phone can use it from anywhere.

<p align="center">
  <img src="docs/screenshots/translate-dark.jpg" alt="The app: one large button, two languages, and a conversation in English and German" width="58%">
  &nbsp;
  <img src="docs/screenshots/phone.jpg" alt="The same app on a phone" width="27%">
</p>

> [!WARNING]
> **Translations can be wrong, even when they sound right.** In our own tests a departure time moved by an hour
> and an allergy changed. Do not rely on this app for medical, legal or safety matters: use a qualified interpreter.
> **In an emergency, call your local emergency number.** Do not use this app to reach help.

## What is it for?

- **Talking face to face.** With family, neighbours, guests or people you meet when travelling. Tap one button and
  talk; the app works out who is speaking.
- **Calls.** Speak your language in Teams, Zoom, WhatsApp or Discord, and the other person hears theirs.
- **News, videos and talks.** See what is said as large subtitles in your language.
- **Typing.** Write a sentence and the app says it in the other language.
- **Away from home.** Leave the computer on at home and use your phone as the microphone and speaker.

It hears about 100 languages, translates nearly all of them, and speaks 60. How well depends on the language:
large European languages work best. Hindi, Bengali, Tamil, Persian, Amharic, Burmese and about 35 more now also work
without a graphics card. **Swahili, Hausa, Yoruba, Somali and Nepali still go wrong often**;
[Models](docs/MODELS.md) shows which languages work well.

## Why not a normal translation app?

| | This app | Most translation apps |
| --- | --- | --- |
| Where your voice goes | Your own computer | A company's servers |
| Internet | Only to download the models once, and for your phone when you are away | Usually needed |
| Cost | Free, open source | Free with limits or adverts, or paid |
| What you need | A computer, also an older one | A phone |
| Quality | Good, but makes mistakes | Often better in smaller languages |

## What do I need?

A Windows, Mac or Linux computer with 8 GB of memory and 2 to 6 GB of free disk space. **A graphics card is not needed.**
An old computer with 4 GB of memory and two processor cores is enough for many languages, but slower.
You only choose the two languages. The app picks the best models for them and for your computer by itself:

| Your computer | What it uses | A spoken sentence takes |
| --- | --- | --- |
| Two processor cores, 4 GB of memory | Cohere Nano, Parakeet or TinyASR; NLLB 600M; lighter voices | about 3 to 7 s |
| No graphics card, or a small built-in one | Cohere Nano, Parakeet or TinyASR, with a small Whisper; NLLB 600M | about 1 to 2 s |
| A graphics card (AMD, NVIDIA or Intel) | Cohere Nano with Whisper turbo; NLLB 1.3B | about 1 to 2 s |
| Windows and a graphics card with 8 GB or more | Cohere Transcribe 2 with Whisper turbo; NLLB 1.3B | about 2 s |

A Mac always works like the first row: about 2 s on a small test Mac (M2 Pro, shared). So does Linux with an AMD or
NVIDIA card, because only Intel graphics help there.

Found a better model? You can paste its link in the app. See **[which models were tested](docs/MODELS.md)** first, with
the results and the ones that did not make it.

## Install

### Windows

1. On this page, choose **Code -> Download ZIP**, and extract it, for example to your Documents folder.
2. Open the folder and double-click **Install TalkAway**. It takes a few minutes and adds **TalkAway** to
   the Start menu and the desktop.
3. Start **TalkAway** and choose your languages. It downloads its models once (1.5 to 6 GB), and then works
   without the internet.

### Mac and Linux

1. Open the **Terminal** app, paste this line and press Enter. It takes a few minutes and adds **TalkAway** to your
   apps:

   ```bash
   curl -LsSf https://raw.githubusercontent.com/Ruuuuuubi/talkaway/main/install.sh | sh
   ```

2. Open **TalkAway** (Mac: press Cmd + Space and type its name; Linux: look in the app menu) and choose your
   languages. It downloads its models once (1.5 to 6 GB), and then works without the internet.
3. On a Mac, allow the microphone when it asks. If TalkAway hears nothing later, switch it on under **System Settings ->
   Privacy & Security -> Microphone**.

A Mac needs an Apple chip (M1 or newer) and macOS 14 or newer.

<details>
<summary>What does that line do?</summary>

It runs [install.sh](install.sh), which you can read first. The script puts the app in the folder `TalkAway` in your home
folder. It needs no administrator rights. Only if your Linux computer misses the sound package PortAudio, it asks to
install that. Run the same line again to update.

If Linux says that `curl` is not found, use `wget -qO-` in place of `curl -LsSf`.
</details>

<details>
<summary>Remove it again</summary>

Switch off **Options -> Start with the computer** if you used it, and quit TalkAway. Then delete:

- **Windows:** the project folder, the two TalkAway shortcuts, and `%LOCALAPPDATA%\talkaway`.
- **Mac:** in your home folder, `TalkAway`, `Applications/TalkAway` and `Library/Application Support/talkaway`.
- **Linux:** in your home folder, `TalkAway`, `.config/talkaway`, `.local/share/talkaway`, `.cache/talkaway` and
  `.local/share/applications/talkaway.desktop`.
</details>

## How to use it

Choose your language and the other person's at the top, tap the big button, and talk. Pause briefly after each
sentence, and let the app finish speaking before you go on: it does not listen while it speaks. The button shows what the app is doing: listening, translating, speaking or asleep. **Stop** or `Esc`
silences it at once.

- **It picked the wrong language?** Tap **Redo as ...** under the sentence.
- **It is asleep?** After 5 minutes without use it frees your computer's memory. Tap the button to wake it.

<details>
<summary><b>Use your phone, at home or away</b></summary>

Your phone and computer find each other through [Tailscale](https://tailscale.com/download), a free app that connects
your own devices privately. You do not have to change your router.

1. Install Tailscale on the computer and the phone, and log in with the same account.
2. In the translator, open **Options -> Phone** and follow the steps. Each one shows when it is done.
3. Open the address it shows on your phone, and tap the big button.

On Linux, run `sudo tailscale set --operator=$USER` once, so that TalkAway can open the phone connection.

The computer must be switched on and awake. **Options -> Start with the computer** keeps the translator ready.
</details>

<details>
<summary><b>Translate a call</b></summary>

1. Install a virtual audio cable, for example the free [VB-CABLE](https://vb-audio.com/Cable/).
2. In the call app, choose the cable ("CABLE Output") as the microphone.
3. In the translator, choose **Call** above the big button. Set "Send to the call" to "CABLE Input", and "Their
   voice" to where the call's sound can be recorded: a second cable, or a loopback input of your sound card.
4. Wear headphones, and tap the big button.

This was tested with simulated calls, not yet in a real one.
</details>

<details>
<summary><b>Subtitles for news and videos</b></summary>

Choose **Subtitles** above the big button. Pick the microphone (for a TV in the room) or this computer's own sound (an
input such as "Stereo Mix"), and tap the big button. Text appears a few seconds after it is said.

![Subtitle window](docs/screenshots/subtitles.jpg)
</details>

<details>
<summary><b>More screenshots</b></summary>

| | |
|---|---|
| ![Light theme](docs/screenshots/translate-light.jpg) | ![Phone setup](docs/screenshots/phone-setup.jpg) |
| Light theme | Phone setup, with an example address |
| ![Models](docs/screenshots/options-devices.jpg) | ![Speed test](docs/screenshots/speed-test.jpg) |
| Choosing models | Testing the speed of your computer |
| ![Storage](docs/screenshots/storage.jpg) | ![Call](docs/screenshots/listen-call.jpg) |
| What uses disk space | Setting up a call, with example devices |
</details>

## Privacy

Your voice, the text and the translations stay on your computer. The app goes online only to download models and
voices. It keeps the last 30 sentences as recordings on your computer to help find faults; switch that off under
**Options -> This app**. If you use your phone, the sound travels encrypted between your own devices.

**Did you install TalkAway before 28 December 2026? Please update it: install it again in the same way.** In the earlier versions, a package
inside the app told Google Analytics about each start (its version, your operating system and an ID for the computer, no speech
or text), and on Windows another one gave usage events to Windows. Both are switched off now, and a [test](docs/TECHNICAL.md#strict-rule-nothing-goes-out)
that watches the whole app stops a new version if anything goes out.

## For developers

- **[Technical notes](docs/TECHNICAL.md):** how it works, measured speeds, tests, design decisions, known problems.
- **[Models](docs/MODELS.md):** what was tested, the results, and how to suggest another one.

It is a Python program with a small web page: Silero VAD, Whisper with Cohere Transcribe, Parakeet or TinyASR, NLLB-200 and
Piper. Whisper runs through DirectML or OpenVINO.

## Licences

The app is open source: [GPL-3.0-or-later](LICENSE). It comes without any warranty. The models it downloads have
their own licences:

| Model | Licence |
| --- | --- |
| **NLLB-200** (translation) | **CC-BY-NC-4.0: not for commercial use** |
| Whisper | MIT (turbo), Apache-2.0 (small, large-v3) |
| Cohere Transcribe 2 and Cohere Transcribe 2 Nano | Apache-2.0 |
| Parakeet TDT 0.6B v3 (NVIDIA) | CC-BY-4.0 |
| TinyASR (Telegram), also its [engine](src/translator/tinyasr), which comes with the app | Apache-2.0 |
| Piper voices | one per voice, see its model card |

Because of NLLB-200, use the app for private and other non-commercial purposes.

The letters in the logo are Nunito (SIL Open Font License 1.1).
