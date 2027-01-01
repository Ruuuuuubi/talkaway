# Technical notes

Background for developers: hardware findings, design decisions with their measurements, the
test suite and evaluated alternatives. The front page is [README.md](../README.md); the models have their own
page, [MODELS.md](MODELS.md).

## How it works

```mermaid
flowchart LR
    mic([Microphone]) --> vad[Speech detection<br/>Silero VAD]
    vad --> lang[Which language<br/>Whisper]
    lang --> stt[Speech to text<br/>Cohere, Parakeet, TinyASR or Whisper]
    stt --> mt[Translation<br/>NLLB-200]
    typed([Typed text]) --> mt
    mt --> tts[Voice<br/>Piper]
    tts --> spk([Speaker])
```

One Python process runs all steps (a second one runs the newer speech model, see below), with a small web page as the interface (FastAPI and plain HTML).

| Step | Runs with | Where |
| --- | --- | --- |
| Speech detection | ONNX Runtime | processor |
| Whisper | DirectML on Windows graphics cards; OpenVINO on Intel graphics, NPU and any processor, also in a Mac | graphics card, NPU or processor |
| Cohere Transcribe 2 (`stt_fast.py`) | DirectML and ONNX Runtime | listens on the graphics card (Windows), writes on the processor |
| Cohere Nano, Parakeet (`stt_fast.py`) | ONNX Runtime | processor |
| TinyASR and TinyLID (`stt_tiny.py`) | its own WebAssembly engine, in wasmtime | processor, one core |
| NLLB-200 | CTranslate2 | processor, or an NVIDIA card |
| Piper voices | ONNX Runtime | processor |

Whisper always finds the language. If a Cohere model or Parakeet is loaded and knows that language, it writes
the text; otherwise Whisper does. On **Automatic** (`whisper_model: null` in the settings) the app picks that model
from the two languages and the computer (`hardware.best_speech_model`), and again when the languages change.

These newer models run in their own process (`stt_worker.py`), which talks to the app over stdin and stdout and opens
no network port. ONNX Runtime stops all other Python code while it opens a model: about 15 s for Cohere Transcribe 2.
In its own process it loads while Whisper already works, and takes over its languages when it is ready. If it stops,
Whisper writes the sentence instead.

**TinyASR** writes the languages of the conversation that are left over (`hardware.tiny_languages`), in a process of its
own beside the other model. English and Hindi without a graphics card: Nano writes English and TinyASR writes Hindi. Parakeet is only chosen for Maltese. On a
graphics card it only takes the languages in which Whisper turbo makes at least twice as many mistakes
(`stt_tiny.BEFORE_TURBO`). For those languages TinyLID, a 4 MB model for the same engine, also finds which language was
spoken, and Whisper only confirms a third one. The app downloads the pack for your languages and no other. Packs and
engine must fit together, so the version of the packs is fixed (`stt_tiny.REVISION`). Sometimes TinyASR returns
nothing for a good recording ([issue 107](https://github.com/dkaraush/tinyasr/issues/107)). The app then runs it again in its
quick mode, which did give the text.

Which models were compared, and why these were chosen: [MODELS.md](MODELS.md).

## Intel NPU and GPU on Linux (Fedora)

The kernel driver (`intel_vpu`) and firmware ship with Fedora. OpenVINO also needs the
user-space drivers:

```bash
sudo dnf install intel-npu-driver oneapi-level-zero intel-compute-runtime intel-level-zero
```

Other distributions: https://github.com/intel/linux-npu-driver/releases

**Fedora 45 gap (tested 2026-12-19):** `intel-npu-driver` 1.32.0 ships only the user-mode
driver (`libze_intel_npu.so`), not the NPU compiler (`libnpu_driver_compiler.so`). OpenVINO then
lists the NPU but cannot compile any model for it (`ZE_RESULT_ERROR_UNSUPPORTED_FEATURE`). The
probe detects this as state B and runs Whisper on the GPU. If loading or a warm-up inference
fails on a device, the engine falls back NPU -> GPU -> CPU.

**Fix without sudo (tested):** take the matching driver and compiler from one upstream release
and put them in one folder. The driver loads the compiler from its own folder.

```bash
V=1.39.1; L=~/.local/share/talkaway/npu-driver/$V/lib; mkdir -p "$L"
# from linux-npu-driver-v1.39.1.*-ubuntu2404.tar.gz: unpack each .deb with `ar x`, then data.tar.gz
cp intel-level-zero-npu/usr/lib/x86_64-linux-gnu/libze_intel_npu.so* "$L"
cp intel-driver-compiler-npu/usr/lib/x86_64-linux-gnu/*.so "$L"
```

The commands add that folder to `LD_LIBRARY_PATH` themselves (`npu_env.py`). Nothing in the
system is changed. Results on a Core Ultra 7 258V (2026-12-19):

| Whisper model | Device | First load | Cached load | Per sentence |
|---|---|---|---|---|
| whisper-small int8 | NPU | 38 s | 1.5 - 2.0 s | 0.22 - 0.41 s |
| large-v3-turbo int8 | NPU | 148 s | 1.7 s | **fails**: kernel job timeout |
| FluidInference turbo int8 (stateless, "-npu") | any | - | - | **fails**: openvino-genai 2026.5 needs a stateful model (`beam_idx`) |
| large-v3-turbo int8 | GPU | 9 s | 0.8 - 1.2 s | 0.6 - 1.3 s |
| large-v3-turbo int8 | CPU | 2 s | - | 4.7 s |

The firmware in the upstream release is the same build as Fedora's (hash 743046b), so a
firmware mismatch is ruled out. The NPU job hangs until the kernel resets it.

So the NPU default is whisper-small for now (`hardware.WHISPER_NPU`). It is less accurate than
turbo on smaller languages. Language detection runs on the CPU and takes 1.4 - 2.6 s with small,
5 - 6 s with turbo.

## Small computers

A computer with 8 GB of memory or less, or with two processor cores, is "small" (`hardware.small_computer`). Without a graphics
card the app also saves work on every computer:

- **One language check per sentence.** The small Whisper finds the language. Its answer is kept for the sentence, where
  it was calculated three times before. Old and new way agreed on 86 of 86 recordings (short ones and noisy ones).
- **Whisper for writing opens only when needed** (`Engine._open_whisper`): when the newer model does not know one of the two
  languages, fails, or a third language is heard. Saves 0.8 GB.
- **Threads:** one per real processor core, at least two (`cpu.py`).
- **Voices on small computers:** the medium version of three large voices, and no memory kept between sentences.

| Two processor cores, English and German | Before | Now |
|---|---|---|
| Linux server (AMD EPYC), sentence of about 3 s | 5.2 s | 3.0 s |
| Memory of the app there | 2.3 GB | 1.7 GB |
| Runs with a limit of 2 GB for the app | no | yes |
| Linux server with an ARM processor (Neoverse N2), the same sentences | 11.6 s | 6.6 s |
| Memory of the app there | 3.6 GB | 2.5 GB |
| Runs with a limit of 3 GB for the app there (2.5 GB is too little for both) | no | yes |
| Windows desktop (Ryzen 9 5900X, limited to two cores), up to 6 s of speech | 9.2 s | 4.3 s |

English and Hindi with TinyASR, on a Linux server with two cores (Intel Xeon 6973P, 2027-01-01): 1.6 s for a sentence, was 2.8 s. Memory 1.6 GB, was
2.0 GB. On an ARM server 4.1 s, was 8.1 s, and 2.5 GB, was 3.5 GB. English and Czech with TinyASR in place of Parakeet: 2.2 s, was 2.1 s, and 1.8 GB, was
2.4 GB. TinyASR wrote 30 Hindi recordings exactly the same on AMD, Intel and ARM processors, with Windows, Linux and macOS.

## Strict rule: nothing goes out

The app goes online only to download models and voices. Some packages report on their own, unless they are told not to:

| Package | What it does by itself | Switched off since |
|---|---|---|
| OpenVINO | tells Google Analytics about each start: its version, the operating system, how often it was loaded, and an ID that stays the same for the computer | 2026-12-27 |
| ONNX Runtime | on Windows, gives events to Windows, which can send them to Microsoft (see its `Privacy.md`) | 2026-12-27 |
| huggingface_hub | can report how it is used; not seen in this app | 2026-12-27 |
| FastAPI | reports only if somebody installs and sets up a sender; not the case here | 2026-12-27 |

**The versions from 2026-12-22 to 2026-12-27 did send the first two.** No speech and no text was in the OpenVINO message.
`quiet.py` switches all of this off before anything else runs.

**TinyASR's engine cannot go out.** It is a WebAssembly file in wasmtime, which can only use what the app hands to it: a
clock. `tests/test_models.py` fails if a new version asks for more. wasmtime has network functions for other uses. The app does not
connect them, and no reporting was found in the package (2027-01-01).

`tests/test_network.py` starts the real app, uses it from start to quit, and fails if any part of it tries to reach another
computer. It stops the attempt too, so nothing leaves during the test. **Run it before every release, and after every new or updated package.** Events that ONNX Runtime
gives to Windows are not network traffic of the app, so the test checks that they are switched off instead.

## Measured speeds

Each setup timed on one spoken sentence (3.5 s on the laptop, a test sentence on the desktop),
median of 3 runs after one warm-up run. "Per sentence" is speech recognition + translation + voice,
without the 0.6 s pause the app waits for to know a sentence has ended.

**Laptop: Intel Core Ultra 7 258V, 32 GB shared memory, Linux (2026-12-19)**

| Setup | Speech | Translation | Voice | Per sentence | Memory |
| --- | --- | --- | --- | --- | --- |
| High end: large-v3 turbo on GPU + NLLB 1.3B | 0.23 s | 0.55 s | 0.09 s | 0.86 s | 2.8 GB |
| Low spec: whisper-small on CPU + NLLB 600M | 1.06 s | 0.27 s | 0.10 s | 1.44 s | 1.7 GB |

Other speech times there: small on the NPU 0.22 s, turbo on the GPU 0.45 s, large-v3 on the GPU
1.70 s, turbo on the CPU 4.7 s. In live use: 1.1 to 2.3 s from the end of speech to translated audio.
Waking from rest about 2 s, cold start 4 to 6 s.

**Desktop: AMD Radeon RX 9070 XT (16 GB), Ryzen 9 5900X, 32 GB, Windows 11 (2026-12-19)**

| Speech model | GPU (DirectML, fp16) | CPU (OpenVINO, int8) |
| --- | --- | --- |
| whisper-small | 0.57 s | 0.56 s |
| large-v3 turbo | 0.27 s | 2.48 s |
| large-v3 | 2.20 s | 3.31 s |

Translation on the CPU: NLLB 600M 0.52 s, NLLB 1.3B 0.90 s. Voice: 0.33 s. On this GPU, large-v3
turbo is both the fastest and an accurate choice; whisper-small gains nothing from the GPU.

The two built-in speed tests on the desktop (2026-12-22, a 3.5 s sentence): **high end** (Whisper turbo on
the GPU + NLLB 1.3B) 1.45 s per sentence, 2.2 GB RAM and 2.7 GB graphics memory; **no graphics card** (Cohere
Nano on the CPU + NLLB 600M) 1.02 s, 1.6 GB RAM. Finding the language is not in these figures. Run
**Options -> Speed test** to measure your own computer.

## Where files go

A folder called `offline-translator`, the app's name before 2026-12-22, stays in use if it exists.

On a Mac: `~/Library/Application Support/talkaway/`, with the same three folders as on Windows.

| What | Linux | Windows |
|---|---|---|
| Config | `~/.config/talkaway/config.json` | `%LOCALAPPDATA%\talkaway\config\` |
| Models | `~/.local/share/talkaway/models/` | `%LOCALAPPDATA%\talkaway\data\models\` |
| Piper voices | `~/.local/share/talkaway/voices/` | `%LOCALAPPDATA%\talkaway\data\voices\` |
| OpenVINO compile cache | `~/.cache/talkaway/openvino/` | `%LOCALAPPDATA%\talkaway\cache\openvino\` |
| Speed test results, log | `~/.cache/talkaway/` | `%LOCALAPPDATA%\talkaway\cache\` |

The Storage tab shows what each item takes and deletes models that are not in use.

## Tests

```bash
uv run talkaway-selftest --target fr     # engine round trip, no microphone
uv run python tests/test_models.py         # model choice and models added by link (no models, no internet)
uv run python tests/test_network.py        # strict: nothing goes out, from start to quit. Before every release
uv run python tests/test_live_loop.py      # live loop with a fake mic, echo and panic checks
uv run python tests/test_call.py           # Call, Subtitles, "Last 10 s" and "Say it again" with fake devices
uv run python tests/test_typed.py          # typed text in the third language (no models)
uv run python tests/test_server.py         # web API with the real engine, silent
uv run python tests/test_direction.py      # direction between two languages, 36 clips
uv run python tests/test_phone.py          # phone mode: speech in, translated speech out
uv run python tests/test_phone_link.py     # the phone link starts again if its helper stops (no models needed)
uv run python tests/test_rest.py           # resting: unload when unused, load on use
```

Measured on the Core Ultra 7 258V (NPU, whisper-small): end of speech -> translated audio ready
in 1.35 - 1.86 s, plus 0.6 s of silence before the app decides a sentence has ended. The echo
check was proven by disabling both echo protections: the app then translated its own voice in a
loop ("you" -> "Vous ?" -> "you").

## Commands

```bash
uv run talkaway-probe                      # hardware report (state A/B/C/D) as JSON
uv run talkaway-selftest --target fr       # offline round trip, English <-> French
uv run talkaway-selftest --user de --target en --gender male --play
uv run talkaway-selftest --device NPU --whisper OpenVINO/whisper-large-v3-turbo-int8-ov
```

The self-test needs no microphone. Piper speaks a test sentence, Whisper detects the language
on the CPU and transcribes it, NLLB translates it, and Piper speaks the result. It also checks
the speed control and the "no voice for this language" warning.

## Design notes

- **Language detection always runs on the CPU.** Every call on the main device gets an
  explicit `<|xx|>` language token. This is the spec's workaround for an NPU KV-cache issue
  (cited as OpenVINO #39456, not independently verified).
- **Detection confidence.** `openvino_genai` returns the detected language but no probability.
  The Phase 4 confidence gate must use speech length and agreement across windows instead.
- **Short phrases.** NLLB-600M mistranslates isolated one- to three-word sentences
  ("Bonjour." -> "How are you?"). The translator joins a short sentence to the next one with
  a comma, which fixes it inside longer speech. A short phrase on its own is still unreliable.
  The 1.3B model was tested and is no better on single words.
- **Speech models** (Options, switches without a restart). Measured on synthetic voices,
  character similarity to the spoken text, for two test languages A / B: whisper-small on the NPU
  0.85 / 0.91, 0.22 s; large-v3-turbo on the GPU 0.96 / 0.98, 0.45 s (default when a GPU exists);
  large-v3 0.97 / 0.98, 1.70 s. A language-specific model was tried and removed: it was better for
  its own language but translated every other language into it.
- **Language probabilities** (`langprob.py`). openvino_genai returns no scores, so the app runs
  Whisper's first decoding step itself (log-mel in numpy, encoder, one decoder step) and reads the
  language-token probabilities. Matches openvino_genai's own detection 6/6; 0.2-0.6 s on the NPU.
  On the GPU it took 1.2-2.1 s and slowed recognition, so it runs on the NPU (small model).
- **Third language.** A clip of at least 1.5 s where Whisper is >= 80 % sure of a language that is
  neither of the two (nor a close relative, e.g. Swedish for Danish), and gives the two at most
  5 %, is transcribed as itself and translated into your language. Last run: language A 74/77,
  language B 14/14, English (third language) 7/8. Full pipeline with large-v3-turbo: median 2.5 s per sentence.
- **Typed language** (`NLLBTranslator.which_language`): short-phrase table (accents optional),
  then letters, then the py3langid character n-gram identifier (BSD-3-Clause) limited to the two
  languages. 35/36 test phrases, including a language typed without its accents. The earlier NLLB
  "copy score" was wrong for almost all unaccented text and is no longer used. Text typed without
  accents is recognised but translates badly; the app warns.
- **Echo:** the microphone is switched off (not just ignored) while the app speaks, and stays off
  until the sound's real length plus 0.6 s has passed, even if the player returns early.
- **Troubleshooting recordings:** the last 30 sentences heard are kept in
  `~/.cache/talkaway/recordings` (WAV + JSON with how the language was decided).
  Switch off in Settings.
- **Known translation weakness:** NLLB-600M translated a technical word ("the winch") as "the
  wine". Technical vocabulary needs a term list or a larger model.
- **Which language was spoken** (`Engine.classify`). Free detection over all languages is
  unreliable for smaller languages: whisper-small labelled 77 clips of one Scandinavian language
  correctly only 48 % of the time (its neighbours, English or German otherwise), and the first
  version then forced such speech into the target language and "translated" it back (bug report
  2026-12-19). Now the app only chooses between the two conversation languages (Whisper's
  language tokens restricted to the pair), on the main device. Tested with 13 voices: A -> B 75/77,
  B -> A 14/14, 0.73 s median per sentence on the NPU. Two more checks fix short replies: a
  transcript with letters the language does not have switches to the other language, and a clip
  under 1.5 s that reads as a known short phrase ("yes", "no") takes that language. Remaining misses are one-word
  replies that Whisper hears identically in both languages; use Redo. large-v3-turbo on the GPU
  was not better here (72/77, 1.66 s).
- **Fixed phrase table** (`src/translator/data/phrases.json`). Stand-alone "Ja" went to French as
  "Je vous en prie" (you're welcome). Yes, no, one moment please, thank you, hello and goodbye in
  13 languages now bypass NLLB when they are the whole input. Quick-phrase buttons show the
  target-language text before they are pressed; machine translations are marked "(check)".
- **Noise filter** (`stt.looks_hallucinated`). Whisper turns silence into subtitle credits
  (Scandinavian subtitle credits, German "Untertitel im Auftrag des ZDF", English
  "you"). Those patterns are dropped. Plausible invented sentences ("Håll på.") cannot be caught
  by pattern; the speech detector in front of Whisper is the main defence.
- **Voice genders** (`src/translator/data/voice_catalog.json`). Piper's `voices.json` has no
  gender field and only 10 of 193 model cards state one. Each entry records its source:
  `model_card`, `dataset`, `voice_name` (inferred, not listened to), `guess` or `not_known`.
  Rebuild with `scripts/build_voice_catalog.py`.

- **What the page is told while someone speaks** (websocket `/ws`): `level` (`prob`, `loud` 0 to 1, `who`),
  `heard` (the words, before translation), `translated` (before the voice), `speaking` (outline of the
  spoken sound and its length), then the finished entry. `static/speechline.js` draws only these values.
- **Timing tests need the graphics card to themselves.** With a second copy of the app running, the
  latency check in `test_live_loop.py` and the memory checks in `test_rest.py` failed; alone, they pass.

- **Models added by link** (`custom.py`). The Hugging Face file list is checked before a download, and only
  the known weight and settings files are fetched, from exactly the version that was checked. No code from a
  model repository is ever downloaded or run. An added model is stored under its owner's name.
- **8-bit ONNX models on processors without VNNI** (for example Ryzen 5000) need the session setting
  `session.x64quantprecision = 1`. Without it Parakeet returned no text at all.
- **DirectML:** freeing one model while another stays loaded crashes the next run, so a switch frees all of
  them first. Parakeet int8 and Nemotron int4 do not run on it.
- **Port 8443 for the phone:** Fedora Workstation's firewall lets only ports 1025 to 65535 through.

## Known problems

- **Short words** ("yes", "thank you") still go the wrong way 2 to 8 times in 77 with synthetic voices; it
  varies from run to run. "Redo as ..." and "Who is talking" cover it.
- **Real speech in one test language** was often taken as the other in the first tests. It was never
  reproduced with synthetic voices. A possible cause was fixed on 2026-12-23: a voice slightly above full level became
  silence. The saved recordings hold how each language was decided.
- **Mac:** the installer, the app, sign-in start and the test suite ran on a Mac at GitHub (macOS 15, 2026-12-23). That
  Mac has no microphone, so real sound, the microphone question and phone access are untested there.
- **Words said while the app speaks are lost.** It does not listen while it speaks, so it never translates
  itself. A pause of more than 0.6 s in the middle of a sentence starts the translation of the first part, and what is
  said during that translation is not heard. This also applies in a call, while the headphones play a translation.
- **Text typed without its accents** translates badly. The app warns.
- **iPhone:** whether the sound comes from the loudspeaker or the earpiece while the microphone is on is untested.
- **Linux sound** was tested with a tone, played and recorded again (2026-12-23): PipeWire 1.6 through `pw-cat`, and
  PipeWire 1.0 and PulseAudio through PortAudio. The `pw-cat` of PipeWire 1.0 has no `--raw`, so it is not used.
- **A server without sound hardware:** the phone test passes on Linux computers without a sound card, but nobody has
  used it that way for real yet.

## Evaluated alternatives (2026-12-19)

**Hibiki-Zero** (kyutai-labs): rejected. NVIDIA GPU only (8-12 GB VRAM), translates only
French/Spanish/Portuguese/German -> English, weights CC BY-NC-SA 4.0, 6.6 GB.

**MOSS-TTS-Nano** (OpenMOSS, Apache-2.0): parked. Tested the ONNX CPU runtime, 4 threads, same
sentences as the self-test, scored by Whisper large-v3-turbo (similarity to the source text):

| | Piper | MOSS built-in voice | MOSS voice clone |
|---|---|---|---|
| Synthesis time / audio length | 0.06 - 0.35 | 0.48 - 0.61 | 0.61 - 0.68 |
| Time per sentence | 0.2 - 1.2 s | 2.1 - 2.7 s | 2.4 - 3.2 s |
| en, de, fr | 1.00 | 1.00 | 1.00 |
| sv | 1.00 | 0.90 | 0.98 |
| da | 0.92 | 0.82 | 0.69 (detected as English) |
| Memory | ~60 MB per voice | 2.0 GB | 2.0 GB |
| Scandinavian languages beyond Swedish and Danish | yes | no | no |

Its one real gain is voice cloning (outgoing speech in the user's own voice) for 20 languages.
Costs: +2 s latency per sentence, PyTorch required even by the "ONNX" runtime, 2 GB RAM, few
smaller languages, weak Danish. It also ships a built-in voice preset named after a real public figure,
which this app must never expose. Revisit if voice cloning becomes a requirement.

## Phases

1. Core engine, hardware probe, voice catalogue - **done, CPU tested; NPU untested**
2. Local Live Mode, Type-to-Speak, minimal UI (FastAPI + plain HTML)
3. Call Mode, mixers, panic mute - **done 2026-12-20** (`call.py`, `devices.py`): PortAudio devices by
   name (WASAPI on Windows), two inputs with a fixed direction each, two always-open mixer outputs.
   Tested with fake devices (`tests/test_call.py`) and a real loop through a virtual microphone; not yet
   in a real call.
4. 10-second RAM ring buffer, mid-call switch - **done 2026-12-20**: `RingBuffer` in `live.py`,
   "Again: last 10 s" (`/api/replay`), and switching modes or call devices while listening
   (`State.switch_live`) keeps listening and the buffers.
5. Mobile / Tailscale mode
