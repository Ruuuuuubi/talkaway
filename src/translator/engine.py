"""The one shared inference backend: Whisper + NLLB-200 + Piper, loaded once per process."""
from __future__ import annotations

import ctypes
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field

import numpy as np

from . import custom, hardware, languages, models, paths, stt_tiny
from .config import AppConfig
from .langprob import LanguageProber
from .stt import Transcript, WhisperSTT, looks_hallucinated
from .stt_ort import OrtWhisperSTT
from .stt_worker import WorkerSTT
from .translate import NLLBTranslator, Translation
from .tts import VoiceChoice, VoiceManager, VoiceUnavailable

ANNOUNCEMENT = "Live translation is now active. Please pause briefly after each sentence."

# Third-language rule, calibrated 2026-12-19 on 77 language A, 14 language B and 28 other-language
# clips with whisper-small probabilities on the NPU (top >= 0.8: language A 74/77 kept, language B
# 14/14, others 27/28; clips under 1.5 s are never called a third language).
THIRD_MIN_TOP = 0.65  # the NPU check must be this sure of the other language (the accurate model must agree) ...
THIRD_MAX_PAIR = 0.05  # ... and give the two conversation languages together at most this much


@dataclass
class SpeechResult:
    """One utterance through the full pipeline."""
    transcript: Transcript | None
    translation: Translation
    audio: np.ndarray | None  # int16, None if no voice exists for the output language
    sample_rate: int = 0
    voice: VoiceChoice | None = None
    warnings: list[str] = field(default_factory=list)
    source_text: str = ""  # typed text (Type-to-Speak)
    direction: str = ""  # "outgoing" (user spoke) | "incoming" (other person) | "third" | "typed"
    debug: dict = field(default_factory=dict)  # how the language was decided (saved with recordings)


class Engine:
    def __init__(self, config: AppConfig, report: hardware.HardwareReport | None = None, progress=print):
        paths.ensure_dirs()
        self.config = config
        self.report = report or hardware.probe(config.compute_device)
        self._progress = progress
        self._swap_lock = threading.Lock()
        custom.register_all(config, self.report.gpu_backend)
        self._usual = (self.report.device, self.report.whisper_model)  # the Whisper for this computer
        self.auto_target: str | None = None  # target "Auto": the first other language heard
        # None, or a model that writes down some languages better. It loads in its own process at the
        # same time as the rest, and takes over its languages when it is ready.
        self.fast = self._start_fast()
        self.tiny = self._start_tiny()  # the same, for languages that neither of the others writes well
        try:
            self.stt = self._load_stt(progress)
        except Exception:
            self._drop_fast()
            self._drop_tiny()
            raise
        self.prober = self._load_prober()
        self._open_whisper()
        self.translator = self._make_translator(self.nllb_repo())
        self.voices = VoiceManager()
        self._voice_notes_shown: set[str] = set()

    @property
    def target(self) -> str | None:
        return self.config.target_language or self.auto_target

    # -- speech models --------------------------------------------------------------------
    def _load_stt(self, progress, repo: str | None = None) -> WhisperSTT:
        """Load Whisper on its best device. If compiling or the first inference fails, fall back."""
        r = self.report
        repo = repo or self.config.whisper_model
        if hardware.is_fast(repo) or repo not in hardware.MODELS:
            repo = None  # a newer model works beside the usual Whisper; a removed model is ignored
        chosen = self.config.compute_device
        if chosen in r.devices or chosen == "CPU":
            first = chosen  # the user picked the device in Options
        else:
            first = hardware.device_for(repo, r.devices) if repo else r.device
        order = [first] + [d for d in ("GPU", "CPU") if d != first and (d == "CPU" or d in r.devices)]
        last_error: Exception | None = None
        for device in order:
            model = repo or (self._usual[1] if device == self._usual[0] else hardware.default_model(device))
            if hardware.is_fast(model) or (models.CUSTOM.get(model, {}).get("kind") == "whisper-onnx"
                                           and not self._directml(device)):
                model = hardware.default_model(device)  # that version only runs on the graphics card
            try:
                stt = self._make_stt(model, device, progress)
                if self._lazy(model, device):  # opened by _open_whisper(), if it is needed at all
                    r.device, r.whisper_model, r.label = device, model, "CPU Fallback"
                    return stt
                # Warm-up: a model can compile on a device and still fail its first inference
                # (large-v3-turbo on the NPU hits the kernel job timeout). Catch that here.
                stt.transcribe(np.zeros(16_000, dtype=np.float32), "en")
                # The GPU runs the first few real-length sentences slowly (2.0 s, then 0.6 s after
                # about five, measured 2026-12-19). Spend that time here, not on the user's speech.
                if device == "GPU":
                    rng = np.random.default_rng(0)
                    for n in (2, 3, 4, 3):
                        stt.transcribe((rng.standard_normal(16_000 * n) * 0.01).astype(np.float32), "en")
            except Exception as e:  # noqa: BLE001 - compile, load or first-inference failure (OpenVINO or DirectML)
                r.notes.append(f"Whisper failed to load on {device}: {str(e).strip().splitlines()[-1][:160]}")
                last_error = e
                continue
            if device != first:
                r.notes.append(f"Fell back from {first} to {device}.")
            r.device, r.whisper_model = device, model
            r.label = {"NPU": "NPU Active", "GPU": "GPU Active", "CPU": "CPU Fallback"}[device]
            return stt
        raise RuntimeError("Whisper could not be loaded on any device") from last_error

    # -- the newer model beside Whisper (stt_worker.py) ---------------------------------------
    on_speech_change = None  # set by the server: the page shows which model is in use
    tiny: WorkerSTT | None = None

    def _start_fast(self, repo: str | None = None) -> WorkerSTT | None:
        """Start loading the newer model for the present settings (or `repo`). Returns at once."""
        repo = repo or hardware.fast_model(self.config, self.report, self.auto_target)
        if not repo:
            return None
        return WorkerSTT(repo, lambda: models.ensure(repo, self._progress),
                         hardware.fast_on_gpu(repo, self.report), self._fast_done)

    def _start_tiny(self) -> WorkerSTT | None:
        """Start loading TinyASR for the languages of this conversation that it writes best. Returns at once."""
        wanted = hardware.tiny_languages(self.config, self.report, self.auto_target)
        if not wanted:
            return None
        return WorkerSTT(hardware.TINY, lambda: models.ensure(hardware.TINY, self._progress, stt_tiny.files(wanted)),
                         on_done=self._fast_done, languages=wanted)

    def _fast_done(self, worker: WorkerSTT) -> None:
        """A newer model is ready, or failed to load. Then Whisper carries on; on Automatic the smaller
        Cohere model is tried first (no memory left on the card, no internet for the download)."""
        if not worker.ready:
            name = hardware.MODELS[worker.repo]["label"].split(" (")[0]
            self.report.notes.append(f"{name} could not be loaded: {worker.error}")
            with self._swap_lock:
                if self.tiny is worker:
                    self.tiny = None
                if self.fast is worker:
                    self.fast = None
                    if self.config.whisper_model is None and worker.repo == hardware.COHERE:
                        self.fast = self._start_fast(hardware.NANO)
        if self.on_speech_change:
            self.on_speech_change()

    def _drop_fast(self) -> None:
        with self._swap_lock:
            old, self.fast = self.fast, None
        if old:
            old.close()

    def _drop_tiny(self) -> None:
        with self._swap_lock:
            old, self.tiny = self.tiny, None
        if old:
            old.close()

    def _renew_tiny(self) -> bool:
        """Use TinyASR for the present languages and settings. True if that is a change."""
        if set(hardware.tiny_languages(self.config, self.report, self.auto_target)) == (self.tiny.languages if self.tiny else set()):
            return False
        self._drop_tiny()
        self.tiny = self._start_tiny()
        return True

    def follow_languages(self) -> None:
        """Automatic: after a change of languages, use the newer model that fits them. Whisper keeps
        working all the time, so nothing has to stop."""
        if self.config.whisper_model not in (None, hardware.TINY) or self.resting:
            return
        wanted = hardware.fast_model(self.config, self.report, self.auto_target)
        changed = wanted != (self.fast.repo if self.fast else None)
        if changed:
            self._drop_fast()
            self.fast = self._start_fast()
        if (self._renew_tiny() or changed) and self.on_speech_change:
            self.on_speech_change()
        self._open_whisper(later=True)

    @property
    def fast_ready(self) -> bool:
        return bool(self.fast and self.fast.ready)

    @property
    def tiny_ready(self) -> bool:
        return bool(self.tiny and self.tiny.ready)

    @property
    def tiny_writes(self) -> frozenset[str]:
        tiny = self.tiny  # it can be replaced at any moment
        return tiny.languages if tiny and tiny.ready else frozenset()

    @property
    def speech_model(self) -> str:
        return self.fast.repo if self.fast_ready else self.tiny.repo if self.tiny_ready else self.report.whisper_model

    def _directml(self, device: str) -> bool:
        return device == "GPU" and self.report.gpu_backend == "directml"

    def _make_stt(self, model: str, device: str, progress):
        """Whisper on `device`: DirectML for AMD/NVIDIA GPUs on Windows, OpenVINO otherwise."""
        if self._directml(device):
            onnx_repo = hardware.MODELS.get(model, {}).get("onnx")
            if not onnx_repo:
                raise RuntimeError(f"{model} has no GPU (DirectML) version")
            return OrtWhisperSTT(models.ensure(onnx_repo, progress), "GPU")
        detect_dir = models.ensure(hardware.WHISPER_SMALL, progress)
        return WhisperSTT(models.ensure(model, progress), device, detect_model_dir=detect_dir,
                          lazy=self._lazy(model, device))

    # -- weak computers: no graphics card, little memory ---------------------------------------
    # There the small Whisper is also the language check, so one of the two copies is enough to find the
    # language. The other copy (0.8 GB) only writes text, and it is opened only if the newer model cannot
    # write one of the two languages. Measured 2026-12-27 with two cores: 9.2 s for a sentence before.
    @staticmethod
    def _lazy(model: str, device: str) -> bool:
        return device == "CPU" and model == hardware.WHISPER_SMALL

    def _open_whisper(self, later: bool = False) -> None:
        """Open the Whisper that waits, unless the newer model writes both languages. `later`: do not
        keep the user waiting. A sentence that needs Whisper before that opens it by itself."""
        if later:
            threading.Thread(target=self._open_whisper, name="open-whisper", daemon=True).start()
            return
        stt, others = self.stt, [m for m in (self.fast, self.tiny) if m]
        if not isinstance(stt, WhisperSTT) or stt.opened:
            return
        pair = [self.config.user_language, self.target]
        if all(any(c in m.languages for m in others) for c in pair) and all([m.wait() for m in others]):
            return
        stt.open()

    def _one_model(self) -> bool:
        """True if the language check and Whisper are the same model, so asking both says nothing new."""
        return isinstance(self.prober, LanguageProber) and self.stt.device == "CPU" \
            and self.report.whisper_model == hardware.WHISPER_SMALL

    def detect_between(self, audio16k: np.ndarray, candidates: list[str]) -> str:
        """The most likely of `candidates`."""
        if self._one_model() or self._tiny_hears():
            p = self.probabilities(audio16k)
            if p:
                return max(candidates, key=lambda c: p.get(c, 0.0))
        return self.stt.detect_between(audio16k, candidates)

    def _load_prober(self):
        """Language probabilities from the small model, whose numbers the third-language rule was
        calibrated on (2026-12-19). Intel: on the NPU (~0.2 s), keeping the GPU free for speech
        recognition; on the GPU the turbo model's check took 1.2-2.1 s there. DirectML GPUs: the
        small model on the same GPU (its encoder is small next to turbo)."""
        if isinstance(self.stt, OrtWhisperSTT):
            try:
                if self.stt.model_dir == models.local_dir(hardware.MODELS[hardware.WHISPER_SMALL]["onnx"]):
                    return self.stt
                return OrtWhisperSTT(models.ensure(hardware.MODELS[hardware.WHISPER_SMALL]["onnx"], self._progress), "GPU")
            except Exception as e:  # noqa: BLE001 - fall back to the main model's own probabilities
                self.report.notes.append(f"Small language model unavailable on the GPU: {e}")
                return self.stt
        try:
            dev = "NPU" if "NPU" in self.report.devices and self.report.npu_compiler_found else "CPU"
            return LanguageProber(models.ensure(hardware.WHISPER_SMALL, self._progress), dev)
        except Exception as e:  # noqa: BLE001 - fall back to Whisper's own pair detection
            self.report.notes.append(f"Language probabilities unavailable: {e}")
            return None

    # -- resting: free the models when unused ------------------------------------------------
    @property
    def resting(self) -> bool:
        return self.stt is None

    def rest(self) -> None:
        """Unload speech recognition, the language check, translation and cached voices, so the
        GPU, NPU and RAM are free while nobody uses the app. wake() loads them again."""
        import gc

        self._drop_fast()
        self._drop_tiny()
        with self._swap_lock:
            self.stt = None
            self.prober = None
            self.translator = None
            with self.voices._lock:
                self.voices._loaded.clear()
        gc.collect()
        if sys.platform.startswith("linux"):  # glibc keeps freed memory (0.6 GB, 2026-12-27) until it is asked
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except (OSError, AttributeError):  # another C library
                pass

    def wake(self) -> None:
        if not self.resting:
            return
        self.fast, self.tiny = self._start_fast(), self._start_tiny()  # load at the same time, in their own processes
        try:
            stt = self._load_stt(self._progress)
        except Exception:
            self._drop_fast()
            self._drop_tiny()
            raise
        with self._swap_lock:
            self.stt = stt
            self.prober = self._load_prober()
            self.translator = self._make_translator(self.nllb_repo())
        self._open_whisper()

    def _make_translator(self, repo: str) -> NLLBTranslator:
        device = "cuda" if self.config.translation_device == "CUDA" and "CUDA" in self.report.translation_devices else "cpu"
        return NLLBTranslator(models.ensure(repo, self._progress), device=device)

    def switch_translation_device(self, device: str) -> None:
        self.config.translation_device = device
        new = self._make_translator(self.nllb_repo())
        with self._swap_lock:
            self.translator = new

    # DirectML (ONNX Runtime 1.24, RX 9070 XT, 2026-12-19): freeing one GPU model while another
    # stays loaded makes the next run of the other one crash the whole app (access violation).
    # Freeing all of them together and then loading new ones is safe. So on DirectML every
    # switch frees all GPU models first ("free all, then load"), instead of "load, then swap".
    def release_directml(self) -> bool:
        """Free every DirectML model at once. True if there was one."""
        import gc

        with self._swap_lock:
            dml = [x for x in (self.stt, self.prober) if isinstance(x, OrtWhisperSTT)]
            if isinstance(self.stt, OrtWhisperSTT):
                self.stt = None
            if isinstance(self.prober, OrtWhisperSTT):
                self.prober = None
        found = bool(dml)
        del dml
        gc.collect()
        return found

    def _reload_speech(self, repo: str | None = None) -> None:
        if self.report.gpu_backend == "directml":
            self.release_directml()
            self.stt = self._load_stt(self._progress, repo)
            self.prober = self._load_prober()
            return
        new = self._load_stt(self._progress, repo)  # OpenVINO: load first, so speech never stops
        with self._swap_lock:
            self.stt = new
            self.prober = self._load_prober()

    def switch_device(self, report: hardware.HardwareReport) -> None:
        """Move speech recognition to the device chosen in Options."""
        old_backend = self.report.gpu_backend
        self.report = report
        self._usual = (report.device, report.whisper_model)
        self._drop_fast()
        if old_backend == "directml":
            self.release_directml()
        self._reload_speech()
        self.fast = self._start_fast()
        self._renew_tiny()
        self._open_whisper(later=True)

    def nllb_repo(self) -> str:
        return models.NLLB_MODELS.get(self.config.translation_model, models.NLLB_REPO)

    def switch_translator(self, size: str) -> None:
        """Change the translation model while the app runs (downloads it the first time)."""
        repo = models.NLLB_MODELS[size]
        new = self._make_translator(repo)
        with self._swap_lock:
            self.translator = new
            self.config.translation_model = size

    def switch_model(self, repo: str | None) -> None:
        """Change the speech model while the app runs. None = Automatic."""
        before = self.config.whisper_model
        if repo == hardware.TINY:
            self._drop_fast()
        elif hardware.is_fast(repo):  # the present model works on until the new one is ready
            if not (self.fast_ready and self.fast.repo == repo):
                new = self._start_fast(repo)
                if not new.wait():
                    raise RuntimeError(new.error or "it did not start")
                self._drop_fast()
                self.fast = new
        else:
            self._drop_fast()
        self.config.whisper_model = repo
        own = None if repo is None or hardware.is_fast(repo) else repo  # the Whisper to use; None = the usual one
        if own or (before and not hardware.is_fast(before)):
            self._reload_speech(own)
        if repo is None:
            self.fast = self._start_fast()
        self._renew_tiny()
        tiny = self.tiny
        if repo == hardware.TINY and tiny and not tiny.wait():
            self.config.whisper_model = None if before == hardware.TINY else before
            raise RuntimeError(tiny.error or "it did not start")
        self._open_whisper(later=True)

    def stt_for(self, lang: str):
        """The model that writes down `lang`: the newer one if it knows the language, then TinyASR, else Whisper."""
        for m in (self.fast, self.tiny):
            if m and m.ready and lang in m.languages:
                return m
        return self.stt

    def transcribe(self, audio16k: np.ndarray, lang: str) -> Transcript:
        stt = self.stt_for(lang)
        try:
            return stt.transcribe(audio16k, lang)
        except Exception as e:  # noqa: BLE001
            if stt is self.stt:
                raise
            # The newer model stopped (out of memory, for example): no sentence may be lost.
            print(f"{stt.repo} failed ({e}). Whisper is used until the models load again.", flush=True)
            self.report.notes.append(f"{stt.repo.split('/')[-1]} stopped: {e}")
            if self.on_speech_change:
                self.on_speech_change()
            return self.stt.transcribe(audio16k, lang)

    def transcribe_between(self, audio16k: np.ndarray, candidates: list[str]) -> Transcript:
        """Which of `candidates` was spoken, and its text. Whisper does both in one pass, unless the
        newer model writes down that language: then Whisper only picks the language."""
        if all(self.stt_for(c) is self.stt for c in candidates):
            return self.stt.transcribe_between(audio16k, candidates)
        t0 = time.perf_counter()
        tr = self.transcribe(audio16k, self.detect_between(audio16k, candidates))
        tr.seconds, tr.detected = time.perf_counter() - t0, True
        return tr

    # -- which language was spoken --------------------------------------------------------
    def probabilities(self, audio16k: np.ndarray) -> dict[str, float] | None:
        """How likely each language is, by the small Whisper, or by TinyLID for languages that Whisper barely knows.
        One sentence asks several times, and is calculated once."""
        if self._tiny_hears():
            last = getattr(self, "_last_heard", None)
            if last is None or last[0] is not audio16k:
                try:
                    p = self.tiny.probabilities(audio16k)
                except Exception as e:  # noqa: BLE001 - Whisper answers instead
                    print(f"TinyLID failed ({e}). Whisper is used until the models load again.", flush=True)
                    self.report.notes.append(f"TinyASR stopped: {e}")
                    if self.on_speech_change:
                        self.on_speech_change()
                    p = {}
                last = self._last_heard = (audio16k, {c: v for c, v in p.items() if c in languages.LANGUAGES})
            if last[1]:
                return last[1]
        return self._whisper_probabilities(audio16k)

    def _tiny_hears(self) -> bool:
        """TinyLID decides if one of the two languages is one that Whisper barely knows, and it knows both."""
        tiny = self.tiny
        return bool(tiny and tiny.ready and tiny.languages & stt_tiny.BEFORE_TURBO) and all(
            any(a in stt_tiny.HEARS for a in languages.aliases(c)) for c in (self.config.user_language, self.target) if c)

    def _whisper_probabilities(self, audio16k: np.ndarray) -> dict[str, float] | None:
        if not self.prober:
            return None
        last = getattr(self, "_last_probabilities", None)
        if last is None or last[0] is not audio16k or last[1]() is not self.prober:
            # a weak reference: this note must never keep a model on the graphics card (see release_directml)
            last = self._last_probabilities = (audio16k, weakref.ref(self.prober), self.prober.probabilities(audio16k))
        return last[2]

    def third_language(self, audio16k: np.ndarray, user: str, other: str) -> str | None:
        """A clearly different language (English among language A and language B), or None.

        Two models must agree: the fast NPU check must be >= 80 % sure, and the accurate main
        model, choosing freely among all languages, must name the same language. One model alone
        called real speech in language A Urdu (user report 2026-12-19)."""
        # Recordings 2026-12-19: short English (a mixed-language question, en 0.94) was forced
        # into language A by the old 1.5 s / 80 % limits. Agreement of two models guards short words that sound alike.
        if len(audio16k) / 16_000 < self.THIRD_MIN_S:
            return None
        p = self.probabilities(audio16k)
        if not p:
            return None
        pu = sum(p.get(c, 0.0) for c in languages.aliases(user))
        po = sum(p.get(c, 0.0) for c in languages.aliases(other))
        top = max(p, key=p.get)
        if languages.close(top, user) or languages.close(top, other):
            return None
        if p[top] < THIRD_MIN_TOP or pu + po > THIRD_MAX_PAIR:
            return None
        if not self._one_model():
            confirm = self.stt.detect_between(audio16k, sorted(self.stt.languages))
        elif self._tiny_hears():
            w = self._whisper_probabilities(audio16k)
            confirm = max(w, key=w.get)
        else:
            confirm = top
        self._debug.update(third_candidate=top, third_npu=round(p[top], 3), third_confirm=confirm)
        return top if languages.close(confirm, top) else None

    THIRD_MIN_S = 0.9

    def classify(self, audio16k: np.ndarray, user: str, other: str | None) -> tuple[str, bool]:
        """Return (language spoken, is_third_language). Used for Auto mode and by tests."""
        if other and not languages.same(other, user):
            third = self.third_language(audio16k, user, other)
            if third:
                return third, True
            tr = self.transcribe_between(audio16k, self._pair(user, other))
            return (user if languages.same(tr.language, user) else other), False
        p = self.probabilities(audio16k)
        if p:
            top = max(p, key=p.get)
            pu = sum(p.get(c, 0.0) for c in languages.aliases(user))
            if languages.close(top, user) or pu >= 0.3:
                return user, False
        top = self.detect_between(audio16k, sorted(self.stt.languages))
        return (user if languages.close(top, user) else top), False

    def pair_transcript(self, audio16k: np.ndarray, user: str, other: str) -> tuple[str, Transcript]:
        """Which of the two languages, and its transcript. Three checks, in order:
        1. the accurate model picks between the two and transcribes in one pass;
        2. short clips that read as a known phrase (a one-word "yes" or "no") take that language;
        3. if the written transcript is clearly the other language (letters it cannot have, or a
           large score margin), use that one. Whisper sometimes writes language B while labelling
           it language A (user report 2026-12-19)."""
        tr = self.transcribe_between(audio16k, self._pair(user, other))
        spoken = user if languages.same(tr.language, user) else other
        p = self.probabilities(audio16k) or {}
        self._debug = {"whisper_pair_pick": tr.language, "first_transcript": tr.text,
                       "npu_probabilities": {k: round(v, 3) for k, v in sorted(p.items(), key=lambda kv: -kv[1])[:5]}}
        # A strong NPU vote overrules Whisper's pick (recording 2026-12-19: language A speech, NPU
        # 0.88 language A / 0.00 language B, Whisper chose language B and spelled it language B).
        su = sum(p.get(c, 0.0) for c in languages.aliases(user))
        so = sum(p.get(c, 0.0) for c in languages.aliases(other))
        strong = user if su >= 0.6 and so <= 0.02 else other if so >= 0.6 and su <= 0.02 else None
        if strong and strong != spoken:
            alt = self.transcribe(audio16k, strong)
            if alt.text.strip() and languages.plausible(alt.text, strong):
                self._debug.update(npu_overruled_whisper=strong)
                spoken, tr = strong, alt
        picked = self._short_clip_check(audio16k, user, other, spoken)
        if picked != spoken:
            spoken, tr = picked, self.transcribe(audio16k, picked)
        written, margin = self.translator.text_language_margin(tr.text, user, other)
        self._debug.update(short_clip_pick=picked, text_says=written, text_confidence=round(margin, 3))
        if written != spoken and margin >= self.TEXT_CONFIDENCE and tr.text.strip():
            spoken = written
            tr = self.transcribe(audio16k, spoken)
        return spoken, tr

    TEXT_CONFIDENCE = 0.9  # written-text certainty needed to overrule Whisper's language label

    SHORT_CLIP_S = 1.5

    def _short_clip_check(self, audio16k, user, other, picked) -> str:
        # Short replies ("yes", "no") cause most errors. If the clip, heard as one of the two
        # languages, is a known short phrase of that language, trust that.
        if len(audio16k) / 16_000 < self.SHORT_CLIP_S:
            for cand in (user, other):
                if self.translator.glossary.knows(self.transcribe(audio16k, cand).text, cand):
                    return cand
        return picked

    def _pair(self, user: str, other: str) -> list[str]:
        out = []
        for code in (user, other):
            out += [c for c in languages.aliases(code) if c in self.stt.languages and c not in out]
        return out

    def who_spoke_pair(self, audio16k: np.ndarray, user: str, other: str) -> str:
        lang = self.detect_between(audio16k, self._pair(user, other))
        picked = user if languages.same(lang, user) else other
        return self._short_clip_check(audio16k, user, other, picked)

    # -- speech output --------------------------------------------------------------------
    def voice_for(self, lang: str) -> VoiceChoice:
        return self.voices.catalog.choose(lang, self.config.voice_gender, self.config.piper_locale_overrides)

    def speak(self, text: str, lang: str, speed: float) -> tuple[np.ndarray, int, VoiceChoice]:
        choice = self.voice_for(lang)
        audio, rate, _ = self.voices.synthesize(text, choice, speed)
        return audio, rate, choice

    # The page shows each step as soon as it is ready: the words heard first, then the
    # translation, then the voice. Set by the live loop for the sentence it is working on.
    on_stage = None

    def _stage(self, stage: str, **info) -> None:
        if self.on_stage and info.get("text", "").strip():
            self.on_stage(stage, info)

    def _finish(self, transcript, translation, out_lang, speed) -> SpeechResult:
        self._stage("translated", text=translation.text)
        res = SpeechResult(transcript, translation, None)
        if not self.config.speak_aloud or not translation.text:
            return res
        try:
            res.audio, res.sample_rate, res.voice = self.speak(translation.text, out_lang, speed)
            if res.voice.note and res.voice.voice not in self._voice_notes_shown:
                self._voice_notes_shown.add(res.voice.voice)  # say it once per voice, not every sentence
                res.warnings.append(res.voice.note)
        except VoiceUnavailable as e:
            res.warnings.append(str(e))
        return res

    def announcement(self, lang: str) -> tuple[np.ndarray, int]:
        text = self.translator.translate(ANNOUNCEMENT, "en", lang).text
        audio, rate, _ = self.speak(text, lang, self.config.outgoing_speed)
        return audio, rate

    # -- modes ----------------------------------------------------------------------------
    def local(self, audio16k: np.ndarray, force: str | None = None) -> SpeechResult:
        res = self._local(audio16k, force)
        res.debug = {**getattr(self, "_debug", {}), "final": res.direction, "forced": force}
        return res

    def override(self) -> tuple[str, str] | None:
        """The forced direction from the buttons ("de>fr", "en>de"), or None for automatic."""
        o = self.config.direction_override
        if not o or ">" not in o:
            return None
        src, tgt = o.split(">", 1)
        return src, tgt

    def _direction_of(self, src: str) -> str:
        user, other = self.config.user_language, self.target
        if languages.same(src, user):
            return "outgoing"
        if other and languages.same(src, other):
            return "incoming"
        return "third"

    def forced(self, audio16k: np.ndarray, src: str, tgt: str) -> SpeechResult:
        tr = self.transcribe(audio16k, src)
        if looks_hallucinated(tr.text):
            return self._ignored(tr)
        direction = self._direction_of(src)
        self._stage("heard", text=tr.text, src=src, tgt=tgt, direction=direction)
        tl = self.translator.translate(tr.text, src, tgt)
        speed = self.config.outgoing_speed if direction == "outgoing" else self.config.incoming_speed
        res = self._finish(tr, tl, tgt, speed)
        res.direction = direction
        return res

    def _local(self, audio16k: np.ndarray, force: str | None = None) -> SpeechResult:
        """Local Live Mode (face to face): find which of the two languages was spoken, then
        translate into the other one. A clearly different third language (English in a
        conversation between two other languages) is transcribed as itself and translated into your
        language, instead of being forced into one of the two.
        """
        user = self.config.user_language
        other = self.target
        third = False
        self._debug = {"duration_s": round(len(audio16k) / 16_000, 2)}
        ov = self.override()
        if ov and not force:
            self._debug.update(override=f"{ov[0]}>{ov[1]}")
            return self.forced(audio16k, *ov)
        if force:  # "Redo as ..." from the transcript: the user says which language it was
            spoken = force
            tr = self.transcribe(audio16k, spoken)
        elif other and not languages.same(other, user):
            third_lang = self.third_language(audio16k, user, other)
            if third_lang:
                spoken, third = third_lang, True
                tr = self.transcribe(audio16k, spoken)
            else:
                spoken, tr = self.pair_transcript(audio16k, user, other)
        else:
            spoken, _ = self.classify(audio16k, user, None)
            tr = self.transcribe(audio16k, spoken)
        if looks_hallucinated(tr.text):
            return self._ignored(tr)

        if third:
            name = languages.name(spoken)
            self._stage("heard", text=tr.text, src=spoken, tgt=user, direction="third")
            tl = self.translator.translate(tr.text, spoken, user)
            res = self._finish(tr, tl, user, self.config.incoming_speed)
            res.direction = "third"
            res.warnings.append(f"Heard {name}, which is neither {languages.name(user)} nor "
                                f"{languages.name(other)}. Translated into {languages.name(user)}.")
            return res

        if languages.same(spoken, user):
            if not other or languages.same(other, user):
                tl = Translation(tr.text, user, user, 0.0, "none")
                res = SpeechResult(tr, tl, None, direction="outgoing")
                res.warnings.append("Choose the other language at the top, or let the other person speak first.")
                return res
            self._stage("heard", text=tr.text, src=user, tgt=other, direction="outgoing")
            tl = self.translator.translate(tr.text, user, other)
            res = self._finish(tr, tl, other, self.config.outgoing_speed)
            res.direction = "outgoing"
            return res

        if not self.config.target_language:
            new, self.auto_target = self.auto_target != spoken, spoken
            if new:
                self.follow_languages()
        self._stage("heard", text=tr.text, src=spoken, tgt=user, direction="incoming")
        tl = self.translator.translate(tr.text, spoken, user)
        res = self._finish(tr, tl, user, self.config.incoming_speed)
        res.direction = "incoming"
        return res

    @staticmethod
    def _ignored(tr: Transcript) -> SpeechResult:
        """Noise that Whisper turned into a subtitle credit or similar: drop it."""
        ignored = Transcript("", tr.language, tr.device, tr.seconds, tr.detected)
        res = SpeechResult(ignored, Translation("", tr.language, tr.language, 0.0, "none"), None)
        res.warnings.append(f"Ignored noise heard as {tr.text!r}")
        return res

    def type_to_speak(self, text: str, tgt: str | None = None) -> SpeechResult:
        """Typed text bypasses Whisper. The app works out which of the two languages it is
        written in and speaks it in the other one. With no other language set, it is spoken
        untranslated."""
        user = self.config.user_language
        other = tgt or self.target
        ov = self.override()
        if ov:
            written, out = ov
        elif other and not languages.same(other, user):
            written = self.translator.which_language(text, [user, other])
            out = other if languages.same(written, user) else user
            third = self.typed_third_language(text, written, user, other)
            if third:
                written, out = third, user
        else:
            written, out = user, user
        self._stage("heard", text=text, src=written, tgt=out, direction="typed")
        tl = self.translator.translate(text, written, out)
        speed = self.config.outgoing_speed if languages.same(written, user) else self.config.incoming_speed
        res = self._finish(None, tl, out, speed)
        if languages.missing_accents(text, written) and tl.method == "nllb":
            res.warnings.append(f"Typed {languages.name(written)} without accents, so the translation may be wrong. "
                                f"Type with accents (for example é, ö, ü) for a reliable result.")
        res.direction = "typed"
        res.source_text = text
        return res

    def listen(self, audio16k: np.ndarray) -> SpeechResult:
        """Listen mode: what is heard is translated into your language as text, never spoken.
        The language chosen at the top is believed; with Auto, each sentence is detected."""
        user = self.config.user_language
        src = self.config.target_language
        self._debug = {"duration_s": round(len(audio16k) / 16_000, 2), "mode": "listen"}
        spoken = src if src and not languages.same(src, user) else self.classify(audio16k, user, None)[0]
        tr = self.transcribe(audio16k, spoken)
        if looks_hallucinated(tr.text):
            return self._ignored(tr)
        if languages.same(spoken, user):
            tl = Translation(tr.text, user, user, 0.0, "none")
        else:
            self._stage("heard", text=tr.text, src=spoken, tgt=user, direction="incoming")
            tl = self.translator.translate(tr.text, spoken, user)
        return SpeechResult(tr, tl, None, direction="incoming")

    TYPED_THIRD_MIN_WORDS = 4  # short phrases ("ok", "yes") look like many languages: keep them in the pair
    TYPED_THIRD_MIN_P = 0.9

    def typed_third_language(self, text: str, written: str, user: str, other: str) -> str | None:
        """Typed text in the third language (English between two other languages): the pair check
        only knows two languages, so ask the identifier again with the third one, and believe it
        only for a full sentence it is sure about."""
        third = self.config.third_language
        if not third or languages.same(third, user) or languages.same(third, other):
            return None
        if len(text.split()) < self.TYPED_THIRD_MIN_WORDS or not languages.get(third).nllb:
            return None
        if languages.plausible(text, written) and not languages.plausible(text, third):
            return None  # letters the third language does not use
        pick, p = self.translator._langid_pick(text, written, third)
        return third if languages.same(pick, third) and p >= self.TYPED_THIRD_MIN_P else None

    @staticmethod
    def language_name(code: str | None) -> str:
        return languages.name(code)
