"""Speech-to-text with openvino_genai.WhisperPipeline.

NPU language workaround (from the spec, OpenVINO issue #39456 - not independently verified):
the NPU pipeline can lock onto the previous speaker's language when it auto-detects.
So auto-detection always runs on a separate CPU pipeline, and every call on the main
device gets an explicit language="<|xx|>" token.
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths

SAMPLE_RATE = 16_000


@dataclass
class Transcript:
    text: str
    language: str  # Whisper code, e.g. "en"
    device: str
    seconds: float  # compute time
    detected: bool  # True if the language came from auto-detection


class WhisperSTT:
    def __init__(self, model_dir: Path, device: str, cache_dir: Path = paths.OV_CACHE_DIR,
                 detect_model_dir: Path | None = None, lazy: bool = False):
        """`detect_model_dir`: smaller model for CPU language detection. large-v3-turbo takes
        5-6 s to detect on this CPU, whisper-small 1.4-2.6 s (measured 2026-12-19).
        `lazy`: open the model at the first use, which may never come (engine.py)."""
        import openvino_genai as ov_genai

        self._ov_genai = ov_genai
        self.model_dir = Path(model_dir)
        self.detect_model_dir = Path(detect_model_dir) if detect_model_dir else self.model_dir
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # One lock per pipeline: incoming/outgoing call tracks and phone requests queue on it.
        self._lock = threading.Lock()
        self._detect_lock = threading.Lock()

        self._open_lock = threading.Lock()
        self._opened = None
        self.load_seconds = 0.0
        self._detector = None  # loaded on first use
        if not lazy:
            self.open()

        cfg = json.loads((self.model_dir / "generation_config.json").read_text())
        self.languages = {t.strip("<|>") for t in cfg.get("lang_to_id", {})}

    def open(self):
        """The loaded model. Loads it the first time."""
        with self._open_lock:
            if self._opened is None:
                t0 = time.perf_counter()
                self._opened = self._ov_genai.WhisperPipeline(str(self.model_dir), self.device, CACHE_DIR=str(self.cache_dir))
                self.load_seconds = time.perf_counter() - t0
            return self._opened

    @property
    def opened(self) -> bool:
        return self._opened is not None

    @property
    def _pipe(self):
        return self._opened or self.open()

    # -- language detection (always CPU) ------------------------------------------------
    def _get_detector(self):
        if self._detector is None and self.device == "CPU" and self.detect_model_dir == self.model_dir:
            self._detector = self._pipe
        if self._detector is None:
            self._detector = self._ov_genai.WhisperPipeline(str(self.detect_model_dir), "CPU", CACHE_DIR=str(self.cache_dir))
        return self._detector

    def detect_language(self, audio: np.ndarray) -> str:
        """Free language detection over all ~99 languages, on the CPU detector.

        Unreliable for language A: measured 2026-12-19 on 77 language A clips, whisper-small
        said language A 48 % of the time (Swedish, Danish, English, German otherwise).
        Use detect_between() whenever the two languages of the conversation are known.
        """
        audio = _as_input(audio)
        detector = self._get_detector()
        with self._lock if detector is self._pipe else self._detect_lock:
            res = detector.generate(audio, max_new_tokens=1, task="transcribe")
        return _language_of(res)

    def detect_between(self, audio: np.ndarray, candidates: list[str]) -> str:
        """Pick the most likely language out of `candidates` only (the two conversation languages).

        Restricting Whisper's language tokens raised language A from 48 % to 94-96 % correct,
        language B 14/14 (2026-12-19). Runs on the main device: on the NPU it gave the same
        answers as the CPU, 112 ms instead of 956 ms, with no lock-on when languages alternated.
        """
        audio = _as_input(audio)
        cfg = self._pipe.get_generation_config()
        tokens = {f"<|{c}|>" for c in candidates}
        restricted = {k: v for k, v in cfg.lang_to_id.items() if k in tokens}
        if len(restricted) < 2:
            raise ValueError(f"Whisper model supports fewer than two of {candidates}")
        cfg.lang_to_id = restricted
        cfg.max_new_tokens = 1
        with self._lock:
            res = self._pipe.generate(audio, cfg)
        return _language_of(res)

    def transcribe_between(self, audio: np.ndarray, candidates: list[str]) -> Transcript:
        """One pass: Whisper picks the language from `candidates` only, then transcribes in it."""
        audio = _as_input(audio)
        cfg = self._pipe.get_generation_config()
        tokens = {f"<|{c}|>" for c in candidates}
        restricted = {k: v for k, v in cfg.lang_to_id.items() if k in tokens}
        if len(restricted) < 2:
            raise ValueError(f"Whisper model supports fewer than two of {candidates}")
        cfg.lang_to_id = restricted
        cfg.language = None
        cfg.task = "transcribe"
        t0 = time.perf_counter()
        with self._lock:
            res = self._pipe.generate(audio, cfg)
        return Transcript(text=res.texts[0].strip() if res.texts else "", language=_language_of(res),
                          device=self.device, seconds=time.perf_counter() - t0, detected=True)

    # -- transcription ------------------------------------------------------------------
    def transcribe(self, audio: np.ndarray, language: str | None = None) -> Transcript:
        audio = _as_input(audio)
        detected = language is None
        if detected:
            language = self.detect_language(audio)
        if language not in self.languages:
            raise ValueError(f"Whisper model does not support language {language!r}")
        t0 = time.perf_counter()
        with self._lock:
            res = self._pipe.generate(audio, language=f"<|{language}|>", task="transcribe")
        return Transcript(
            text=res.texts[0].strip() if res.texts else "",
            language=language,
            device=self.device,
            seconds=time.perf_counter() - t0,
            detected=detected,
        )


# Whisper was trained on subtitled video, so noise and silence come out as subtitle credits,
# broadcaster tags or URLs (measured 2026-12-19: Scandinavian silence -> a subtitler's
# credit line, German -> "Untertitel im Auftrag des ZDF", English -> "you"). These patterns are
# never real conversation. Real short replies ("Vielen Dank.", "Bye.") are NOT filtered.
_HALLUCINATION = re.compile(
    r"teksting|tekster av|undertekst|untertitel|sous-titr|subt[ií]tul|subtitles? by|captions? by"
    r"|amara\.org|thanks? (you )?for watching|takk for (at du )?(så|ser)|www\.|\.com\b|\b(zdf|swr|ard|nrk|bbc)\b"
    r"|^\W*$|^\W*you\W*$",
    re.IGNORECASE,
)


def _language_of(res) -> str:
    lang = getattr(res, "language", None) or (getattr(res, "languages", None) or [None])[0]
    if isinstance(lang, (list, tuple)):
        lang = lang[0] if lang else None
    if not lang:
        raise RuntimeError("Whisper returned no language")
    return str(lang).strip("<|>")


def looks_hallucinated(text: str) -> bool:
    return bool(_HALLUCINATION.search(text.strip()))


def _as_input(audio: np.ndarray) -> list[float] | np.ndarray:
    """Mono float32 in [-1, 1]. Only whole numbers (int16) are scaled down. A float a little above 1.0
    is a loud voice and is clipped: dividing it made the sentence silent, and Whisper then wrote
    "Thank you." (found 2026-12-23)."""
    whole = np.issubdtype(np.asarray(audio).dtype, np.integer)
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    return a / 32768.0 if whole else np.clip(a, -1.0, 1.0)


def resample(audio: np.ndarray, src_rate: int, dst_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Linear-interpolation resample. Good enough for speech recognition input."""
    if src_rate == dst_rate:
        return audio.astype(np.float32)
    n = int(round(len(audio) * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)
