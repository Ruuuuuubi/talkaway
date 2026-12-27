"""Text-to-speech with Piper, voices downloaded on demand from rhasspy/piper-voices.

voice_catalog.json maps each Piper locale to a female and a male voice, because Piper's
voices.json has no gender field. Each entry records where its gender came from; most are
inferred from the voice name and should be checked with Preview.
"""
from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import languages, paths

PIPER_REPO = "rhasspy/piper-voices"
# Large voices that also exist in a lighter version, from the same speaker. On two processor cores the large
# English one needs 1.1 s for a sentence, a lighter one 0.2 s (2026-12-27). Small computers get the lighter one.
LIGHTER = {"de_DE-thorsten-high", "en_GB-cori-high", "en_US-ljspeech-high"}


@dataclass
class VoiceChoice:
    locale: str
    voice: str  # e.g. "en_GB-cori-high"
    onnx: str  # repo path of the .onnx file
    speaker: int | None
    gender: str  # "female" | "male" | "unknown"
    gender_source: str
    note: str = ""  # shown in the status bar, e.g. gender fallback


class VoiceUnavailable(Exception):
    """No Piper voice for this language: translate incoming, warn that outgoing audio is off."""


class VoiceCatalog:
    def __init__(self, path: Path = paths.VOICE_CATALOG_FILE, small: bool | None = None):
        """`small`: prefer lighter voices. None = decide by this computer."""
        if small is None:
            from . import hardware

            small = hardware.small_computer()
        self.small = small
        self.data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.locales: dict[str, dict] = self.data["languages"]

    def locale_for(self, lang: str, overrides: dict[str, str] | None = None) -> str:
        lang_row = languages.get(lang)
        if not lang_row.piper:
            raise VoiceUnavailable(f"No Piper voice exists for {lang_row.name}. Outgoing audio is unavailable.")
        loc = (overrides or {}).get(lang_row.code)
        return loc if loc in lang_row.piper else lang_row.piper[0]

    def choose(self, lang: str, gender: str, overrides: dict[str, str] | None = None) -> VoiceChoice:
        loc = self.locale_for(lang, overrides)
        entry = self.locales[loc]
        other = "male" if gender == "female" else "female"
        note = ""
        if gender in entry:
            pick, g = entry[gender], gender
        elif other in entry:
            pick, g = entry[other], other
            note = f"{entry['name']}: only a {other} voice is available."
        else:
            pick, g = entry["unknown_gender"], "unknown"
            note = f"{entry['name']}: no voice with a known gender; using {pick['voice']}."
        voice, onnx = pick["voice"], pick["onnx"]
        # A large voice that is already here stays in use: the computer may have no internet now.
        if self.small and voice in LIGHTER and not (paths.VOICES_DIR / onnx).exists():
            voice, onnx = voice.replace("-high", "-medium"), onnx.replace("/high/", "/medium/").replace("-high", "-medium")
        return VoiceChoice(loc, voice, onnx, pick.get("speaker"), g, pick["gender_source"], note)


class VoiceManager:
    """Downloads, caches and runs Piper voices. Keeps the most recent `keep` voices in RAM."""

    def __init__(self, voices_dir: Path = paths.VOICES_DIR, keep: int = 2, catalog: VoiceCatalog | None = None):
        self.voices_dir = Path(voices_dir)
        self.catalog = catalog or VoiceCatalog()
        self.keep = keep
        self._loaded: OrderedDict[str, object] = OrderedDict()
        self._lock = threading.Lock()

    # -- files --------------------------------------------------------------------------
    def local_path(self, choice: VoiceChoice) -> Path:
        return self.voices_dir / choice.onnx

    def is_downloaded(self, choice: VoiceChoice) -> bool:
        p = self.local_path(choice)
        return p.exists() and p.with_suffix(".onnx.json").exists()

    def download(self, choice: VoiceChoice) -> Path:
        from huggingface_hub import hf_hub_download

        from . import downloads

        names = [choice.onnx, choice.onnx + ".json"]
        with downloads.watch(f"Downloading voice {choice.voice}", self.voices_dir,
                             downloads.remote_bytes(PIPER_REPO, files=names)):
            for name in names:
                hf_hub_download(PIPER_REPO, name, local_dir=self.voices_dir)
        return self.local_path(choice)

    def downloaded_voices(self) -> list[str]:
        return sorted(p.stem for p in self.voices_dir.rglob("*.onnx"))

    def delete(self, choice: VoiceChoice) -> None:
        with self._lock:
            self._loaded.pop(choice.voice, None)
        for p in (self.local_path(choice), self.local_path(choice).with_suffix(".onnx.json")):
            p.unlink(missing_ok=True)

    # -- runtime ------------------------------------------------------------------------
    def _voice(self, choice: VoiceChoice):
        from piper_tts import PiperVoice

        with self._lock:
            if choice.voice in self._loaded:
                self._loaded.move_to_end(choice.voice)
                return self._loaded[choice.voice]
        if not self.is_downloaded(choice):
            self.download(choice)
        voice = self._load_small(choice) if self.catalog.small else PiperVoice.load(self.local_path(choice))
        with self._lock:
            self._loaded[choice.voice] = voice
            while len(self._loaded) > self.keep:
                self._loaded.popitem(last=False)
        return voice

    def _load_small(self, choice: VoiceChoice):
        """PiperVoice.load(), but memory goes back after each sentence. Two voices then take 0.2 GB in place
        of 0.7 GB, and a sentence takes about a fifth longer (2026-12-27)."""
        import onnxruntime as ort
        from piper_tts import PiperConfig, PiperVoice

        path = self.local_path(choice)
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False
        config = json.loads(path.with_suffix(".onnx.json").read_text(encoding="utf-8"))
        return PiperVoice(config=PiperConfig.from_dict(config),
                          session=ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"]))

    def preload(self, choice: VoiceChoice) -> None:
        self._voice(choice)

    def synthesize(self, text: str, choice: VoiceChoice, speed: float = 1.0) -> tuple[np.ndarray, int, float]:
        """Return (int16 mono audio, sample rate, compute seconds).

        `speed` is Piper's length_scale: < 1.0 faster, > 1.0 slower.
        """
        from piper_tts import SynthesisConfig

        voice = self._voice(choice)
        cfg = SynthesisConfig(speaker_id=choice.speaker, length_scale=float(speed))
        t0 = time.perf_counter()
        chunks = list(voice.synthesize(text, syn_config=cfg))
        secs = time.perf_counter() - t0
        if not chunks:
            return np.zeros(0, dtype=np.int16), voice.config.sample_rate, secs
        audio = np.concatenate([c.audio_int16_array for c in chunks])
        return audio, chunks[0].sample_rate, secs
