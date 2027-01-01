"""Speed test: one spoken sentence through speech recognition, translation and speech, timed,
with the memory the models take. Two profiles: low spec (small model on the CPU) and high end
(large-v3 turbo on the best device)."""
from __future__ import annotations

import gc
import json
import statistics
import sys
import threading
import time

import numpy as np

from . import hardware, models, paths

RESULTS_FILE = paths.CACHE_DIR / "speedtest.json"  # last result per profile, kept across restarts

RUNS = 4  # the first run warms up the device and is not counted


def plan(profile: str, config, report) -> dict:
    """What the profile loads, and the estimated memory, before anything runs."""
    if profile == "low":
        speech, device, size = hardware.best_speech_model("CPU", config.user_language, config.target_language), "CPU", "600M"
        if speech == hardware.TINY:  # the test sentence is in a language that its packs here may not know
            speech = hardware.WHISPER_SMALL
    elif profile == "high":
        speech = hardware.WHISPER_TURBO
        device = "GPU" if "GPU" in report.devices else "CPU"
        size = "1.3B" if models.is_downloaded(models.NLLB_LARGE_REPO) else "600M"
    else:
        raise ValueError("Unknown profile")
    label = hardware.MODELS[speech]["label"]
    nllb = models.NLLB_MODELS[size]
    # Windows GPUs (DirectML) run the fp16 ONNX export of the same model, not the OpenVINO one.
    directml = device == "GPU" and report.gpu_backend == "directml"
    if directml:
        speech = hardware.MODELS[speech]["onnx"]
    # A newer model works beside the small Whisper, which finds the language.
    helper = [hardware.WHISPER_SMALL] if hardware.is_fast(speech) else []
    speech_gb = round(sum(models.memory_estimate_gb(r) for r in (speech, *helper)), 1)
    nllb_gb = models.memory_estimate_gb(nllb)
    missing = [{"repo": r, "mb": round(models.size_mb(r))} for r in (speech, *helper, nllb) if not models.is_downloaded(r)]
    return {
        "profile": profile, "label": {"low": "Without a graphics card", "high": "High end"}[profile],
        "speech": label.split(" (")[0],
        "speech_device": device, "directml": directml,
        "translation": f"NLLB {size}", "translation_device": "CPU",
        # The CPU runtime adds about 0.5 GB (low spec test: 1.2 GB estimated, 1.68 GB measured 2026-12-19).
        "estimate_gb": round(speech_gb + nllb_gb + models.VOICE_MEMORY_MB / 1024 + (0.5 if device == "CPU" else 0), 1),
        "estimate_graphics_gb": speech_gb if device == "GPU" else 0.0,
        "missing": missing,
        "_repos": (speech, nllb),
    }


def _meminfo(key: str, path: str = "/proc/meminfo") -> float | None:
    """A /proc value in MB (Linux only; None elsewhere)."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def _avail() -> float | None:
    if sys.platform == "win32":
        from . import winmem
        return winmem.available_mb()
    return _meminfo("MemAvailable")


def _rss() -> float | None:
    if sys.platform == "win32":
        from . import winmem
        return winmem.process_ram_mb()
    return _meminfo("VmRSS", "/proc/self/status")


class _MemoryWatch:
    """Samples free system memory, this process's RAM and (Windows) its dedicated graphics memory
    while the test runs, to catch the peak."""

    def __init__(self):
        gc.collect()
        self.gpu = None
        if sys.platform == "win32":
            from . import winmem
            self.gpu = winmem.GpuMemory()
        self.base_gpu = (self.gpu.read() or 0.0) if self.gpu else None
        self.max_gpu = self.base_gpu
        self.base_avail = _avail()
        self.base_rss = _rss()
        self.min_avail, self.max_rss = self.base_avail, self.base_rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop.wait(0.1):
            a, r = _avail(), _rss()
            if self.gpu:
                g = self.gpu.read()
                if g is not None:
                    self.max_gpu = max(self.max_gpu, g)
            if a is not None:
                self.min_avail = min(self.min_avail, a)
            if r is not None:
                self.max_rss = max(self.max_rss, r)

    def stop(self) -> dict:
        if self._stop.is_set():
            return {}
        self._stop.set()
        self._t.join()
        gpu = round((self.max_gpu - self.base_gpu) / 1024, 2) if self.gpu and self.max_gpu else None
        if self.gpu:
            self.gpu.close()
        if self.base_avail is None:
            return {"memory_gb": None, "process_ram_gb": None, "graphics_gb": gpu}
        return {"memory_gb": round((self.base_avail - self.min_avail) / 1024, 2),
                "process_ram_gb": round((self.max_rss - self.base_rss) / 1024, 2),
                "graphics_gb": gpu}


def run(profile: str, config, report, progress=lambda msg: None) -> dict:
    p = plan(profile, config, report)
    if p["missing"]:
        names = ", ".join(f"{m['repo'].split('/')[-1]} ({m['mb']} MB)" for m in p["missing"])
        raise ValueError(f"The {p['label'].lower()} test needs a model that is not downloaded: {names}. "
                         "Select it in Options first.")
    speech_repo, nllb_repo = p.pop("_repos")
    from .cli import SENTENCES  # heavy imports only when a test runs
    from .stt import WhisperSTT, resample
    from .translate import NLLBTranslator
    from .tts import VoiceManager, VoiceUnavailable

    voices = VoiceManager(keep=1)
    src = None
    for lang in dict.fromkeys([config.user_language, "en", "fr", "de", "es"]):
        if lang in SENTENCES:
            try:
                choice = voices.catalog.choose(lang, config.voice_gender, config.piper_locale_overrides)
            except VoiceUnavailable:
                continue
            if voices.is_downloaded(choice):
                src = lang
                break
    if src is None:
        raise ValueError("The speed test needs an English, French, German or Spanish voice. Download one in Voices.")
    tgt = next(l for l in ("fr", "de", "es", "en") if l != src)

    watch = _MemoryWatch()
    helper = None
    try:
        progress(f"Speed test ({p['label'].lower()}): loading the models")
        t0 = time.perf_counter()
        if p["directml"]:
            from .stt_ort import OrtWhisperSTT
            stt = OrtWhisperSTT(models.local_dir(speech_repo), "GPU")
        elif hardware.is_fast(speech_repo):
            from . import stt_fast
            helper = WhisperSTT(models.local_dir(hardware.WHISPER_SMALL), "CPU")
            stt = stt_fast.load(speech_repo, models.local_dir(speech_repo))
        else:
            stt = WhisperSTT(models.local_dir(speech_repo), p["speech_device"])
        translator = NLLBTranslator(models.local_dir(nllb_repo))
        voices.preload(choice)
        load_s = time.perf_counter() - t0

        text = SENTENCES[src]
        audio, rate, _ = voices.synthesize(text, choice)
        a16 = resample(audio.astype(np.float32) / 32768.0, rate)
        heard, translated, spoken = [], [], []
        for i in range(RUNS):
            progress(f"Speed test ({p['label'].lower()}): sentence {i + 1} of {RUNS}")
            tr = stt.transcribe(a16, src)
            tl = translator.translate(tr.text or text, src, tgt)
            _, _, tts_s = voices.synthesize(text, choice)
            if i:  # run 1 warms up the device
                heard.append(tr.seconds)
                translated.append(tl.seconds)
                spoken.append(tts_s)
        mem = watch.stop()
    finally:
        watch.stop()  # no-op if it already stopped
        # On DirectML the GPU model must be freed before the app loads its own again (see engine).
        stt = helper = translator = voices = None
        gc.collect()

    med = statistics.median
    total = med(heard) + med(translated) + med(spoken)
    p.update({
        "sentence_s": round(len(a16) / 16000, 1),
        "load_s": round(load_s, 1),
        "speech_s": round(med(heard), 2), "translation_s": round(med(translated), 2), "voice_s": round(med(spoken), 2),
        "total_s": round(total, 2),
        **mem,
        "shared_graphics": p["speech_device"] == "GPU" and "igpu" in report.devices.get("GPU", "").lower(),
        "time": time.strftime("%H:%M"),
    })
    return p


def save(results: dict[str, dict]) -> None:
    try:
        RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_FILE.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass  # results are a convenience; the test itself worked


def load() -> dict[str, dict]:
    """Saved results per profile. Older files (another format) are ignored."""
    try:
        data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {k: v for k, v in data.items() if k in ("low", "high") and isinstance(v, dict) and "total_s" in v}
