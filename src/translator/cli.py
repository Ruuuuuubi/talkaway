"""Phase 1 command-line entry points.

talkaway-probe     print the hardware report
talkaway-selftest  offline round trip: Piper speaks -> Whisper hears -> NLLB translates -> Piper speaks
"""
from __future__ import annotations

import argparse
import re
import sys
import time

from . import hardware, languages, npu_env
from .config import AppConfig
from .stt import resample

SENTENCES = {
    "en": "Good morning. Could you tell me where the nearest train station is?",
    "no": "God morgen. Kan du fortelle meg hvor den nærmeste togstasjonen er?",
    "fr": "Bonjour. Pouvez-vous me dire où se trouve la gare la plus proche?",
    "de": "Guten Morgen. Können Sie mir sagen, wo der nächste Bahnhof ist?",
    "es": "Buenos días. ¿Puede decirme dónde está la estación de tren más cercana?",
}


def probe_main() -> None:
    npu_env.ensure()
    p = argparse.ArgumentParser(description="Hardware probe")
    p.add_argument("--device", default="AUTO", choices=["AUTO", "NPU", "GPU", "CPU"])
    r = hardware.probe(p.parse_args().device)
    print(r.to_json())


def _words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _overlap(a: str, b: str) -> float:
    wa, wb = _words(a), set(_words(b))
    return sum(w in wb for w in wa) / max(1, len(wa))


def _sentence_similarity(ref: str, out: str) -> float:
    """Worst per-sentence character similarity. A wrong sentence ("How are you?" for
    "Good morning.") scores ~0.15; spelling variants ("Godmorgen" / "God morgen") ~0.95."""
    import difflib

    def norm(s: str) -> str:
        return " ".join(_words(s))

    def sents(s: str) -> list[str]:
        return [norm(x) for x in re.split(r"(?<=[.!?])\s+", s.strip()) if norm(x)]

    r, o = sents(ref), sents(out)
    if len(r) != len(o):
        r, o = [norm(ref)], [norm(out)]
    return min(difflib.SequenceMatcher(None, a, b).ratio() for a, b in zip(r, o))


def selftest_main() -> None:
    npu_env.ensure()
    p = argparse.ArgumentParser(description="Offline round-trip self-test")
    p.add_argument("--user", default="en", help="user language (default en)")
    p.add_argument("--target", default="fr", help="target language (default fr)")
    p.add_argument("--gender", default="female", choices=["female", "male"])
    p.add_argument("--device", default="AUTO", choices=["AUTO", "NPU", "GPU", "CPU"])
    p.add_argument("--whisper", default=None, help="override Whisper repo id")
    p.add_argument("--play", action="store_true", help="play the synthesized audio")
    a = p.parse_args()

    from .audio_out import play
    from .engine import Engine

    cfg = AppConfig(user_language=a.user, voice_gender=a.gender, compute_device=a.device, whisper_model=a.whisper)
    t0 = time.perf_counter()
    eng = Engine(cfg)
    print(f"[hw] state {eng.report.state}, {eng.report.label}, Whisper {cfg.whisper_model or eng.report.whisper_model}"
          f" on {eng.stt.device}, load {eng.stt.load_seconds:.1f} s, engine ready {time.perf_counter() - t0:.1f} s")
    for n in eng.report.notes:
        print("[hw] note:", n)
    for f in eng.report.fixes:
        print("[hw] fix: ", f)

    failures = 0

    def check(label: str, ok: bool, detail: str) -> None:
        nonlocal failures
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")

    for src, dst, speed_attr in ((a.user, a.target, "outgoing_speed"), (a.target, a.user, "incoming_speed")):
        text = SENTENCES.get(src)
        if not text:
            print(f"[skip] no test sentence for {src}")
            continue
        audio, rate, voice = eng.speak(text, src, 1.0)
        print(f"\n== {languages.name(src)} -> {languages.name(dst)}  (voice {voice.voice}, {voice.gender} via {voice.gender_source})")
        if voice.note:
            print("[note]", voice.note)
        a16 = resample(audio.astype("float32") / 32768.0, rate)

        t = time.perf_counter()
        detected = eng.stt.detect_language(a16)
        check(f"language detect ({eng.stt.device if hasattr(eng.stt, 'probabilities') else 'CPU'})", detected == src, f"{detected!r} in {time.perf_counter() - t:.2f} s")

        tr = eng.stt.transcribe(a16, src)
        check("transcribe", _overlap(text, tr.text) >= 0.6, f"{tr.text!r} ({tr.seconds:.2f} s on {tr.device})")

        tl = eng.translator.translate(tr.text, src, dst)
        ref = SENTENCES.get(dst)
        if ref:  # the test sentences are translations of each other
            score = _sentence_similarity(ref, tl.text)
            check("translate", score >= 0.6, f"{tl.text!r} ({tl.seconds:.2f} s, worst sentence {score:.2f} vs reference)")
        else:
            check("translate", bool(tl.text), f"{tl.text!r} ({tl.seconds:.2f} s, no reference)")

        out, orate, ovoice = eng.speak(tl.text, dst, getattr(cfg, speed_attr))
        check("synthesize", len(out) > orate // 2, f"{len(out) / orate:.1f} s of audio, voice {ovoice.voice}")
        if a.play:
            play(out, orate).wait()

    # Speed control: length_scale must change the duration.
    fast, r, _ = eng.speak(SENTENCES["en"], "en", 0.8)
    slow, _, _ = eng.speak(SENTENCES["en"], "en", 1.3)
    # Piper adds fixed silence and random duration noise, so the ratio is below 1.3/0.8.
    check("speed control", len(slow) > len(fast) * 1.15, f"0.8 -> {len(fast) / r:.1f} s, 1.3 -> {len(slow) / r:.1f} s")

    # A language with no Piper voice must give a clear warning, not a crash.
    res = eng.type_to_speak("Thank you", "hr")
    check("no-voice warning", res.audio is None and bool(res.warnings), f"{res.translation.text!r}; {res.warnings}")

    print(f"\n{'ALL PASSED' if not failures else f'{failures} FAILED'}")
    sys.exit(1 if failures else 0)
