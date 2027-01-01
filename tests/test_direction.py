"""Direction test for Local Mode: German user, French other person, every voice that is on this computer.

Every German clip must be translated into French and every French clip into German. The bug behind
this test (2026-12-19): the user's own language came out in the same language.

Run: uv run python tests/test_direction.py
"""
from __future__ import annotations

import sys
import time

import numpy as np

from translator import npu_env

npu_env.ensure()

from translator.config import AppConfig  # noqa: E402
from translator.engine import Engine  # noqa: E402
from translator.stt import resample  # noqa: E402

DE = ["Hallo, ich heiße Anna und wohne in Bremen.", "Können Sie mir helfen, den Weg zum Krankenhaus zu finden?",
      "Ich muss morgen früh zur Arbeit.", "Ja, das stimmt.", "Wie viel kostet die Fahrkarte nach Berlin?", "Nein.",
      "Vielen Dank."]
FR = ["Bonjour, comment allez-vous ?", "Où est la gare la plus proche ?", "Merci beaucoup pour votre aide.", "Oui.",
      "Je ne sais pas.", "Je voudrais un café, s'il vous plaît.", "Combien coûte le billet pour Lyon ?"]


def main() -> int:
    device = sys.argv[1] if len(sys.argv) > 1 else "AUTO"  # e.g. GPU to test large-v3-turbo
    eng = Engine(AppConfig(user_language="de", target_language="fr", compute_device=device))
    vm = eng.voices
    print(f"engine on {eng.stt.device} ({eng.report.whisper_model})")

    def clip(choice, text):
        a, r, _ = vm.synthesize(text, choice)
        return resample(a.astype(np.float32) / 32768.0, r)

    samples = [("de", g, t, clip(vm.catalog.choose("de", g), t)) for g in ("female", "male") for t in DE]
    samples += [("fr", g, t, clip(vm.catalog.choose("fr", g), t)) for g in ("female", "male") for t in FR]
    EN = ["Good morning, where is the station?", "I would like a cup of coffee, please.", "Can you help me with this?",
          "Thank you very much for your help."]
    samples += [("en", g, t, clip(vm.catalog.choose("en", g), t)) for g in ("female", "male") for t in EN]

    right = {"de": 0, "fr": 0, "en": 0}
    total = {"de": 0, "fr": 0, "en": 0}
    wrong = []
    secs = []
    for lang, who, text, a in samples:
        t0 = time.perf_counter()
        res = eng.local(a)
        secs.append(time.perf_counter() - t0)
        expect = {"de": ("outgoing", "de", "fr"), "fr": ("incoming", "fr", "de"), "en": ("third", "en", "de")}[lang]
        got = (res.direction, res.translation.src, res.translation.tgt)
        total[lang] += 1
        if got == expect:
            right[lang] += 1
        else:
            wrong.append((lang, who, text, got, res.translation.text))
    for w in wrong:
        print("  wrong:", w)
    fails = 0

    def check(name, ok, detail):
        nonlocal fails
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # Whole sentences must be right. Replies of one or two words are a known weak spot, counted apart.
    short = [w for w in wrong if len(w[2].split()) <= 2]
    long_wrong = [w for w in wrong if w not in short]
    check("sentences go the right way", not long_wrong, f"{len(long_wrong)} wrong; " +
          ", ".join(f"{k} {right[k]}/{total[k]}" for k in right))
    check("short replies", len(short) <= 2, f"{len(short)} wrong of {sum(len(t.split()) <= 2 for _, _, t, _ in samples)}")
    print(f"pipeline time per clip: median {np.median(secs):.2f} s, max {max(secs):.2f} s")

    # Auto mode: no target set. The first French speaker sets the target.
    eng.config.target_language = None
    eng.auto_target = None
    first = eng.local(next(s for s in samples if s[0] == "fr")[3])
    nxt = eng.local(samples[1][3])
    check("auto target", eng.auto_target == "fr" and first.direction == "incoming"
          and (nxt.direction, nxt.translation.tgt) == ("outgoing", "fr"),
          f"target became {eng.auto_target}; next German clip -> {nxt.translation.tgt}")

    # The same with a language that TinyASR writes: it must start although another model already runs.
    # Whisper cannot tell spoken Hindi from Urdu well, so both are right here.
    a, rate, _ = eng.voices.synthesize("क्या आप मुझे बता सकते हैं कि रेलवे स्टेशन कहाँ है?", eng.voice_for("hi"))
    hindi = np.concatenate([resample(a.astype(np.float32) / 32768, rate), np.zeros(4800, np.float32)]).astype(np.float32)
    eng.auto_target = None
    eng.local(hindi)
    started = bool(eng.tiny and eng.tiny.wait(300))
    again = eng.local(hindi)
    check("auto target with TinyASR", started and eng.auto_target in eng.tiny.languages and eng.auto_target in ("hi", "ur")
          and again.direction == "incoming", f"{eng.auto_target}: {again.transcript.text} -> {again.translation.text}")
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
