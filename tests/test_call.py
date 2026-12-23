"""Call Mode (Phase 3) and the 10-second buffer (Phase 4), without real sound devices.

Two fake inputs stream a scripted call in real time: the user's microphone (English) and the call
app's sound (French). Two fake mixers record what would be played where. Checks: each side is
translated in the right direction, own sentences go into the call and theirs to the headphones,
the mixers get the pass-through at the configured volume, panic clears everything, and
"Again: last 10 s" translates the other person's last sentence again.

Run: uv run python tests/test_call.py
"""
from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

from translator import npu_env

npu_env.ensure()

from translator import call as callmod  # noqa: E402
from translator import devices  # noqa: E402
from translator.config import AppConfig  # noqa: E402
from translator.engine import Engine  # noqa: E402
from translator.live import RingBuffer, split_speech  # noqa: E402
from translator.stt import resample  # noqa: E402
from translator.transcript import Transcript  # noqa: E402

RATE = 16_000
GAP = 25.0 if os.environ.get("TALKAWAY_TEST_SLOW") else 7.0  # longer pauses on a small test computer
SCRIPTS: dict[str, list[np.ndarray]] = {}


class FakeCapture:
    def __init__(self, name, on_audio):
        self.name, self.on_audio = name, on_audio
        self._t = None

    def start(self):
        if self._t is None:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()

    def stop(self):
        pass

    def _run(self):
        stream = np.concatenate(SCRIPTS[self.name])
        rng = np.random.default_rng(len(self.name))
        t0 = time.monotonic()
        for pos in range(0, len(stream) - 512, 512):
            self.on_audio(stream[pos:pos + 512] + rng.normal(0, 0.002, 512).astype(np.float32))
            time.sleep(max(0.0, t0 + (pos + 512) / RATE - time.monotonic()))  # exact time, like a real device


class FakeDone:
    def wait(self): return 0
    def poll(self): return 0
    def kill(self): pass


class FakeMixer:
    def __init__(self, name):
        self.name = name
        self.voices: list[tuple[float, float]] = []  # (seconds, gain)
        self.live_gains: set[float] = set()
        self.cleared = 0
        self._until = 0.0

    def start(self): pass
    def stop(self): pass

    def add_voice(self, audio, rate, gain=1.0):
        if gain <= 0:
            return 0.0
        secs = len(audio) / rate
        self.voices.append((round(secs, 2), gain))
        self._until = time.monotonic() + secs
        return secs

    def add_live(self, block, gain):
        if gain > 0:
            self.live_gains.add(gain)

    @property
    def voice_playing(self):
        return time.monotonic() < self._until

    def clear(self):
        self.cleared += 1
        self._until = 0.0


def unit_checks(check) -> None:
    r = RingBuffer(seconds=1.0)
    for k in range(40):
        r.append(np.full(512, k, np.float32))
    got = r.get()
    check("ring keeps the last second", len(got) == RATE and got[-1] == 39 and got[0] >= 8, f"{len(got)} samples")
    m = callmod.Mixer(None)
    m._stream = object()  # pretend it is open
    m._rate = RATE
    m.add_live(np.full(512, 0.5, np.float32), 0.2)
    m.add_live(np.full(256, 0.5, np.float32), 0.2)
    check("mixer adds sounds together", abs(m._buf[0] - 0.2) < 1e-6 and abs(m._buf[300] - 0.1) < 1e-6,
          f"{m._buf[0]:.2f} / {m._buf[300]:.2f}")
    check("loopback names", devices.is_loopback("Loop-back 1/2 (USB Audio)") and devices.is_loopback("Stereo Mix")
          and not devices.is_loopback("Microphone (USB)"), "loopback inputs recognised")


def main() -> int:
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    unit_checks(check)

    callmod.DeviceCapture = FakeCapture
    callmod.Mixer = FakeMixer
    cfg = AppConfig(user_language="en", target_language="fr", voice_gender="female", call_mode=True,
                    call_mic_device="mic", call_their_device="them", call_headphones_device="ears",
                    call_send_device="send")
    eng = Engine(cfg)
    print(f"engine on {eng.stt.device} ({eng.report.whisper_model})")
    events: list[tuple[str, dict]] = []
    live = callmod.CallLive(eng, Transcript(), lambda k, p: events.append((k, p)))

    def speech(lang, text, gender="male"):
        c = eng.voices.catalog.choose(lang, gender)
        a, r, _ = eng.voices.synthesize(text, c)
        return resample(a.astype(np.float32) / 32768.0, r)

    sil = lambda s: np.zeros(int(RATE * s), np.float32)  # noqa: E731
    fr = speech("fr", "Bonjour, pouvez-vous m'aider à trouver la gare?")
    # The voice sometimes pauses after "Yes," as long as after a sentence. Two sentences would then be
    # right, and this test counts them: use a reading without that pause.
    for _ in range(10):
        en = speech("en", "Yes, the train station is behind the museum.", "female")
        if len(split_speech(np.concatenate([en, sil(1.0)]), cfg.vad_threshold)) == 1:
            break
    # The user speaks first; the other person answers later, so their sentence is still inside the
    # last 10 seconds when "Again" is tested.
    SCRIPTS["mic"] = [sil(0.5), en, sil(GAP + len(fr) / RATE + 2.0)]
    SCRIPTS["them"] = [sil(0.5 + len(en) / RATE + GAP), fr, sil(2.0)]
    live.start()
    t = time.monotonic()
    total = max(sum(len(x) for x in v) for v in SCRIPTS.values()) / RATE
    while time.monotonic() - t < total + 1:
        time.sleep(0.2)
    while (not live._jobs.empty() or live.state not in ("listening", "idle")) and time.monotonic() - t < total + 20:
        time.sleep(0.1)

    entries = live.transcript.entries()
    for e in entries:
        print(f"  #{e.id} {e.direction:8} {e.src}->{e.tgt} {e.seconds:.2f}s  {e.original!r} -> {e.translated!r}")
    dirs = [(e.direction, e.src, e.tgt) for e in entries]
    check("their French to English", ("incoming", "fr", "en") in dirs)
    check("your English to French", ("outgoing", "en", "fr") in dirs)
    check("two sentences, nothing extra", len(entries) == 2, f"{len(entries)} entries")
    ears, send = live.ears, live.send
    check("translation of them in the headphones", any(g == 1.0 for _, g in ears.voices), f"ears: {ears.voices}")
    check("your translation into the call", any(g == 1.0 for _, g in send.voices), f"send: {send.voices}")
    check("you hear your own translation quieter", any(g == cfg.outgoing_self_monitor_volume for _, g in ears.voices))
    check("their real voice under it", ears.live_gains == {cfg.incoming_original_volume}, f"{ears.live_gains}")
    check("your real voice into the call", send.live_gains == {cfg.outgoing_native_passthrough}, f"{send.live_gains}")

    who = {p["who"] for k, p in events if k == "level"}
    check("the speech line knows whose voice it is", who == {"me", "them"}, f"{who}")
    n_ears, n_send = len(ears.voices), len(send.voices)
    live.say_again(next(e.id for e in entries if e.direction == "incoming"))
    ta = time.monotonic()
    while len(ears.voices) == n_ears and time.monotonic() - ta < 20:
        time.sleep(0.1)
    check("say it again: theirs only to the headphones", len(ears.voices) == n_ears + 1 and len(send.voices) == n_send,
          f"ears +{len(ears.voices) - n_ears}, send +{len(send.voices) - n_send}")

    # Phase 4: translate their last 10 seconds again (their French sentence is still in the buffer).
    n_before = len(live.transcript.entries())
    queued = live.replay()
    t2 = time.monotonic()
    while len(live.transcript.entries()) == n_before and time.monotonic() - t2 < 20:
        time.sleep(0.1)
    new = live.transcript.entries()[n_before:]
    check("again: last 10 s", queued >= 1 and any(e.direction == "incoming" and e.src == "fr" for e in new),
          f"{queued} queued; {[(e.direction, e.src) for e in new]}")

    # Typed text in your language is spoken into the call, not into your own headphones.
    n_send = len(send.voices)
    live.say("Thank you, I will call again tomorrow.")
    t3 = time.monotonic()
    while len(send.voices) == n_send and time.monotonic() - t3 < 20:
        time.sleep(0.1)
    check("typed text goes into the call", len(send.voices) > n_send, f"send: {send.voices}")

    live.say("One moment please.")
    live.panic()
    check("panic clears both mixers and stops", ears.cleared and send.cleared and not live.listening,
          f"ears cleared {ears.cleared}, send cleared {send.cleared}")
    # Listen mode: news read with hardly any pauses. Sentences must be cut at dips in the voice,
    # not after the 15 s safety limit, and nothing may be spoken.
    news = ["Le gouvernement a présenté ce matin un nouveau plan pour les transports publics.",
            "Les trains régionaux seront plus fréquents dès le mois prochain.",
            "Selon le ministre, les prix des billets resteront stables cette année.",
            "Dans le nord du pays, une tempête a provoqué des coupures d'électricité.",
            "Les équipes de secours travaillent toute la nuit pour rétablir le courant."]
    gap = sil(0.12)  # a newsreader's breath, far shorter than the 0.6 s pause of a conversation
    stream = [sil(0.5)]
    for t in news:
        stream += [speech("fr", t), gap]
    SCRIPTS["news"] = stream + [sil(4.0)]
    cfg.listen_device = "news"
    played_before = len(live.ears.voices) + len(live.send.voices)
    spoken: list[int] = []
    lst = callmod.ListenLive(eng, Transcript(), lambda k, p: None,
                             player=lambda a, r: spoken.append(len(a)) or FakeDone())
    lst.start()
    t0 = time.monotonic()
    news_s = sum(len(x) for x in SCRIPTS["news"]) / RATE
    while time.monotonic() - t0 < news_s + 1:
        time.sleep(0.2)
    while (not lst._jobs.empty() or lst.state == "processing") and time.monotonic() - t0 < news_s + 30:
        time.sleep(0.1)
    lst.stop()
    got = lst.transcript.entries()
    for e in got:
        seg = len(lst._audio_by_entry.get(e.id, [])) / RATE
        print(f"  listen #{e.id} {e.src}->{e.tgt} segment {seg:.1f}s + {e.seconds:.2f}s  {e.translated!r}")
    segs = [len(lst._audio_by_entry.get(e.id, [])) / RATE for e in got]
    worst = max((sg + e.seconds for sg, e in zip(segs, got)), default=0)
    check("listen: French news to English", len(got) >= 3 and all((e.src, e.tgt) == ("fr", "en") for e in got),
          f"{len(got)} sentences from {len(news)} read without pauses")
    check("listen: cut at dips, not the 15 s limit", segs and max(segs) <= callmod.ListenLive.MAX_SEGMENT_S + 0.5,
          f"longest piece {max(segs, default=0):.1f} s; worst delay for a first word {worst:.1f} s")
    words = " ".join(e.translated for e in got).lower().split()
    check("listen: no word cut in two", not any(a == b for a, b in zip(words, words[1:])),
          "no word repeated across a cut")
    check("listen: nothing spoken", not spoken and len(live.ears.voices) + len(live.send.voices) == played_before,
          f"{len(spoken)} sounds played")

    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
