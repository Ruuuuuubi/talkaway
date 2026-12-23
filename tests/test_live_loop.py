"""End-to-end Local Live Mode test without a microphone or speakers.

A fake microphone streams a scripted conversation in real time. A fake player "plays" Piper's
output for its real duration and feeds it back into the microphone (worst-case echo), so the
test also proves half-duplex: the app must never transcribe its own voice.

Run: uv run python tests/test_live_loop.py
"""
from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

from translator import npu_env

npu_env.ensure()

from translator.config import AppConfig  # noqa: E402
from translator.engine import Engine  # noqa: E402
from translator.live import LocalLive  # noqa: E402
from translator.stt import resample  # noqa: E402
from translator.transcript import Transcript  # noqa: E402

RATE = 16_000
SLOW = bool(os.environ.get("TALKAWAY_TEST_SLOW"))  # a small test computer: longer pauses, no speed limit
GAP = 25.0 if SLOW else 9.0
echo: list[np.ndarray] = []
echo_lock = threading.Lock()
played: list[float] = []


class FakeProc:
    def __init__(self, audio, rate):
        self.dur = len(audio) / rate
        self.t0 = time.monotonic()
        self.killed = False
        with echo_lock:  # the room: speaker output goes straight back into the mic
            echo.append(resample(audio.astype(np.float32) / 32768.0, rate))
        played.append(self.dur)

    def poll(self):
        # Worst case: the player returns immediately, long before the sound ends.
        return 0

    def wait(self):
        while self.poll() is None:
            time.sleep(0.01)
        return 0

    def kill(self):
        self.killed = True


class FakeMic:
    """Streams the script in real time. stop() switches it off: audio in that time is lost,
    exactly like a real microphone that is off. The echo still plays into the room."""

    def __init__(self, on_audio):
        self.on_audio = on_audio
        self.script: list[np.ndarray] = []
        self._t: threading.Thread | None = None
        self.off = False

    def start(self):
        self.off = False
        if self._t is None:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()

    def stop(self):
        self.off = True

    def _run(self):
        stream = np.concatenate(self.script)
        pos, block = 0, 512
        rng = np.random.default_rng(1)
        pending_echo = np.zeros(0, np.float32)
        t0 = time.monotonic()
        while pos < len(stream):
            with echo_lock:
                while echo:
                    pending_echo = np.concatenate([pending_echo, echo.pop(0)])
            b = stream[pos:pos + block].copy()
            if len(pending_echo):
                n = min(len(b), len(pending_echo))
                b[:n] += pending_echo[:n] * 0.8
                pending_echo = pending_echo[n:]
            b += rng.normal(0, 0.002, len(b)).astype(np.float32)
            if not self.off:
                self.on_audio(b)
            pos += block
            # Exact time, like a real microphone: a plain sleep runs slower than real time, and the
            # echo would then last longer than the sound.
            time.sleep(max(0.0, t0 + pos / RATE - time.monotonic()))


def main() -> int:
    cfg = AppConfig(user_language="en", target_language=None, voice_gender="female")
    eng = Engine(cfg)
    print(f"engine on {eng.stt.device} ({eng.report.whisper_model})")
    events: list[tuple[str, dict]] = []
    live = LocalLive(eng, Transcript(), lambda k, p: events.append((k, p)), mic_factory=FakeMic,
                     player=lambda a, r: FakeProc(a, r))

    def speech(lang, text, gender="male"):
        c = eng.voices.catalog.choose(lang, gender)
        a, r, _ = eng.voices.synthesize(text, c)
        return resample(a.astype(np.float32) / 32768.0, r)

    sil = lambda s: np.zeros(int(RATE * s), np.float32)  # noqa: E731
    # Long gaps leave room for processing + playback, as people do in a real conversation.
    live.mic.script = [sil(0.8), speech("fr", "Bonjour, pouvez-vous m'aider à trouver la gare?"), sil(GAP),
                       speech("en", "Yes, the train station is behind the museum.", "female"), sil(GAP)]
    live.start()
    live.mic._t.join()
    time.sleep(1.0)
    live.say("One moment please.")
    t = time.monotonic()
    while (live.state != "listening" or not live._jobs.empty()) and time.monotonic() - t < 20:
        time.sleep(0.1)
    # Panic: queue a typed message and cancel it at once.
    n_before = len(live.transcript.entries())
    live.say("This should never be spoken.")
    live.start()
    live.panic()
    stopped_listening = not live.listening and live.state == "idle"
    time.sleep(3)
    live.stop()

    entries = live.transcript.entries()
    fails = 0

    def check(name, ok, detail):
        nonlocal fails
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    for e in entries:
        print(f"  #{e.id} {e.direction:8} {e.src}->{e.tgt} {e.seconds:.2f}s  {e.original!r} -> {e.translated!r}")
    dirs = [(e.direction, e.src, e.tgt) for e in entries]
    check("incoming French", ("incoming", "fr", "en") in dirs, "other person's French translated to English")
    check("auto target", eng.auto_target == "fr", f"auto target = {eng.auto_target}")
    check("outgoing English", ("outgoing", "en", "fr") in dirs, "user's English translated to French")
    check("typed", ("typed", "en", "fr") in dirs, "typed text spoken in French")
    check("no echo", len([e for e in entries if e.direction != "typed"]) == 2,
          f"{len(entries)} entries; played {len(played)} clips, all fed back into the mic")
    check("panic", len(entries) == n_before, "cancelled message never reached the transcript")
    check("stop turns mic off", stopped_listening, "Stop now ends listening, not only the speech")
    # Redo: re-translate the user's English sentence as the other language (French).
    out_entry = next(e for e in entries if e.direction == "outgoing")
    n_redo = len(played)
    forced = live.redo(out_entry.id)
    t2 = time.monotonic()
    while len(live.transcript.entries()) == len(entries) and time.monotonic() - t2 < 20:
        time.sleep(0.1)
    new = live.transcript.entries()[-1]
    check("redo as other language", forced == "fr" and new.direction == "incoming" and new.src == "fr",
          f"redo as {forced}: {new.direction} {new.src}->{new.tgt}")
    # The page shows a sentence in steps: the words heard, the translation, then the voice.
    kinds = [k for k, _ in events if k in ("heard", "translated", "entry", "speaking")]
    check("shown in steps", kinds[:4] == ["heard", "translated", "entry", "speaking"], f"first sentence: {kinds[:4]}")
    first = next(p for k, p in events if k == "heard")
    check("words heard name both languages", (first["src"], first["tgt"], first["direction"]) == ("fr", "en", "incoming"),
          f"{first['src_name']} -> {first['tgt_name']}: {first['text']!r}")
    louds = [p["loud"] for k, p in events if k == "level"]
    check("speech line follows the voice", louds and max(louds) > 0.5 and min(louds) < 0.2,
          f"{len(louds)} levels, {min(louds)} to {max(louds)}")
    env = next(p for k, p in events if k == "speaking")
    check("outline of the spoken translation", max(env["env"]) == 1.0 and abs(len(env["env"]) / 20 - env["seconds"]) < 0.1,
          f"{len(env['env'])} values for {env['seconds']} s")
    # The line is shown before its voice plays: wait for that voice, or it counts as "say it again" below.
    while (len(played) == n_redo or live.state != "idle") and time.monotonic() - t2 < 20:
        time.sleep(0.1)
    # Say it again: the same translation is played once more, without a new transcript line.
    n_entries, n_played = len(live.transcript.entries()), len(played)
    live.say_again(out_entry.id)
    t3 = time.monotonic()
    while (len(played) == n_played or live.state != "idle") and time.monotonic() - t3 < 20:
        time.sleep(0.1)
    check("say it again", len(played) == n_played + 1 and len(live.transcript.entries()) == n_entries,
          f"{len(played) - n_played} sound played, {len(live.transcript.entries()) - n_entries} new lines")
    lat = [e.seconds for e in entries if e.direction in ("incoming", "outgoing")]
    check("latency", lat and (SLOW or max(lat) < 4.0), f"speech end -> audio ready: {lat} s")
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
