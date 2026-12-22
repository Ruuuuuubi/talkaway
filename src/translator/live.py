"""Local Live Mode: microphone -> VAD -> Whisper -> NLLB -> Piper -> speakers.

Half-duplex: while Piper plays (and for a short tail after), microphone audio is dropped and
the segmenter is reset, so the app never translates its own voice.
One worker thread does all inference, so utterances and typed messages are handled in order.
"""
from __future__ import annotations

import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import languages
from .audio_in import MicCapture
from .audio_out import play
from .engine import Engine, SpeechResult
from .transcript import Transcript
from .vad import Segmenter, SegmenterConfig, SileroVAD

PLAYBACK_TAIL_S = 0.6  # mic stays off this long after the sound ends (room echo, EasyEffects delay)
RING_SECONDS = 10.0  # Phase 4: the last 10 s heard, kept in memory only, for "Again: last 10 s"


class RingBuffer:
    """The last few seconds of 16 kHz audio, in memory only (never written to disk)."""

    def __init__(self, seconds: float = RING_SECONDS, rate: int = 16_000):
        self._n = int(seconds * rate)
        self._buf = np.zeros(self._n, dtype=np.float32)
        self._filled = 0
        self._lock = threading.Lock()

    def append(self, block: np.ndarray) -> None:
        block = np.asarray(block, dtype=np.float32).reshape(-1)[-self._n:]
        if len(block) == 0:
            return
        with self._lock:
            k = len(block)
            self._buf = np.roll(self._buf, -k)
            self._buf[-k:] = block
            self._filled = min(self._n, self._filled + k)

    def get(self) -> np.ndarray:
        with self._lock:
            return self._buf[-self._filled:].copy() if self._filled else np.zeros(0, dtype=np.float32)

    def clear(self) -> None:
        with self._lock:
            self._filled = 0

    def copy_from(self, other: "RingBuffer") -> None:
        self.clear()
        self.append(other.get())


def split_speech(audio: np.ndarray, threshold: float) -> list[np.ndarray]:
    """Cut recorded audio into sentences with a fresh VAD (used for the last 10 s)."""
    if len(audio) == 0:
        return []
    seg = Segmenter(SileroVAD(), SegmenterConfig(threshold=threshold))
    out = seg.feed(audio)
    out += seg.feed(np.zeros(16_000, dtype=np.float32))  # one second of silence ends the last one
    return out


def loudness(block: np.ndarray) -> float:
    """How loud a block is, 0 to 1, for the speech line on the page (-55 dB = 0, -15 dB = 1)."""
    rms = float(np.sqrt(np.mean(np.square(np.asarray(block, dtype=np.float32))))) if len(block) else 0.0
    return min(1.0, max(0.0, (20 * np.log10(max(rms, 1e-6)) + 55) / 40))


def envelope(audio: np.ndarray, rate: int, fps: int = 20) -> list[float]:
    """The loudness of a spoken translation, `fps` values a second, 0 to 1 relative to its peak."""
    x = np.abs(np.asarray(audio, dtype=np.float32).reshape(-1))
    step = max(1, rate // fps)
    x = x[:len(x) // step * step].reshape(-1, step)
    if not len(x):
        return []
    e = np.sqrt((x ** 2).mean(axis=1))
    return [round(float(v), 2) for v in e / max(float(e.max()), 1e-6)]


@dataclass
class _Job:
    kind: str  # "speech" | "typed" | "redo" | "again"
    audio: np.ndarray | None = None
    text: str = ""
    force: str | None = None  # redo: the language the user says it was; again: the voice's language
    t_end: float = 0.0  # when the speech ended (for latency)


class LocalLive:
    mode = "local"
    who = "any"  # whose voice the speech line shows: "me", "them", or "any" (one shared microphone)

    def __init__(self, engine: Engine, transcript: Transcript, emit: Callable[[str, dict], None],
                 mic_factory: Callable[..., MicCapture] = MicCapture,
                 player: Callable[..., subprocess.Popen] = play):
        self.engine = engine
        self.transcript = transcript
        self.emit = emit  # (event_type, payload) -> pushed to the web UI
        self._player = player
        self.segmenter = Segmenter(SileroVAD(), SegmenterConfig(threshold=engine.config.vad_threshold))
        self.mic = mic_factory(self._on_audio)
        self._jobs: queue.Queue[_Job] = queue.Queue()
        self._playing: subprocess.Popen | None = None
        self._mic_closed_until = 0.0
        self._listening = False
        self._lock = threading.Lock()
        self._generation = 0  # bumped by panic(): results of older jobs are dropped
        self._audio_by_entry: dict[int, np.ndarray] = {}  # last utterances, for "Redo as ..."
        self.ring = RingBuffer()  # what the microphone heard while listening
        self._worker = threading.Thread(target=self._work, name="live-worker", daemon=True)
        self._worker.start()
        self.state = "idle"

    # -- state ----------------------------------------------------------------------------
    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            self.emit("state", {"state": state})

    @property
    def listening(self) -> bool:
        return self._listening

    def start(self) -> None:
        self.segmenter.cfg.threshold = self.engine.config.vad_threshold
        self.segmenter.reset()
        self._listening = True
        self.mic.start()
        self._set_state("listening")

    def stop(self) -> None:
        self._listening = False
        self.mic.stop()
        self.segmenter.reset()
        self._set_state("idle")

    # -- phone mode ---------------------------------------------------------------------------
    def use_phone(self, link) -> None:
        """Switch microphone and speaker to the phone. The laptop microphone is closed."""
        was = self._listening
        self.mic.stop()
        if not hasattr(self, "_laptop"):
            self._laptop = (self.mic, self._player)
        self.mic, self._player = link, link.play
        self.segmenter.reset()
        if was:
            self.mic.start()
        self.emit("phone", {"connected": True})

    def use_laptop(self) -> None:
        """Phone gone: back to the laptop devices, and stop listening (a laptop in a bag must not
        start translating whatever it hears)."""
        if not hasattr(self, "_laptop"):
            return
        self.stop()
        self.mic, self._player = self._laptop
        del self._laptop
        self.emit("phone", {"connected": False})

    @property
    def phone_connected(self) -> bool:
        return hasattr(self, "_laptop")

    def panic(self) -> None:
        """Hard mute: stop playback, drop queued work, forget partial speech, stop listening."""
        self._listening = False  # first, so no new speech is queued while we clear
        self.mic.stop()
        with self._lock:
            self._generation += 1
            if self._playing and self._playing.poll() is None:
                self._playing.kill()
            self._playing = None
        while not self._jobs.empty():
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break
        self.segmenter.reset()
        self.emit("panic", {"listening": False})
        self._set_state("idle")

    def say(self, text: str) -> None:
        """Type-to-Speak."""
        if text.strip():
            self._jobs.put(_Job("typed", text=text.strip(), t_end=time.perf_counter()))

    KEEP_RECORDINGS = 30

    def _save_recording(self, entry, audio: np.ndarray, res) -> None:
        """Save what was heard and what the app decided, so wrong decisions can be diagnosed."""
        try:
            import json

            import soundfile as sf

            from . import paths

            d = paths.RECORDINGS_DIR
            d.mkdir(parents=True, exist_ok=True)
            stem = time.strftime("%Y%m%d-%H%M%S") + f"-{entry.id:03d}"
            sf.write(d / f"{stem}.wav", audio, 16_000, subtype="PCM_16")
            info = {"direction": res.direction, "src": entry.src, "tgt": entry.tgt, "original": entry.original,
                    "translated": entry.translated, "warnings": res.warnings,
                    "model": self.engine.report.whisper_model, "decision": getattr(res, "debug", {})}
            (d / f"{stem}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
            wavs = sorted(d.glob("*.wav"))
            for old in wavs[:-self.KEEP_RECORDINGS]:
                old.unlink(missing_ok=True)
                old.with_suffix(".json").unlink(missing_ok=True)
        except Exception:  # noqa: BLE001 - troubleshooting must never break translation
            pass

    def redo(self, entry_id: int) -> str:
        """Re-translate an utterance as the other language of the pair. Returns that language."""
        audio = self._audio_by_entry.get(entry_id)
        entry = next((e for e in self.transcript.entries() if e.id == entry_id), None)
        if audio is None or entry is None:
            raise KeyError("That sentence is too old to redo.")
        user, other = self.engine.config.user_language, self.engine.target
        if not other:
            raise KeyError("Choose a target language first.")
        force = other if languages.same(entry.src, user) else user
        self._jobs.put(_Job("redo", audio=audio, force=force, t_end=time.perf_counter()))
        return force

    def say_again(self, entry_id: int) -> None:
        """Speak a translation from the transcript once more."""
        entry = next((e for e in self.transcript.entries() if e.id == entry_id), None)
        if entry is None or not entry.translated:
            raise KeyError("That sentence is no longer in the transcript.")
        self._jobs.put(_Job("again", text=entry.translated, force=entry.tgt, t_end=time.perf_counter()))

    def _route_to(self, lang: str) -> None:
        """Who a sentence in this language is for. One speaker here, so nothing to choose."""

    def replay_source(self) -> RingBuffer:
        """The buffer "Again: last 10 s" translates: the microphone here, the other person in a call."""
        return self.ring

    def replay(self) -> int:
        """Phase 4: translate the last 10 seconds again with the current settings (for example
        after switching the language mid-conversation). Returns the number of sentences queued."""
        segs = split_speech(self.replay_source().get(), self.engine.config.vad_threshold)
        for seg in segs:
            self._jobs.put(_Job("speech", audio=seg, t_end=time.perf_counter(), force=self._replay_force()))
        return len(segs)

    def _replay_force(self) -> str | None:
        return None  # face to face: detect the language as usual

    def _speech(self, job: _Job):
        return self.engine.local(job.audio, force=job.force)

    def play_audio(self, audio: np.ndarray, rate: int) -> None:
        self._play(audio, rate, self._generation)

    # -- capture --------------------------------------------------------------------------
    def _mic_open(self) -> bool:
        with self._lock:
            playing = self._playing is not None and self._playing.poll() is None
        return not playing and time.monotonic() >= self._mic_closed_until

    def _on_audio(self, block: np.ndarray) -> None:
        if not self._listening:
            return
        if not self._mic_open():
            self.ring.append(np.zeros(len(block), dtype=np.float32))  # keeps the timeline, not our own voice
            if self.segmenter.in_speech:
                self.segmenter.reset()
            return
        self.ring.append(block)
        for seg in self.segmenter.feed(block):
            self._jobs.put(_Job("speech", audio=seg, t_end=time.perf_counter()))
        self._emit_level(self.segmenter, block, self.who)

    _quiet_blocks = 0

    def _emit_level(self, segmenter: Segmenter, block: np.ndarray, who: str) -> None:
        """Drives the speech line on the page: every block during speech (31 a second), every
        third one otherwise, so room noise is visible too and a dead microphone is obvious."""
        if not segmenter.in_speech:
            self._quiet_blocks += 1
            if self._quiet_blocks % 3:
                return
        self.emit("level", {"prob": round(float(segmenter.last_prob), 2), "loud": round(loudness(block), 2),
                            "who": who})

    # -- inference + playback -------------------------------------------------------------
    def _on_stage(self, gen: int, stage: str, info: dict) -> None:
        """The words heard, then the translation, shown before the voice is ready."""
        if gen != self._generation:
            return
        if stage == "heard":
            info = {**info, "src_name": languages.name(info["src"]), "tgt_name": languages.name(info["tgt"])}
        self.emit(stage, info)

    def _again(self, job: _Job, gen: int) -> None:
        cfg = self.engine.config
        speed = cfg.incoming_speed if languages.same(job.force, cfg.user_language) else cfg.outgoing_speed
        audio, rate, _ = self.engine.speak(job.text, job.force, speed)
        self._route_to(job.force)
        if gen == self._generation:
            self._play(audio, rate, gen)

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            gen = self._generation
            self._set_state("processing")
            self.engine.on_stage = lambda stage, info, gen=gen: self._on_stage(gen, stage, info)
            try:
                if job.kind == "again":
                    self._again(job, gen)
                    self._set_state("listening" if self._listening else "idle")
                    continue
                if job.kind in ("speech", "redo"):
                    res = self._speech(job)
                else:
                    res = self.engine.type_to_speak(job.text, self.engine.target)
            except Exception as e:  # noqa: BLE001 - one bad utterance must not kill the loop
                self.emit("error", {"message": f"{type(e).__name__}: {e}"})
                self._set_state("listening" if self._listening else "idle")
                continue
            if gen != self._generation:
                continue  # panic pressed while this was running
            if job.kind in ("speech", "redo") and not (res.transcript and res.transcript.text.strip()):
                if res.warnings:
                    self.emit("ignored", {"message": res.warnings[0]})
                self._set_state("listening" if self._listening else "idle")
                continue
            entry = self._record(res, time.perf_counter() - job.t_end)
            if job.audio is not None:
                self._audio_by_entry[entry.id] = job.audio
                if self.engine.config.keep_recordings:
                    self._save_recording(entry, job.audio, res)
                for old_id in sorted(self._audio_by_entry)[:-30]:
                    del self._audio_by_entry[old_id]
            if res.audio is not None and len(res.audio):
                self._play(res.audio, res.sample_rate, gen)
            self._set_state("listening" if self._listening else "idle")

    def _record(self, res: SpeechResult, seconds: float) -> None:
        tl = res.translation
        original = res.transcript.text if res.transcript else res.source_text
        e = self.transcript.add(direction=res.direction, src=tl.src, tgt=tl.tgt, original=original,
                                translated=tl.text, warnings=res.warnings, seconds=round(seconds, 2))
        self.emit("entry", e.to_dict())
        if self.engine.auto_target and not self.engine.config.target_language:
            self.emit("auto_target", {"code": self.engine.auto_target})
        return e

    def _play(self, audio: np.ndarray, rate: int, gen: int) -> None:
        """Half-duplex playback: the microphone is switched OFF while the app speaks and comes
        back on only after the sound has ended plus a short echo tail. Switching it off (not just
        ignoring it) also throws away any recording that was buffered during playback."""
        self._set_state("speaking")
        self.emit("speaking", {"env": envelope(audio, rate), "seconds": round(len(audio) / rate, 2)})
        mic_was_on = self._listening
        if mic_was_on:
            self.mic.stop()
        self.segmenter.reset()
        start = time.monotonic()
        with self._lock:
            if gen != self._generation:
                self._resume_mic_later(mic_was_on)
                return
            self._playing = self._player(audio, rate)
            proc = self._playing
        proc.wait()
        with self._lock:
            if self._playing is proc:
                self._playing = None
        # If the player returned before the sound could have finished, wait for the real length.
        remaining = start + len(audio) / rate - time.monotonic()
        if remaining > 0 and gen == self._generation:
            time.sleep(remaining)
        self._mic_closed_until = time.monotonic() + PLAYBACK_TAIL_S
        self.segmenter.reset()
        self._resume_mic_later(mic_was_on)

    def _resume_mic_later(self, mic_was_on: bool) -> None:
        def resume():
            if mic_was_on and self._listening:
                self.segmenter.reset()
                self.mic.start()
        threading.Timer(PLAYBACK_TAIL_S, resume).start()
