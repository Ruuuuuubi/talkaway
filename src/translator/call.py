"""Call Mode (Phase 3): translate a call made in another app (Teams, Zoom, WhatsApp, a browser).

Wiring (the user sets it once under the Call choice on the Translate tab):
  - The call app's speaker -> a source the translator can record ("Their voice"): a virtual
    cable, or a loopback input of the sound card.
  - The call app's microphone <- a virtual microphone the translator plays into ("Send to the
    call"): for example the input side of a virtual cable.
  - The user wears headphones ("Your headphones").

Because each voice arrives on its own device, the direction is known: the microphone is always
the user's language and the other source is always the other language. No guessing.

Mixers (0 to 1, from the config):
  - incoming_original_volume: the other person's real voice in the headphones, under the
    translation. Off for a loopback source, which already plays in the headphones (and would loop).
  - outgoing_self_monitor_volume: the user hears their own translated sentence, quieter.
  - outgoing_native_passthrough: the user's real voice goes into the call under the translation.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from . import devices, languages
from .live import LocalLive, RingBuffer, _Job, envelope
from .vad import Segmenter, SileroVAD

SR = 16_000
BLOCK = 512


class DeviceCapture:
    """One input device as 16 kHz float32 blocks of 512 samples."""

    def __init__(self, name: str | None, on_audio):
        self.name = name
        self.on_audio = on_audio
        self._stream = None
        self._buf = np.zeros(0, dtype=np.float32)
        self._rate = SR

    @property
    def running(self) -> bool:
        return self._stream is not None and self._stream.active

    def start(self) -> None:
        import sounddevice as sd

        if self.running:
            return
        dev = devices.find(self.name, "input")
        info = sd.query_devices(dev, "input") if dev is not None else sd.query_devices(kind="input")
        self._rate = int(info["default_samplerate"])
        channels = min(2, int(info["max_input_channels"])) or 1
        self._buf = np.zeros(0, dtype=np.float32)
        self._stream = sd.InputStream(device=dev, samplerate=self._rate, channels=channels, dtype="float32",
                                      blocksize=int(BLOCK * self._rate / SR), callback=self._callback)
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        x = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
        x = devices.resample(np.asarray(x, dtype=np.float32), self._rate, SR)
        self._buf = np.concatenate([self._buf, x])
        while len(self._buf) >= BLOCK:
            block, self._buf = self._buf[:BLOCK], self._buf[BLOCK:]
            self.on_audio(block)

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
            finally:
                stream.close()


class Mixer:
    """One output device that stays open and adds sounds together: translated sentences and the
    live pass-through blocks are mixed in "now" and played as they come."""

    def __init__(self, name: str | None):
        self.name = name
        self._stream = None
        self._rate = 48_000
        self._buf = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._voice_until = 0.0  # when the last translated sentence ends (echo guard)

    def start(self) -> None:
        import sounddevice as sd

        if self._stream is not None:
            return
        dev = devices.find(self.name, "output")
        info = sd.query_devices(dev, "output") if dev is not None else sd.query_devices(kind="output")
        self._rate = int(info["default_samplerate"])
        self._channels = min(2, int(info["max_output_channels"])) or 1
        self._stream = sd.OutputStream(device=dev, samplerate=self._rate, channels=self._channels,
                                       dtype="float32", callback=self._callback, latency="low")
        self._stream.start()

    def _callback(self, outdata, frames, time_info, status) -> None:
        with self._lock:
            chunk = self._buf[:frames]
            self._buf = self._buf[frames:]
        out = np.zeros(frames, dtype=np.float32)
        out[:len(chunk)] = chunk
        outdata[:] = np.clip(out, -1.0, 1.0)[:, None]

    def _mix(self, x: np.ndarray) -> None:
        with self._lock:
            if len(x) > len(self._buf):
                x = x.copy()
                x[:len(self._buf)] += self._buf
                self._buf = x
            else:
                self._buf[:len(x)] += x

    def add_voice(self, audio_int16: np.ndarray, rate: int, gain: float = 1.0) -> float:
        """A translated sentence. Returns its length in seconds."""
        if gain <= 0 or self._stream is None:
            return 0.0
        x = devices.resample(np.asarray(audio_int16, dtype=np.float32) / 32768.0, rate, self._rate) * gain
        self._mix(x)
        secs = len(x) / self._rate
        self._voice_until = max(self._voice_until, time.monotonic()) + secs
        return secs

    def add_live(self, block16k: np.ndarray, gain: float) -> None:
        """A live pass-through block (a voice heard right now)."""
        if gain > 0 and self._stream is not None:
            self._mix(devices.resample(block16k, SR, self._rate) * gain)

    @property
    def voice_playing(self) -> bool:
        return time.monotonic() < self._voice_until

    def clear(self) -> None:
        with self._lock:
            self._buf = np.zeros(0, dtype=np.float32)
        self._voice_until = 0.0

    def stop(self) -> None:
        self.clear()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
            finally:
                stream.close()


class CallLive(LocalLive):
    """Same controls as LocalLive (start, stop, panic, say, redo, replay), with two inputs and
    two outputs. The transcript, the worker thread and the engine are shared with face-to-face mode."""

    mode = "call"

    def __init__(self, engine, transcript, emit):
        cfg = engine.config
        if not cfg.call_their_device or not cfg.call_send_device:
            raise ValueError('choose "Their voice" and "Send to the call" under Call first.')
        self._cfg = cfg
        super().__init__(engine, transcript, emit,
                         mic_factory=lambda on_audio: DeviceCapture(cfg.call_mic_device, on_audio))
        self.them = DeviceCapture(cfg.call_their_device, self._on_them)
        self.seg_them = Segmenter(SileroVAD(), self.segmenter.cfg)  # same settings object as the mic
        self.ring_them = RingBuffer()
        self.ears = Mixer(cfg.call_headphones_device)
        self.send = Mixer(cfg.call_send_device)
        self.loopback = devices.is_loopback(cfg.call_their_device)

    # -- start / stop -------------------------------------------------------------------------
    def start(self) -> None:
        self.segmenter.cfg.threshold = self.engine.config.vad_threshold
        self.segmenter.reset()
        self.seg_them.reset()
        try:
            self.ears.start()
            self.send.start()
            self.mic.start()
            self.them.start()
        except Exception:
            self.stop()
            raise
        self._listening = True
        self._set_state("listening")

    def stop(self) -> None:
        self._listening = False
        for part in (self.mic, self.them, self.ears, self.send):
            try:
                part.stop()
            except Exception:  # noqa: BLE001 - stop the rest anyway
                pass
        self.segmenter.reset()
        self.seg_them.reset()
        self._set_state("idle")

    def panic(self) -> None:
        self.ears.clear()
        self.send.clear()
        super().panic()
        self.stop()

    def use_phone(self, link) -> None:
        raise RuntimeError("Call Mode uses this computer's sound devices. Switch it off to use the phone.")

    # -- capture --------------------------------------------------------------------------------
    def _on_audio(self, block: np.ndarray) -> None:
        """The user's microphone. Real voice goes into the call quietly; sentences are translated."""
        if not self._listening:
            return
        self.send.add_live(block, self._cfg.outgoing_native_passthrough)
        # With headphones the microphone does not hear the translations; this guard covers a
        # user on loudspeakers, so a translation is never translated back.
        if self.ears.voice_playing:
            self.ring.append(np.zeros(len(block), dtype=np.float32))
            if self.segmenter.in_speech:
                self.segmenter.reset()
            return
        self.ring.append(block)
        for seg in self.segmenter.feed(block):
            self._jobs.put(_Job("speech", audio=seg, t_end=time.perf_counter(),
                                force=self.engine.config.user_language))
        self._emit_level(self.segmenter, block, "me")

    def _on_them(self, block: np.ndarray) -> None:
        """The other person (the call app's sound)."""
        if not self._listening:
            return
        if self.loopback and self.ears.voice_playing:
            # A loopback records our own headphone output too: skip it while we speak.
            self.ring_them.append(np.zeros(len(block), dtype=np.float32))
            if self.seg_them.in_speech:
                self.seg_them.reset()
            return
        if not self.loopback:
            self.ears.add_live(block, self._cfg.incoming_original_volume)
        self.ring_them.append(block)
        for seg in self.seg_them.feed(block):
            self._jobs.put(_Job("speech", audio=seg, t_end=time.perf_counter(), force=self._replay_force()))
        self._emit_level(self.seg_them, block, "them")

    # -- Phase 4: the other person's last 10 s ---------------------------------------------------
    def replay_source(self) -> RingBuffer:
        return self.ring_them

    def _replay_force(self) -> str | None:
        return self.engine.target  # None (not chosen yet) = detect it

    # -- output -----------------------------------------------------------------------------------
    def _play(self, audio: np.ndarray, rate: int, gen: int) -> None:
        """Route by direction (set in _work): own sentences into the call, theirs to the headphones."""
        if gen != self._generation:
            return
        self._set_state("speaking")
        self.emit("speaking", {"env": envelope(audio, rate), "seconds": round(len(audio) / rate, 2)})
        if getattr(self, "_route", "outgoing") == "outgoing":
            secs = self.send.add_voice(audio, rate, 1.0)
            self.ears.add_voice(audio, rate, self._cfg.outgoing_self_monitor_volume)
        else:
            secs = self.ears.add_voice(audio, rate, 1.0)
        # Keep the "Speaking" state while it plays; the mixers do not block.
        end = time.monotonic() + secs
        while time.monotonic() < end and gen == self._generation:
            time.sleep(0.05)

    def play_audio(self, audio: np.ndarray, rate: int) -> None:
        """Announcements go into the call (and quietly to the headphones)."""
        self._route = "outgoing"
        self.ears.start()
        self.send.start()
        self._play(audio, rate, self._generation)

    def _route_to(self, lang: str) -> None:
        self._route = "incoming" if languages.same(lang, self.engine.config.user_language) else "outgoing"

    def _record(self, res, seconds: float):
        # Typed sentences and quick phrases spoken in the other language are for the other person.
        typed_out = res.direction == "typed" and not languages.same(res.translation.tgt, self.engine.config.user_language)
        self._route = "outgoing" if res.direction == "outgoing" or typed_out else "incoming"
        return super()._record(res, seconds)


class ListenLive(LocalLive):
    """Listen mode: news, a video, a talk or a meeting you only listen to. One input (the
    microphone, or this computer's own sound through a loopback), translated into your language as
    text. Nothing is spoken, so the input never has to be switched off.

    Newsreaders hardly pause, so sentences are cut at a breath after 4 s (at the latest
    after 8 s) instead of waiting for a full pause; the text then follows a few seconds behind."""

    mode = "listen"
    who = "them"
    SOFT_CUT_S = 4.0
    MAX_SEGMENT_S = 8.0

    def __init__(self, engine, transcript, emit, **kw):
        cfg = engine.config
        super().__init__(engine, transcript, emit,
                         mic_factory=lambda on_audio: DeviceCapture(cfg.listen_device, on_audio), **kw)
        self.segmenter.cfg.soft_cut_s = self.SOFT_CUT_S
        self.segmenter.cfg.max_segment_s = self.MAX_SEGMENT_S
        self.segmenter.cfg.min_silence_s = 0.45

    def use_phone(self, link) -> None:
        raise RuntimeError("Listen mode uses this computer's sound. Switch it off to use the phone.")

    def _speech(self, job: _Job):
        if job.kind == "redo":  # "Redo as ..." still means: it was this language
            return self.engine.local(job.audio, force=job.force)
        return self.engine.listen(job.audio)
