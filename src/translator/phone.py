"""Phone mode: the phone's microphone and speaker, over a WebSocket (through Tailscale).

The phone page sends 16 kHz mono int16 audio as binary messages and plays the translated
speech it receives. On the laptop side, PhoneLink stands in for both the microphone
(MicCapture: start/stop) and the speaker (player(audio, rate) -> process-like object), so the
live loop, half-duplex timing and Stop all work unchanged.
"""
from __future__ import annotations

import base64
import io
import itertools
import threading
from typing import Callable

import numpy as np

_ids = itertools.count(1)


class PhonePlayback:
    """Looks like a pw-cat process to the live loop: wait(), poll(), kill()."""

    def __init__(self, link: "PhoneLink", play_id: int, seconds: float):
        self._link = link
        self.id = play_id
        self.done = threading.Event()
        # If the phone never confirms (screen locked, connection lost), give up after this.
        self._timeout = seconds + 5.0

    def wait(self) -> int:
        self.done.wait(self._timeout)
        self.done.set()
        return 0

    def poll(self):
        return 0 if self.done.is_set() else None

    def kill(self) -> None:
        if not self.done.is_set():
            self._link.send({"type": "stop", "id": self.id})
        self.done.set()


class PhoneLink:
    def __init__(self, send: Callable[[dict], None], on_audio: Callable[[np.ndarray], None]):
        self.send = send  # thread-safe: queues a JSON message for the phone
        self.on_audio = on_audio
        self._on = False
        self._playing: dict[int, PhonePlayback] = {}
        self._carry = np.zeros(0, dtype=np.float32)

    # -- microphone side (same interface as MicCapture) --------------------------------------
    @property
    def running(self) -> bool:
        return self._on

    def start(self) -> None:
        self._on = True
        self.send({"type": "mic", "on": True})

    def stop(self) -> None:
        self._on = False
        self.send({"type": "mic", "on": False})

    def feed(self, pcm16: bytes) -> None:
        """Audio from the phone: 16 kHz mono int16. Dropped while the mic is off (half-duplex)."""
        if not self._on or not pcm16:
            return
        if len(pcm16) % 2:
            pcm16 = pcm16[:-1]
        self.on_audio(np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0)

    # -- speaker side (same interface as audio_out.play) -------------------------------------
    def play(self, audio: np.ndarray, rate: int, *_, **__) -> PhonePlayback:
        import soundfile as sf

        buf = io.BytesIO()
        sf.write(buf, np.asarray(audio, dtype=np.int16), rate, format="WAV", subtype="PCM_16")
        pb = PhonePlayback(self, next(_ids), len(audio) / rate)
        self._playing[pb.id] = pb
        self.send({"type": "play", "id": pb.id, "wav": base64.b64encode(buf.getvalue()).decode("ascii")})
        return pb

    def played(self, play_id: int) -> None:
        pb = self._playing.pop(play_id, None)
        if pb:
            pb.done.set()

    def close(self) -> None:
        self._on = False
        for pb in self._playing.values():
            pb.done.set()
        self._playing.clear()
