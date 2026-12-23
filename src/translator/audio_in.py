"""Microphone capture (16 kHz mono float32 blocks), in the background.

Linux: PipeWire's pw-cat, if it is new enough. Everywhere else: PortAudio
through the sounddevice package. Both deliver the same 512-sample blocks to `on_audio`.
"""
from __future__ import annotations

import functools
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable

import numpy as np

SAMPLE_RATE = 16_000
BLOCK = 512  # samples per callback = 32 ms


@functools.lru_cache(maxsize=1)
def use_pipewire() -> bool:
    """True if this Linux computer has a pw-cat that knows --raw. The one in Ubuntu 24.04 (PipeWire
    1.0.5) does not: it stopped at once and the app heard nothing (found 2026-12-23)."""
    exe = shutil.which("pw-cat") if sys.platform.startswith("linux") else None
    if not exe:
        return False
    try:
        r = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=5)
    except (subprocess.SubprocessError, OSError):
        return False
    return "--raw" in r.stdout + r.stderr


class MicCapture:
    def __init__(self, on_audio: Callable[[np.ndarray], None], target: str | None = None):
        """`on_audio` gets float32 blocks in [-1, 1]. `target` = PipeWire source node, None = default mic."""
        self.on_audio = on_audio
        self.target = target
        self._impl = _PipeWireMic(on_audio, target) if use_pipewire() else _PortAudioMic(on_audio)

    @property
    def running(self) -> bool:
        return self._impl.running

    def start(self) -> None:
        self._impl.start()

    def stop(self) -> None:
        self._impl.stop()


class _PipeWireMic:
    def __init__(self, on_audio, target):
        self.on_audio = on_audio
        self.target = target
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> None:
        if self.running:
            return
        cmd = ["pw-cat", "--record", "--raw", f"--rate={SAMPLE_RATE}", "--channels=1", "--format=s16",
               "--latency=32ms"]
        if self.target:
            cmd.append(f"--target={self.target}")
        cmd.append("-")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        if self._thread is None:  # the first time: a recorder that stops at once must not pass for silence
            time.sleep(0.2)
            if proc.poll() is not None:
                raise RuntimeError(f"pw-cat stopped at once (exit code {proc.returncode})")
        stop = threading.Event()
        self._proc, self._stop = proc, stop
        # Each recording gets its own reader thread bound to its own process, so a restart
        # (the mic is switched off while the app speaks) never mixes old and new audio.
        self._thread = threading.Thread(target=self._run, args=(proc, stop), name="mic", daemon=True)
        self._thread.start()

    def _run(self, proc: subprocess.Popen, stop: threading.Event) -> None:
        assert proc.stdout
        nbytes = BLOCK * 2
        while not stop.is_set():
            data = proc.stdout.read(nbytes)
            if not data:
                break
            if stop.is_set():
                break
            self.on_audio(np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0)

    def stop(self) -> None:
        self._stop.set()
        proc, self._proc = self._proc, None
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()


class _PortAudioMic:
    """Default input device through PortAudio. Opens at 16 kHz if the device allows it, else at
    the device's own rate and resamples, then cuts the stream into 512-sample blocks."""

    def __init__(self, on_audio):
        self.on_audio = on_audio
        self._stream = None
        self._lock = threading.Lock()
        self._buf = np.zeros(0, dtype=np.float32)
        self._rate = SAMPLE_RATE

    @property
    def running(self) -> bool:
        return self._stream is not None and self._stream.active

    def start(self) -> None:
        import sounddevice as sd

        with self._lock:
            if self.running:
                return
            self._buf = np.zeros(0, dtype=np.float32)
            stream = None
            try:
                stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                        blocksize=BLOCK, callback=self._callback)
                self._rate = SAMPLE_RATE
            except Exception:  # noqa: BLE001 - device does not take 16 kHz: use its own rate
                rate = int(sd.query_devices(kind="input")["default_samplerate"])
                stream = sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                        blocksize=int(BLOCK * rate / SAMPLE_RATE), callback=self._callback)
                self._rate = rate
            stream.start()
            self._stream = stream

    def _callback(self, indata, frames, time_info, status) -> None:
        x = indata[:, 0].astype(np.float32, copy=True)
        if self._rate != SAMPLE_RATE:
            from .stt import resample

            x = resample(x, self._rate)
        self._buf = np.concatenate([self._buf, x])
        while len(self._buf) >= BLOCK:
            block, self._buf = self._buf[:BLOCK], self._buf[BLOCK:]
            self.on_audio(block)

    def stop(self) -> None:
        with self._lock:
            stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()  # drop what is buffered, do not wait for it
            finally:
                stream.close()
