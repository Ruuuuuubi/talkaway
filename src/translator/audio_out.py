"""Play int16 mono audio on the speakers (no temp files).

Linux: PipeWire's pw-cat, if it is new enough. Everywhere else: PortAudio through sounddevice.
Both return an object with wait(), poll() and kill(), like a subprocess, so the live loop can
block on playback and the panic button can cut it off.
"""
from __future__ import annotations

import subprocess
import threading

import numpy as np

from .audio_in import use_pipewire


def play(audio: np.ndarray, rate: int, target: str | None = None, volume: float = 1.0):
    """Start playback and return a process-like object; .wait() blocks, .kill() stops (panic mute).

    `target` is a PipeWire node name (e.g. "translator_virtmic"), None = default output.
    """
    if not use_pipewire():
        return PortAudioPlayback(audio, rate, volume)
    cmd = ["pw-cat", "--playback", "--raw", f"--rate={rate}", "--channels=1", "--format=s16",
           f"--volume={volume:.3f}"]
    if target:
        cmd.append(f"--target={target}")
    cmd.append("-")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin
    try:
        proc.stdin.write(np.asarray(audio, dtype=np.int16).tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    return proc


class PortAudioPlayback:
    """One sound on the default output device. Its own stream, so a kill() stops only this sound."""

    def __init__(self, audio: np.ndarray, rate: int, volume: float = 1.0):
        import sounddevice as sd

        data = np.asarray(audio, dtype=np.float32).reshape(-1) / 32768.0 * float(volume)
        self._data = np.clip(data, -1.0, 1.0)
        self._pos = 0
        self._done = threading.Event()
        self._stream = sd.OutputStream(samplerate=rate, channels=1, dtype="float32",
                                       callback=self._callback, finished_callback=self._done.set)
        self._stream.start()

    def _callback(self, outdata, frames, time_info, status) -> None:
        import sounddevice as sd

        chunk = self._data[self._pos:self._pos + frames]
        outdata[:len(chunk), 0] = chunk
        outdata[len(chunk):, 0] = 0.0
        self._pos += len(chunk)
        if len(chunk) < frames:
            raise sd.CallbackStop  # plays the last partial block, then finishes

    def wait(self, timeout: float | None = None) -> int:
        self._done.wait(timeout)
        self._close()
        return 0

    def poll(self):
        return 0 if self._done.is_set() else None

    def kill(self) -> None:
        try:
            self._stream.abort()
        except Exception:  # noqa: BLE001 - already closed
            pass
        self._done.set()
        self._close()

    terminate = kill

    def _close(self) -> None:
        try:
            self._stream.close()
        except Exception:  # noqa: BLE001
            pass
