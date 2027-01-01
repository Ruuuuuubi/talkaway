"""Runs a newer speech model (stt_fast.py) in its own small process.

Why: ONNX Runtime does not let other Python code run while it opens a model. The full Cohere model takes
about 15 s to open, and the page and the microphone would stand still for that long (measured 2026-12-27).
In its own process it loads beside Whisper, which does the work until this one is ready. It also means that
a crash cannot take the app along, and that leaving the graphics card is always safe (see engine.py).

The two sides talk over stdin and stdout, on this computer only. No network port is opened.
  app -> worker:  one JSON line {"language", "samples"}, then that many float32 samples. Without a language the
                  question is which language it is (TinyASR only)
  worker -> app:  one JSON line: {"ready": seconds} once, then {"text", "seconds"}, {"languages"} or {"error"} per request
When the app is gone, stdin closes and the worker ends.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import childproc, stt_fast
from .stt import Transcript, _as_input


class WorkerSTT:
    """The app's side. Looks like any other speech model, and is usable once `ready` is True."""

    LOAD_LIMIT = 300.0  # seconds; a slow disk or an old laptop
    ANSWER_LIMIT = 60.0

    def __init__(self, repo: str, get_dir: Callable[[], Path], gpu: bool = False,
                 on_done: Callable[["WorkerSTT"], None] | None = None, languages=()):
        """`get_dir` returns the model's folder and may download it first (on this object's own thread).
        `languages`: for TinyASR, the ones whose packs are needed."""
        self.repo = repo
        self.languages = frozenset(languages) or stt_fast.LANGUAGES[repo]
        self._open = ",".join(sorted(languages))
        self.device = "GPU" if gpu else "CPU"
        self.ready = False
        self.error = ""
        self.closed = False
        self.load_seconds = 0.0
        self._proc: subprocess.Popen | None = None
        self._answers: queue.Queue = queue.Queue()
        self._lock = threading.Lock()  # one sentence at a time
        self._done = threading.Event()
        threading.Thread(target=self._start, args=(get_dir, on_done), name="stt-worker", daemon=True).start()

    def _start(self, get_dir, on_done) -> None:
        t0 = time.perf_counter()
        try:
            folder = get_dir()
            if self.closed:
                return
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "translator.stt_worker", self.repo, str(folder), self.device, self._open],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=childproc.NO_WINDOW)
            childproc.tie(self._proc)
            if self.closed:  # closed while it was being started
                self._kill()
                return
            threading.Thread(target=self._read, name="stt-worker-read", daemon=True).start()
            first = self._answer(self.LOAD_LIMIT)
            self.device = first.get("device", self.device)
            self.load_seconds = time.perf_counter() - t0
            self.ready = not self.closed
        except Exception as e:  # noqa: BLE001 - no internet, not enough memory, a broken file
            self.error = (str(e).strip().splitlines() or [type(e).__name__])[-1][:200]
            self._kill()
        finally:
            self._done.set()
            if on_done and not self.closed:
                on_done(self)

    def _read(self) -> None:
        for line in self._proc.stdout:
            try:
                self._answers.put(json.loads(line))
            except ValueError:
                continue
        self._answers.put(None)  # the process ended

    def _answer(self, limit: float) -> dict:
        try:
            a = self._answers.get(timeout=limit)
        except queue.Empty:
            raise RuntimeError("the speech model did not answer in time") from None
        if a is None:
            raise RuntimeError("the speech model stopped")
        if "error" in a:
            raise RuntimeError(a["error"])
        return a

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until it is ready or has failed. True if it is ready."""
        self._done.wait(timeout)
        return self.ready

    def transcribe(self, audio: np.ndarray, language: str) -> Transcript:
        if language not in self.languages:
            raise ValueError(f"This speech model does not support language {language!r}")
        r = self._ask(audio, language)
        return Transcript(text=r["text"], language=language, device=self.device, seconds=r["seconds"], detected=False)

    def probabilities(self, audio: np.ndarray) -> dict[str, float]:
        """TinyASR only: how likely each language is."""
        return self._ask(audio, None)["languages"]

    def _ask(self, audio: np.ndarray, language: str | None) -> dict:
        a = np.asarray(_as_input(audio), dtype="<f4")
        with self._lock:
            if not self.ready:
                raise RuntimeError(self.error or "the speech model is not ready")
            try:
                head = json.dumps({"language": language, "samples": len(a)}) + "\n"
                self._proc.stdin.write(head.encode() + a.tobytes())
                self._proc.stdin.flush()
                return self._answer(self.ANSWER_LIMIT)
            except Exception as e:
                # A late answer would be taken for the next sentence, so this process is finished.
                self.error = str(e) or type(e).__name__
                self.close()
                raise

    def close(self) -> None:
        self.closed, self.ready = True, False
        self._kill()

    def _kill(self) -> None:
        p = self._proc
        if p and p.poll() is None:
            p.kill()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                pass


def main() -> None:
    """The worker's side."""
    out = os.fdopen(os.dup(1), "wb", buffering=0)  # libraries that print must not disturb the answers
    os.dup2(2, 1)
    source = sys.stdin.buffer

    def say(**msg) -> None:
        out.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))

    repo, folder, device, wanted = sys.argv[1:5]
    try:
        t0 = time.perf_counter()
        stt = stt_fast.load(repo, Path(folder), gpu=device == "GPU")
        stt.warm_up()
        if wanted:
            stt.open(wanted.split(","))
        say(ready=round(time.perf_counter() - t0, 1), device=stt.device)
    except Exception as e:  # noqa: BLE001 - shown in the app
        say(error=(str(e).strip().splitlines() or [type(e).__name__])[-1][:200])
        return
    while line := source.readline():
        ask = json.loads(line)
        audio = np.frombuffer(source.read(4 * ask["samples"]), dtype="<f4")
        try:
            if not ask["language"]:
                say(languages=stt.probabilities(audio))
                continue
            r = stt.transcribe(audio, ask["language"])
            say(text=r.text, seconds=r.seconds)
        except Exception as e:  # noqa: BLE001 - the app then uses Whisper for this sentence
            say(error=(str(e).strip().splitlines() or [type(e).__name__])[-1][:200])


if __name__ == "__main__":
    main()
