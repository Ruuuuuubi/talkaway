"""Silero VAD (ONNX, MIT licence) and a sentence segmenter on top of it.

The model takes 512-sample chunks at 16 kHz (32 ms) plus 64 samples of context from the
previous chunk, and returns the probability that the chunk is speech.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import paths

SAMPLE_RATE = 16_000
CHUNK = 512  # samples per VAD step = 32 ms
CONTEXT = 64
VAD_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx"
VAD_PATH = paths.MODELS_DIR / "silero-vad" / "silero_vad.onnx"


def ensure_model(path: Path = VAD_PATH) -> Path:
    if not path.exists():
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(VAD_URL, tmp)
        tmp.rename(path)
    return path


class SileroVAD:
    def __init__(self, path: Path | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._s = ort.InferenceSession(str(path or ensure_model()), sess_options=opts,
                                       providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        """Speech probability for one 512-sample float32 chunk."""
        x = np.concatenate([self._context, chunk.reshape(1, CHUNK).astype(np.float32)], axis=1)
        out, self._state = self._s.run(None, {"input": x, "state": self._state,
                                              "sr": np.array(SAMPLE_RATE, dtype=np.int64)})
        self._context = x[:, -CONTEXT:]
        return float(out[0][0])


@dataclass
class SegmenterConfig:
    threshold: float = 0.5  # speech starts above this probability
    min_speech_s: float = 0.25  # shorter blips are ignored (coughs, clicks)
    min_silence_s: float = 0.6  # this much silence ends a sentence
    pre_roll_s: float = 0.3  # audio kept from before speech started
    max_segment_s: float = 15.0  # force a cut in very long speech
    # Listen mode (news, talks): after this long, cut at the next dip in the voice instead of
    # waiting for a full pause. None = only cut at pauses (conversation).
    soft_cut_s: float | None = None


class Segmenter:
    """Feed 16 kHz float32 audio in any block size; get back finished speech segments."""

    def __init__(self, vad: SileroVAD, cfg: SegmenterConfig | None = None):
        self.vad = vad
        self.cfg = cfg or SegmenterConfig()
        self._buf = np.zeros(0, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self._buf = np.zeros(0, dtype=np.float32)
        self._pre: deque[np.ndarray] = deque(maxlen=max(1, int(self.cfg.pre_roll_s * SAMPLE_RATE / CHUNK)))
        self._speech: list[np.ndarray] = []
        self._in_speech = False
        self._silence = 0
        self._voiced = 0
        self.last_prob = 0.0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def feed(self, audio: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        self._buf = np.concatenate([self._buf, audio.astype(np.float32).reshape(-1)])
        c = self.cfg
        stop_thr = max(0.05, c.threshold - 0.15)
        chunks_silence = int(c.min_silence_s * SAMPLE_RATE / CHUNK)
        chunks_min = int(c.min_speech_s * SAMPLE_RATE / CHUNK)
        chunks_max = int(c.max_segment_s * SAMPLE_RATE / CHUNK)
        chunks_soft = int(c.soft_cut_s * SAMPLE_RATE / CHUNK) if c.soft_cut_s else 0
        while len(self._buf) >= CHUNK:
            chunk, self._buf = self._buf[:CHUNK], self._buf[CHUNK:]
            p = self.last_prob = self.vad(chunk)
            if not self._in_speech:
                if p >= c.threshold:
                    self._in_speech = True
                    self._speech = list(self._pre) + [chunk]
                    self._voiced, self._silence = 1, 0
                else:
                    self._pre.append(chunk)
                continue
            self._speech.append(chunk)
            if p >= stop_thr:
                self._voiced += 1
                self._silence = 0
            else:
                self._silence += 1
            # A breath (two quiet chunks, 64 ms) after the soft limit: a single quiet chunk is often
            # inside a word, and cutting there splits it.
            dip = chunks_soft and len(self._speech) >= chunks_soft and self._silence >= 2
            if self._silence >= chunks_silence or len(self._speech) >= chunks_max or dip:
                if self._voiced >= chunks_min:
                    keep = len(self._speech) - max(0, self._silence - 3)  # trim trailing silence
                    out.append(np.concatenate(self._speech[:keep]))
                self._in_speech = False
                self._speech, self._silence, self._voiced = [], 0, 0
                self._pre.clear()
        return out
