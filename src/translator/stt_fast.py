"""Newer speech models that write down some languages better than Whisper.

  Cohere Transcribe 2        14 languages, Apache-2.0, best on a graphics card
  Cohere Transcribe 2 Nano   the same 14 languages, on any processor
  Parakeet TDT 0.6B v3       25 European languages, CC-BY-4.0, on any processor
  TinyASR                    70 languages in small packs, Apache-2.0, on any processor (stt_tiny.py)

They only write down speech in a language they are told (Cohere) or know (Parakeet). Whisper stays
loaded beside them: it finds out which language was spoken, and handles every other language.
They run in their own process (stt_worker.py).
Measured 2026-12-22 and 2026-12-27 on 180 recordings of real people (FLEURS, six languages), wrong
words in quiet / with background noise: Cohere Transcribe 2 2.7 / 4.1 %, Nano 4.7 / 7.9 %, Parakeet 5.2 / 10.3 %, Whisper large-v3 turbo
4.7 / 13.7 %, Whisper small 11.6 / 27.2 %. See docs/MODELS.md.
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import numpy as np

from . import cpu, stt_tiny
from .langprob import _hz_to_mel, _mel_to_hz
from .stt import Transcript, _as_input

COHERE = "onnx-community/cohere-transcribe-2.0-ONNX"
NANO = "onnx-community/cohere-transcribe-2.0-nano-ONNX"
PARAKEET = "istupakov/parakeet-tdt-0.6b-v3-onnx"
TINY = stt_tiny.REPO

COHERE_FILES = ["config.json", "tokenizer.json", "onnx/encoder_model_q4f16.onnx", "onnx/encoder_model_q4f16.onnx_data",
                "onnx/encoder_model_q4f16.onnx_data_1", "onnx/decoder_model_merged_q4f16.onnx",
                "onnx/decoder_model_merged_q4f16.onnx_data"]
NANO_FILES = ["config.json", "tokenizer.json", "onnx/encoder_model_q4.onnx", "onnx/encoder_model_q4.onnx_data",
              "onnx/decoder_model_merged_q4.onnx", "onnx/decoder_model_merged_q4.onnx_data"]
PARAKEET_FILES = ["config.json", "vocab.txt", "nemo128.onnx", "encoder-model.int8.onnx",
                  "decoder_joint-model.int8.onnx"]
FILES = {COHERE: COHERE_FILES, NANO: NANO_FILES, PARAKEET: PARAKEET_FILES, TINY: stt_tiny.files(())}

NANO_LANGUAGES = frozenset("ar de el en es fr it ja ko nl pl pt vi zh".split())
PARAKEET_LANGUAGES = frozenset("bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk".split())
LANGUAGES = {COHERE: NANO_LANGUAGES, NANO: NANO_LANGUAGES, PARAKEET: PARAKEET_LANGUAGES, TINY: stt_tiny.LANGUAGES}

RATE = 16_000
WINDOW = 30 * RATE  # longer audio is cut into pieces; a spoken sentence is almost always one


def _session(path: Path, threads: int, gpu: bool = False):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = threads
    if gpu:  # DirectML: any graphics card on Windows
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        s = ort.InferenceSession(str(path), so, providers=["DmlExecutionProvider", "CPUExecutionProvider"])
        if s.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("the graphics card could not be used")
        return s
    # Processors without VNNI (for example Ryzen 5000) overflow in 8-bit matrix products, and
    # Parakeet then returns no text at all (2026-12-22). This setting avoids the overflow.
    so.add_session_config_entry("session.x64quantprecision", "1")
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class _FastSTT:
    """Shared part: the lock, the 30 s windows and the Transcript result."""

    repo = ""
    device = "CPU"

    def __init__(self, model_dir: Path, gpu: bool = False):
        self.model_dir = Path(model_dir)
        if gpu:
            self.device = "GPU"
        self.languages = LANGUAGES[self.repo]
        self._lock = threading.Lock()
        t0 = time.perf_counter()
        self._load()
        self.load_seconds = time.perf_counter() - t0

    def warm_up(self) -> None:
        """The first runs are slower: spend that time now, not on the user's first sentence."""
        for s in (1, 2, 3, 4) if self.device == "GPU" else (1, 2):
            noise = np.random.default_rng(s).standard_normal(RATE * s) * 0.01
            self.transcribe(noise.astype(np.float32), "en")

    def transcribe(self, audio: np.ndarray, language: str) -> Transcript:
        if language not in self.languages:
            raise ValueError(f"This speech model does not support language {language!r}")
        a = np.asarray(_as_input(audio), dtype=np.float32)
        t0 = time.perf_counter()
        with self._lock:
            parts = [self._text(a[i:i + WINDOW], language) for i in range(0, max(len(a), 1), WINDOW)
                     if len(a[i:i + WINDOW]) >= RATE // 10]
        return Transcript(text=" ".join(p for p in parts if p), language=language, device=self.device,
                          seconds=time.perf_counter() - t0, detected=False)


class ParakeetSTT(_FastSTT):
    """Audio -> features -> encoder -> token by token (transducer): each step gives a token (or
    "blank") and how many frames to move on."""

    repo = PARAKEET
    MAX_PER_FRAME = 10

    def _load(self) -> None:
        d, n = self.model_dir, cpu.threads(12)
        self._pre = _session(d / "nemo128.onnx", n)
        self._enc = _session(d / "encoder-model.int8.onnx", n)
        self._dec = _session(d / "decoder_joint-model.int8.onnx", min(n, 4))
        lines = (d / "vocab.txt").read_text(encoding="utf-8").splitlines()
        self._vocab = {int(i): t for t, i in (line.rsplit(" ", 1) for line in lines if " " in line)}
        self._blank = next(i for i, t in self._vocab.items() if t == "<blk>")

    def _text(self, a: np.ndarray, language: str) -> str:
        feats, n = self._pre.run(None, {"waveforms": a[None], "waveforms_lens": np.array([len(a)])})
        enc, n = self._enc.run(None, {"audio_signal": feats, "length": n})
        s1 = s2 = np.zeros((2, 1, 640), np.float32)
        last, t, here, ids = self._blank, 0, 0, []
        while t < int(n[0]):
            out, _, n1, n2 = self._dec.run(None, {
                "encoder_outputs": enc[:, :, t:t + 1], "targets": np.array([[last]], np.int32),
                "target_length": np.array([1], np.int32), "input_states_1": s1, "input_states_2": s2})
            out = out.reshape(-1)
            token = int(out[:len(self._vocab)].argmax())
            step = int(out[len(self._vocab):].argmax())
            if token != self._blank:
                ids.append(token)
                last, s1, s2 = token, n1, n2
                here += 1
            if step == 0 and (token == self._blank or here >= self.MAX_PER_FRAME):
                step = 1
            if step:
                here = 0
            t += step
        return "".join(self._vocab[i] for i in ids).replace("▁", " ").strip()


class NanoSTT(_FastSTT):
    """Audio -> log-mel -> encoder -> decoder with a cache, told the language in its prompt."""

    repo = NANO
    VERSION = "q4"
    PROMPT = (13764, 7, 4, 5)
    END = 3

    def _load(self) -> None:
        d, n = self.model_dir, cpu.threads(12)
        # Only the listening part (encoder) gains from a graphics card. The writing part takes one small
        # step per word piece, and those are four to eight times slower there (2026-12-27, RX 9070 XT).
        self._enc = _session(d / "onnx" / f"encoder_model_{self.VERSION}.onnx", n, self.device == "GPU")
        self._dec = _session(d / "onnx" / f"decoder_model_merged_{self.VERSION}.onnx", n)
        j = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
        self._vocab = {i: t for t, i in j["model"]["vocab"].items()}
        self._special = {t["content"]: t["id"] for t in j["added_tokens"]}
        kinds = {i.name: np.float16 if "float16" in i.type else np.float32
                 for i in (*self._enc.get_inputs(), *self._dec.get_inputs())}
        self._in, self._hidden = kinds["input_features"], kinds["encoder_hidden_states"]
        self._past = [(i.name, i.shape[1], i.shape[3], kinds[i.name])
                      for i in self._dec.get_inputs() if i.name.startswith("past")]
        self._outs = [o.name for o in self._dec.get_outputs()]
        # 128 Slaney mel bands over a 512-point spectrum, 25 ms window every 10 ms
        freq = np.linspace(0, 8000, 257)
        lo, hi = _hz_to_mel(np.array([0.0]))[0], _hz_to_mel(np.array([8000.0]))[0]
        hz = _mel_to_hz(np.linspace(lo, hi, 130))
        width, slope = np.diff(hz), hz[None] - freq[:, None]
        tri = np.maximum(0, np.minimum(-slope[:, :-2] / width[:-1], slope[:, 2:] / width[1:]))
        self._bands = tri * 2 / (hz[2:] - hz[:-2])
        self._window = np.pad(np.hanning(400), 56)

    def _features(self, a: np.ndarray) -> np.ndarray:
        x = a + 1e-5 * np.random.default_rng(0).standard_normal(len(a))
        x = np.pad(np.append(x[0], x[1:] - 0.97 * x[:-1]), 256)
        n = (len(x) - 512) // 160 + 1
        frames = x[np.arange(512)[None] + 160 * np.arange(n)[:, None]] * self._window
        m = np.log(np.abs(np.fft.rfft(frames)) ** 2 @ self._bands + 2 ** -24)[:len(a) // 160]
        return ((m - m.mean(0)) / (m.std(0, ddof=1) + 1e-5)).astype(np.float32)

    def _text(self, a: np.ndarray, language: str) -> str:
        hidden = self._enc.run(["last_hidden_state"], {"input_features": self._features(a)[None].astype(self._in)})[0]
        hidden = hidden.astype(self._hidden)
        feed = [*self.PROMPT, self._special["<|verbatim|>"], self._special[f"<|{language}|>"]]
        past = {name: np.zeros((1, heads, 0, width), kind) for name, heads, width, kind in self._past}
        ids: list[int] = []
        limit = int(24 + 12 * len(a) / RATE)  # a longer answer is the model repeating itself
        while len(ids) < limit:
            out = dict(zip(self._outs, self._dec.run(None, {
                "input_ids": np.array([feed]), "encoder_hidden_states": hidden, **past})))
            token = int(out["logits"][0, -1].argmax())
            if token == self.END:
                break
            ids.append(token)
            feed = [token]
            for name in past:
                if ".encoder." in name and past[name].shape[2]:
                    continue  # the part that looks at the audio is computed once
                past[name] = out[name.replace("past_key_values", "present")]
        text = "".join(self._vocab.get(i, "") for i in ids)
        text = re.sub(r"(?:<0x[0-9A-F]{2}>)+", lambda m: bytes(
            int(h, 16) for h in re.findall(r"0x(..)", m[0])).decode("utf-8", "replace"), text)
        return text.replace("▁", " ").strip()


class CohereSTT(NanoSTT):
    """The full model: the same steps, four times as large."""

    repo = COHERE
    VERSION = "q4f16"


class TinySTT(_FastSTT):
    """TinyASR: a pack per group of languages, opened when one of its languages is first heard."""

    repo = TINY

    def _load(self) -> None:
        self._tiny = stt_tiny.TinyEngine(self.model_dir)

    def warm_up(self) -> None:
        """Nothing gets faster here. open() takes the place of it."""

    def open(self, languages) -> None:
        for language in languages:
            self._tiny.open(language)

    def _text(self, a: np.ndarray, language: str) -> str:
        return self._tiny.write(a, language)

    def probabilities(self, audio: np.ndarray) -> dict[str, float]:
        with self._lock:
            return self._tiny.probabilities(np.asarray(_as_input(audio), dtype=np.float32)[:WINDOW])


CLASSES = {COHERE: CohereSTT, NANO: NanoSTT, PARAKEET: ParakeetSTT, TINY: TinySTT}


def load(repo: str, model_dir: Path, gpu: bool = False) -> _FastSTT:
    return CLASSES[repo](model_dir, gpu and repo == COHERE)
