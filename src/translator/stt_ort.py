"""Speech-to-text on any DirectX 12 GPU (AMD, NVIDIA, Intel) with ONNX Runtime DirectML.

OpenVINO only runs on Intel GPUs, so on Windows with an AMD or NVIDIA card this backend runs
Whisper instead. It has the same methods as stt.WhisperSTT, and also gives the language
probabilities (langprob.LanguageProber's job on OpenVINO), because it runs the decoder itself:

  audio -> log-mel (numpy, langprob.log_mel) -> encoder -> decoder steps with a KV cache.

Measured 2026-12-19, RX 9070 XT, large-v3-turbo fp16, 8.3 s English sentence: 0.68 s in total
(encoder 0.15 s, language 0.02 s, 25 tokens 0.51 s), transcript exact.
Models: onnx-community Hugging Face exports (fp16 encoder, decoder, decoder-with-past).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np

from .langprob import N_SAMPLES, log_mel
from .stt import Transcript, _as_input

ONNX_FILES = ["config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
              "onnx/encoder_model_fp16.onnx", "onnx/decoder_model_fp16.onnx",
              "onnx/decoder_with_past_model_fp16.onnx"]
ONNX_MARKER = "onnx/encoder_model_fp16.onnx"


def directml_available() -> bool:
    try:
        import onnxruntime as ort
    except ImportError:
        return False
    return "DmlExecutionProvider" in ort.get_available_providers()


def _byte_decoder() -> dict[str, int]:
    """GPT-2 byte-level BPE: the printable stand-in character for each byte, reversed."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class _Tokens:
    """Token ids -> text, from tokenizer.json (no tokenizers package needed)."""

    def __init__(self, path: Path):
        j = json.loads(path.read_text(encoding="utf-8"))
        self.text = {v: k for k, v in j["model"]["vocab"].items()}
        for t in j.get("added_tokens", []):
            self.text[t["id"]] = t["content"]
        self._bytes = _byte_decoder()

    def decode(self, ids: list[int]) -> str:
        s = "".join(t for t in (self.text.get(i, "") for i in ids) if not t.startswith("<|"))
        return bytes(self._bytes[c] for c in s if c in self._bytes).decode("utf-8", "replace")


class OrtWhisperSTT:
    backend = "directml"

    def __init__(self, model_dir: Path, device: str = "GPU", device_id: int = 0):
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        self.device = device
        provider = ("DmlExecutionProvider", {"device_id": device_id}) if device == "GPU" else "CPUExecutionProvider"
        opts = ort.SessionOptions()
        opts.log_severity_level = 3  # hide "some nodes were not assigned" (shape ops run on the CPU by design)
        if device == "GPU":
            # Required by the DirectML provider (ONNX Runtime docs): no memory patterns, sequential runs.
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        t0 = time.perf_counter()
        onnx = self.model_dir / "onnx"
        self._enc = ort.InferenceSession(str(onnx / "encoder_model_fp16.onnx"), opts, providers=[provider])
        self._dec = ort.InferenceSession(str(onnx / "decoder_model_fp16.onnx"), opts, providers=[provider])
        self._decp = ort.InferenceSession(str(onnx / "decoder_with_past_model_fp16.onnx"), opts, providers=[provider])
        self.load_seconds = time.perf_counter() - t0

        cfg = json.loads((self.model_dir / "config.json").read_text())
        gen = json.loads((self.model_dir / "generation_config.json").read_text())
        self.n_mels = int(cfg["num_mel_bins"])
        self._enc_in = self._enc.get_inputs()[0].name
        self._feat_dtype = np.float16 if "float16" in self._enc.get_inputs()[0].type else np.float32
        self.sot = int(gen["decoder_start_token_id"])
        self.eot = int(gen["eos_token_id"])
        self.lang_ids = {k.strip("<|>"): int(v) for k, v in gen["lang_to_id"].items()}
        self.languages = set(self.lang_ids)
        self.task_transcribe = int(gen["task_to_id"]["transcribe"])
        self.no_timestamps = int(gen["no_timestamps_token_id"])
        self.suppress = np.array(gen.get("suppress_tokens") or [], dtype=np.int64)
        self.begin_suppress = np.array(gen.get("begin_suppress_tokens") or [], dtype=np.int64)
        self.max_tokens = min(int(gen.get("max_length", 448)) // 2, 224)
        self.tokens = _Tokens(self.model_dir / "tokenizer.json")
        self._present = [o.name for o in self._dec.get_outputs()][1:]
        self._past_present = [o.name for o in self._decp.get_outputs()][1:]
        self._past_inputs = {i.name for i in self._decp.get_inputs()}
        self._lock = threading.Lock()
        self._cache_key: bytes | None = None
        self._cache_hidden = None

    # -- building blocks ------------------------------------------------------------------
    def _encode(self, audio: np.ndarray):
        """Encoder output for up to 30 s of audio. The last result is kept, because one sentence
        usually needs it several times (probabilities, pair choice, transcript)."""
        key = hashlib.blake2b(audio.tobytes(), digest_size=16).digest()
        if key == self._cache_key:
            return self._cache_hidden
        feats = log_mel(audio, self.n_mels).astype(self._feat_dtype)
        hidden = self._enc.run(None, {self._enc_in: feats})[0]
        self._cache_key, self._cache_hidden = key, hidden
        return hidden

    def _language_logits(self, hidden) -> np.ndarray:
        out = self._dec.run(None, {"input_ids": np.array([[self.sot]], np.int64), "encoder_hidden_states": hidden})
        return out[0][0, -1].astype(np.float32)

    def _pick(self, logits: np.ndarray, candidates) -> str:
        codes = [c for c in candidates if c in self.lang_ids]
        if not codes:
            raise ValueError(f"Whisper model supports none of {list(candidates)}")
        return max(codes, key=lambda c: logits[self.lang_ids[c]])

    def _decode(self, hidden, language: str, seconds: float) -> str:
        prompt = [self.sot, self.lang_ids[language], self.task_transcribe, self.no_timestamps]
        out = self._dec.run(None, {"input_ids": np.array([prompt], np.int64), "encoder_hidden_states": hidden})
        past = {n.replace("present", "past_key_values"): v for n, v in zip(self._present, out[1:])}
        logits = out[0][0, -1].astype(np.float32)
        logits[self.begin_suppress] = -np.inf
        # Speech is about 3-5 tokens a second; a long run past that is Whisper repeating itself.
        limit = min(self.max_tokens, int(24 + 12 * seconds))
        ids: list[int] = []
        while True:
            if self.suppress.size:
                logits[self.suppress] = -np.inf
            nxt = int(np.argmax(logits))
            if nxt == self.eot or len(ids) >= limit:
                break
            ids.append(nxt)
            feed = {"input_ids": np.array([[nxt]], np.int64),
                    **{k: v for k, v in past.items() if k in self._past_inputs}}
            o = self._decp.run(None, feed)
            for n, v in zip(self._past_present, o[1:]):
                past[n.replace("present", "past_key_values")] = v
            logits = o[0][0, -1].astype(np.float32)
        return self.tokens.decode(ids).strip()

    @staticmethod
    def _windows(audio: np.ndarray) -> list[np.ndarray]:
        """30 s windows (Whisper's limit). Sentences are short, so this is almost always one."""
        return [audio[i:i + N_SAMPLES] for i in range(0, max(len(audio), 1), N_SAMPLES)]

    # -- the WhisperSTT interface --------------------------------------------------------
    def probabilities(self, audio: np.ndarray) -> dict[str, float]:
        """{language code: probability} over all of Whisper's languages."""
        a = _as_input(audio)[:N_SAMPLES]
        with self._lock:
            logits = self._language_logits(self._encode(a))
        codes = list(self.lang_ids)
        z = np.array([logits[self.lang_ids[c]] for c in codes], dtype=np.float64)
        p = np.exp(z - z.max())
        p /= p.sum()
        return dict(zip(codes, p.tolist()))

    def detect_language(self, audio: np.ndarray) -> str:
        p = self.probabilities(audio)
        return max(p, key=p.get)

    def detect_between(self, audio: np.ndarray, candidates: list[str]) -> str:
        a = _as_input(audio)[:N_SAMPLES]
        with self._lock:
            return self._pick(self._language_logits(self._encode(a)), candidates)

    def transcribe_between(self, audio: np.ndarray, candidates: list[str]) -> Transcript:
        a = _as_input(audio)
        t0 = time.perf_counter()
        with self._lock:
            lang = self._pick(self._language_logits(self._encode(a[:N_SAMPLES])), candidates)
            text = self._transcribe_locked(a, lang)
        return Transcript(text=text, language=lang, device=self.device,
                          seconds=time.perf_counter() - t0, detected=True)

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> Transcript:
        a = _as_input(audio)
        detected = language is None
        if detected:
            language = self.detect_language(a)
        if language not in self.lang_ids:
            raise ValueError(f"Whisper model does not support language {language!r}")
        t0 = time.perf_counter()
        with self._lock:
            text = self._transcribe_locked(a, language)
        return Transcript(text=text, language=language, device=self.device,
                          seconds=time.perf_counter() - t0, detected=detected)

    def _transcribe_locked(self, audio: np.ndarray, language: str) -> str:
        parts = []
        for w in self._windows(audio):
            parts.append(self._decode(self._encode(w), language, len(w) / 16_000))
        return " ".join(p for p in parts if p)
