"""Language probabilities from Whisper, read directly from its OpenVINO model files.

openvino_genai's WhisperPipeline returns only the single most likely language (no scores).
To tell "language A heard as a close neighbour" apart from "really a third language", the app needs the
probabilities, so this module runs the first decoding step itself:

  audio -> log-mel spectrogram (numpy, same recipe as Hugging Face WhisperFeatureExtractor)
        -> encoder -> decoder with <|startoftranscript|> -> softmax over the language tokens.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from . import paths

SAMPLE_RATE = 16_000
N_FFT = 400
HOP = 160
N_SAMPLES = 30 * SAMPLE_RATE


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    # Slaney mel scale (linear below 1 kHz, logarithmic above), as used by Whisper.
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    log_region = f >= 1000.0
    mel[log_region] = 15.0 + np.log(f[log_region] / 1000.0) * (27.0 / np.log(6.4))
    return mel


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    f = 200.0 * m / 3.0
    log_region = m >= 15.0
    f[log_region] = 1000.0 * np.exp(np.log(6.4) * (m[log_region] - 15.0) / 27.0)
    return f


def mel_filters(n_mels: int) -> np.ndarray:
    """(n_mels, 201) triangular filters with Slaney area normalisation."""
    fft_freqs = np.linspace(0, SAMPLE_RATE // 2, N_FFT // 2 + 1)
    mel_pts = np.linspace(_hz_to_mel(np.array([0.0]))[0], _hz_to_mel(np.array([8000.0]))[0], n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    diff = np.diff(hz_pts)
    slopes = hz_pts[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))  # (201, n_mels)
    fb *= 2.0 / (hz_pts[2:n_mels + 2] - hz_pts[:n_mels])
    return fb.T.astype(np.float32)


def log_mel(audio: np.ndarray, n_mels: int, filters: np.ndarray | None = None) -> np.ndarray:
    """Whisper input features (1, n_mels, 3000) for up to 30 s of 16 kHz mono audio."""
    a = np.zeros(N_SAMPLES, dtype=np.float32)
    x = np.asarray(audio, dtype=np.float32).reshape(-1)[:N_SAMPLES]
    a[: len(x)] = x
    padded = np.pad(a, N_FFT // 2, mode="reflect")
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)  # periodic Hann
    n_frames = 1 + (len(padded) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = padded[idx] * window
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2  # (frames, 201)
    power = power[:-1].T  # drop the last frame -> 3000 frames, (201, 3000)
    fb = filters if filters is not None else mel_filters(n_mels)
    mel = fb @ power
    log_spec = np.log10(np.clip(mel, 1e-10, None))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0)[None].astype(np.float32)


class LanguageProber:
    """Whisper language probabilities for one model. Encoder on `device`, one decoder step on CPU."""

    def __init__(self, model_dir: Path, device: str = "CPU", cache_dir: Path = paths.OV_CACHE_DIR):
        import openvino as ov

        model_dir = Path(model_dir)
        pp = json.loads((model_dir / "preprocessor_config.json").read_text())
        gen = json.loads((model_dir / "generation_config.json").read_text())
        self.n_mels = int(pp["feature_size"])
        self._filters = mel_filters(self.n_mels)
        self.sot = int(gen["decoder_start_token_id"])
        self.lang_ids = {k.strip("<|>"): int(v) for k, v in gen["lang_to_id"].items()}
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(cache_dir)})
        enc = core.read_model(model_dir / "openvino_encoder_model.xml")
        enc.reshape({enc.inputs[0].get_any_name(): [1, self.n_mels, 3000]})  # the NPU needs static shapes
        self._enc = core.compile_model(enc, device).create_infer_request()
        self._dec = core.compile_model(model_dir / "openvino_decoder_model.xml", "CPU").create_infer_request()
        self._lock = threading.Lock()
        self.device = device

    def probabilities(self, audio: np.ndarray) -> dict[str, float]:
        """{language code: probability}, summing to 1 over Whisper's languages."""
        feats = log_mel(audio, self.n_mels, self._filters)
        with self._lock:
            self._enc.infer({"input_features": feats})
            hidden = self._enc.get_output_tensor(0).data.copy()
            self._dec.reset_state()
            self._dec.infer({"input_ids": np.array([[self.sot]], dtype=np.int64),
                             "encoder_hidden_states": hidden, "beam_idx": np.array([0], dtype=np.int32)})
            logits = self._dec.get_output_tensor(0).data[0, -1]
        codes = list(self.lang_ids)
        z = np.array([logits[self.lang_ids[c]] for c in codes], dtype=np.float64)
        p = np.exp(z - z.max())
        p /= p.sum()
        return dict(zip(codes, p.tolist()))
