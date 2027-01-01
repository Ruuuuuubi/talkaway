"""Model downloads from Hugging Face. Internet is used only here and for Piper voices."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from . import paths

NLLB_REPO = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
NLLB_LARGE_REPO = "JustFrederik/nllb-200-distilled-1.3B-ct2-int8"  # 1.4 GB, about 2x slower on the CPU
# The translation models by the name used in the settings: CTranslate2 int8 conversions.
NLLB_MODELS = {"600M": NLLB_REPO, "1.3B": NLLB_LARGE_REPO}
NLLB_FILES = ["model.bin", "config.json", "sentencepiece.bpe.model", "shared_vocabulary.txt",
              "special_tokens_map.json", "README.md"]


# Models added by the user (custom.py): repo id -> {"kind", "files", ...}
CUSTOM: dict[str, dict] = {}


def local_dir(repo_id: str) -> Path:
    if repo_id in CUSTOM:  # with the owner's name: two people can publish the same model name
        return paths.MODELS_DIR / ("custom--" + repo_id.replace("/", "--"))
    return paths.MODELS_DIR / repo_id.split("/")[-1]


def _is_onnx(repo_id: str) -> bool:
    return repo_id.startswith("onnx-community/")


# Files a model needs to run. A download that stopped halfway (network error, app closed) leaves
# some of them missing; checking one file only made such a model look downloaded, so it failed to
# load and was fetched again on every speed test (2026-12-19).
_OV_FILES = ["openvino_encoder_model.xml", "openvino_encoder_model.bin", "openvino_decoder_model.xml",
             "openvino_decoder_model.bin", "openvino_tokenizer.xml", "openvino_detokenizer.xml",
             "generation_config.json"]
COMPLETE = ".download-complete"  # written after a download finished without an error


def required_files(repo_id: str) -> list[str]:
    from .stt_ort import ONNX_FILES
    from . import stt_fast

    if repo_id in CUSTOM:
        return list(CUSTOM[repo_id]["files"])
    if repo_id in stt_fast.FILES:
        return stt_fast.FILES[repo_id]
    if repo_id in NLLB_MODELS.values():
        return [f for f in NLLB_FILES if f != "README.md"]
    return ONNX_FILES if _is_onnx(repo_id) else _OV_FILES


def is_downloaded(repo_id: str, files: list[str] | None = None) -> bool:
    d = local_dir(repo_id)
    return all((d / f).is_file() and (d / f).stat().st_size > 0 for f in files or required_files(repo_id))


def ensure(repo_id: str, progress: Callable[[str], None] | None = None, files: list[str] | None = None) -> Path:
    """Download a model once; later calls return the local path without network access. `files`: only these
    files of it (TinyASR has a pack per group of languages)."""
    d = local_dir(repo_id)
    if is_downloaded(repo_id, files):
        return d
    from huggingface_hub import snapshot_download

    if progress:
        progress(f"Downloading {repo_id} ...")
    from . import downloads, stt_fast, stt_tiny
    from .stt_ort import ONNX_FILES

    if repo_id in CUSTOM or repo_id in stt_fast.FILES:
        patterns = files or required_files(repo_id)
    else:
        patterns = NLLB_FILES if repo_id in NLLB_MODELS.values() else ONNX_FILES if _is_onnx(repo_id) else None
    revision = CUSTOM.get(repo_id, {}).get("revision")  # exactly the version that was checked
    if repo_id == stt_tiny.REPO:
        revision = stt_tiny.REVISION
    total = downloads.remote_bytes(repo_id, patterns)
    last_error: Exception | None = None
    # Up to 3 tries. An interrupted file is resumed where it stopped, not fetched from the start.
    for attempt in range(3):
        try:
            with downloads.watch(f"Downloading {repo_id.split('/')[-1]}", d, total):
                snapshot_download(repo_id, local_dir=d, allow_patterns=patterns, revision=revision)
            if is_downloaded(repo_id, files):
                (d / COMPLETE).write_text("ok", encoding="utf-8")
                if progress:
                    progress(f"Downloaded {repo_id}")
                return d
            last_error = RuntimeError("some files are missing after the download")
        except Exception as e:  # noqa: BLE001 - network errors: try again, resuming
            last_error = e
        if progress:
            progress(f"Download of {repo_id} was interrupted; trying again ({attempt + 2} of 3)")
    raise RuntimeError(f"Could not download {repo_id}: {last_error}. Check the internet connection; "
                       "the next try continues where this one stopped.") from last_error


# Download sizes in MB, measured on disk 2026-12-19/20, used before a model is downloaded.
DOWNLOAD_MB = {
    "OpenVINO/whisper-small-int8-ov": 245,
    "OpenVINO/whisper-large-v3-turbo-int8-ov": 790,
    "OpenVINO/whisper-large-v3-int8-ov": 1500,
    # fp16 ONNX exports for DirectML (Windows GPUs), measured on the Windows desktop 2026-12-20
    "onnx-community/whisper-small": 732,
    "onnx-community/whisper-large-v3-turbo": 1849,
    "onnx-community/whisper-large-v3-ONNX": 4479,
    "onnx-community/cohere-transcribe-2.0-ONNX": 1544,
    "onnx-community/cohere-transcribe-2.0-nano-ONNX": 523,
    "istupakov/parakeet-tdt-0.6b-v3-onnx": 630,
    "TelegramMessenger/TinyASR": 42,  # one pack and the two shared files
    NLLB_REPO: 601,
    NLLB_LARGE_REPO: 1325,
}
# Memory when loaded, as a multiple of the size on disk. Measured 2026-12-19: three models with
# 1.64 GB on disk (turbo, small, NLLB 600M) took 2.1 GB of memory once loaded.
MEMORY_FACTOR = 1.3
VOICE_MEMORY_MB = 120  # Piper voices: about 60 MB on disk each, two kept loaded


def size_mb(repo_id: str) -> float:
    d = local_dir(repo_id)
    if is_downloaded(repo_id):
        return sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 2**20
    return DOWNLOAD_MB.get(repo_id) or CUSTOM.get(repo_id, {}).get("mb") or 800


def memory_estimate_gb(repo_id: str) -> float:
    """Estimated memory once loaded (RAM, or graphics memory for a model on the GPU)."""
    return round(size_mb(repo_id) * MEMORY_FACTOR / 1024, 1)
