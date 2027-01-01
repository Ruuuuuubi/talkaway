"""Disk space used by the app (models, voices, caches), and deleting what is not needed."""
from __future__ import annotations

import os
import shutil
import sys
import threading
from pathlib import Path

from . import custom, hardware, models, paths

# What each model folder is, for the Storage tab.
LABELS = {
    hardware.COHERE: ("speech", "Speech: Cohere Transcribe 2, 14 languages"),
    hardware.NANO: ("speech", "Speech: Cohere Nano, 14 languages"),
    hardware.PARAKEET: ("speech", "Speech: Parakeet v3, 25 languages"),
    hardware.TINY: ("speech", "Speech: TinyASR, small packs for 70 languages"),
    hardware.WHISPER_SMALL: ("speech", "Speech: fast (small)"),
    hardware.WHISPER_TURBO: ("speech", "Speech: accurate (large-v3 turbo)"),
    hardware.WHISPER_LARGE: ("speech", "Speech: most accurate (large-v3)"),
    # Windows GPU (DirectML) versions of the same models
    hardware.MODELS[hardware.WHISPER_SMALL]["onnx"]: ("speech", "Speech: fast (small), graphics card version"),
    hardware.MODELS[hardware.WHISPER_TURBO]["onnx"]: ("speech", "Speech: accurate (large-v3 turbo), graphics card version"),
    hardware.MODELS[hardware.WHISPER_LARGE]["onnx"]: ("speech", "Speech: most accurate (large-v3), graphics card version"),
    models.NLLB_REPO: ("translation", "Translation: standard (NLLB 600M)"),
    models.NLLB_LARGE_REPO: ("translation", "Translation: larger (NLLB 1.3B)"),
}


def dir_size(p: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                st = os.lstat(os.path.join(root, f))
            except OSError:
                continue
            total += st.st_size
    return total


_app_size: int | None = None
_app_lock = threading.Lock()


def app_size() -> int:
    """The Python environment and the app itself (measured once: it does not change while running)."""
    global _app_size
    with _app_lock:
        if _app_size is None:
            _app_size = dir_size(Path(sys.prefix)) + dir_size(paths.DATA_DIR / "npu-driver")
        return _app_size


def in_use(config, report) -> dict[str, str]:
    """Model folder name -> why it cannot be deleted now."""
    need = {
        models.local_dir(hardware.WHISPER_SMALL).name: "needed for the language check",
        "silero-vad": "needed to hear when someone speaks",
        models.local_dir(models.NLLB_MODELS.get(config.translation_model, models.NLLB_REPO)).name:
            "the translation model in use",
    }
    for speech in filter(None, {report.whisper_model, hardware.fast_model(config, report) or config.whisper_model}):
        files = hardware.files_repo(speech, report.device, report.gpu_backend)
        need.setdefault(models.local_dir(files).name, "the speech model in use")
    if hardware.tiny_languages(config, report):
        need.setdefault(models.local_dir(hardware.TINY).name, "the speech model in use")
    if report.device == "GPU" and report.gpu_backend == "directml":
        # The language check runs the small model's graphics card version on the same GPU.
        small = hardware.MODELS[hardware.WHISPER_SMALL]["onnx"]
        need.setdefault(models.local_dir(small).name, "needed for the language check")
    return need


def report(config, hw) -> dict:
    need = in_use(config, hw)
    labels = dict(LABELS)
    for repo, m in models.CUSTOM.items():
        group = "translation" if m["kind"] == "nllb" else "speech"
        labels[repo] = (group, f"{group.capitalize()}: {repo} (added by you)")
    by_dir = {models.local_dir(repo).name: (repo, *info) for repo, info in labels.items()}
    items = []
    if paths.MODELS_DIR.exists():
        for d in sorted(paths.MODELS_DIR.iterdir()):
            if not d.is_dir():
                continue
            repo, group, label = by_dir.get(d.name, (None, "speech" if "whisper" in d.name else "other",
                                                     f"{d.name} (not used by this version)"))
            if d.name == "silero-vad":
                group, label = "speech", "Speech detection (Silero)"
            items.append({"id": f"model:{d.name}", "group": group, "label": label, "bytes": dir_size(d),
                          "locked": need.get(d.name), "unknown": repo is None and d.name != "silero-vad"})
    voices = list(paths.VOICES_DIR.rglob("*.onnx")) if paths.VOICES_DIR.exists() else []
    items.append({"id": "voices", "group": "voices", "label": f"Voices ({len(voices)})",
                  "bytes": dir_size(paths.VOICES_DIR) if paths.VOICES_DIR.exists() else 0,
                  "locked": "delete single voices in the Voices tab"})
    items.append({"id": "cache", "group": "cache", "label": "Compiled model cache",
                  "bytes": dir_size(paths.OV_CACHE_DIR) if paths.OV_CACHE_DIR.exists() else 0, "locked": None,
                  "note": "Rebuilt when needed; the next start takes longer (up to a minute)."})
    items.append({"id": "recordings", "group": "cache", "label": "Saved recordings",
                  "bytes": dir_size(paths.RECORDINGS_DIR) if paths.RECORDINGS_DIR.exists() else 0, "locked": None})
    items.append({"id": "app", "group": "app", "label": "Application (Python and libraries)",
                  "bytes": app_size(), "locked": "part of the app"})
    du = shutil.disk_usage(paths.DATA_DIR if paths.DATA_DIR.exists() else Path.home())
    return {"items": items, "total": sum(i["bytes"] for i in items), "disk_free": du.free, "disk_total": du.total}


def delete(item_id: str, config, hw) -> int:
    """Delete one item; returns the bytes freed. Raises ValueError if it is in use or unknown."""
    if item_id == "cache":
        target = paths.OV_CACHE_DIR
    elif item_id == "recordings":
        target = paths.RECORDINGS_DIR
    elif item_id.startswith("model:"):
        name = item_id.split(":", 1)[1]
        valid = {d.name for d in paths.MODELS_DIR.iterdir() if d.is_dir()} if paths.MODELS_DIR.exists() else set()
        if name not in valid:  # only folders that really exist under the models folder
            raise ValueError("Unknown model")
        why = in_use(config, hw).get(name)
        if why:
            raise ValueError(f"Cannot delete: {why}.")
        target = paths.MODELS_DIR / name
        added = next((r for r in models.CUSTOM if models.local_dir(r).name == name), None)
        if added:  # also take it out of the lists in Options
            size = dir_size(target)
            custom.forget(added, config)
            return size
    else:
        raise ValueError("This cannot be deleted here.")
    if not target.exists():
        return 0
    size = dir_size(target)
    if item_id == "cache":  # keep the folder; OpenVINO expects it to exist
        for f in target.iterdir():
            if f.is_dir():
                shutil.rmtree(f, ignore_errors=True)
            else:
                f.unlink(missing_ok=True)
    else:
        shutil.rmtree(target)
    return size
