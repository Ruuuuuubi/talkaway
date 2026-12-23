"""Where the app keeps its config, models and caches.

Windows: %LOCALAPPDATA%\\talkaway\\{config,data,cache}, one folder the user can find
and delete. Models are large, so they stay out of the roaming profile.
Mac: the same three folders in ~/Library/Application Support/talkaway.
Linux: XDG base directories (~/.config, ~/.local/share, ~/.cache).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP = "talkaway"
OLD_APP = "offline-translator"  # the name before 2026-12-22
WINDOWS = sys.platform == "win32"
MAC = sys.platform == "darwin"


def _app_dir(base: Path) -> Path:
    """The app's folder in `base`. A folder from before the new name stays in use: it holds gigabytes
    of models, and a running copy may have it open."""
    new, old = base / APP, base / OLD_APP
    return old if old.exists() and not new.exists() else new


def _xdg(var: str, default: str) -> Path:
    return _app_dir(Path(os.environ.get(var) or Path.home() / default))


if WINDOWS or MAC:
    _home = Path.home() / ("Library/Application Support" if MAC else "AppData/Local")
    BASE_DIR = _app_dir(Path(os.environ.get("LOCALAPPDATA") or _home))
    # The tests set XDG_CONFIG_HOME to keep their settings in a temporary folder, away from the
    # user's (and LOCALAPPDATA for the models, also on a Mac).
    CONFIG_DIR = _app_dir(Path(os.environ["XDG_CONFIG_HOME"])) if os.environ.get("XDG_CONFIG_HOME") else BASE_DIR / "config"
    DATA_DIR = BASE_DIR / "data"
    CACHE_DIR = BASE_DIR / "cache"
else:
    CONFIG_DIR = _xdg("XDG_CONFIG_HOME", ".config")
    DATA_DIR = _xdg("XDG_DATA_HOME", ".local/share")
    CACHE_DIR = _xdg("XDG_CACHE_HOME", ".cache")

CONFIG_FILE = CONFIG_DIR / "config.json"
MODELS_DIR = DATA_DIR / "models"
VOICES_DIR = DATA_DIR / "voices"
# OpenVINO compiled-blob cache. The NPU static-graph compile runs once and lands here.
OV_CACHE_DIR = CACHE_DIR / "openvino"
RECORDINGS_DIR = CACHE_DIR / "recordings"  # last sentences heard, for troubleshooting
LOG_FILE = CACHE_DIR / "app.log"

PACKAGE_DATA = Path(__file__).parent / "data"
VOICE_CATALOG_FILE = PACKAGE_DATA / "voice_catalog.json"


def ensure_dirs() -> None:
    for d in (CONFIG_DIR, MODELS_DIR, VOICES_DIR, OV_CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)
