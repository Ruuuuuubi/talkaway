"""Use a user-installed Intel NPU driver + compiler, if present.

Fedora 45's intel-npu-driver package has no NPU compiler. The upstream release
(github.com/intel/linux-npu-driver) has one; its libraries can live in
~/.local/share/talkaway/npu-driver/<version>/lib without touching the system.

The driver loads the compiler from its own folder, and glibc reads LD_LIBRARY_PATH only at
process start, so the entry points call ensure() first: it re-runs the process once with that
folder on LD_LIBRARY_PATH.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from . import paths

NPU_DRIVER_DIR = paths.DATA_DIR / "npu-driver"
COMPILER_LIB = "libopenvino_intel_npu_compiler_loader.so"
_GUARD = "TALKAWAY_NPU_ENV"


def user_driver_lib() -> Path | None:
    """Newest <version>/lib folder that holds both the driver and its compiler."""
    if not NPU_DRIVER_DIR.is_dir():
        return None
    libs = [d / "lib" for d in NPU_DRIVER_DIR.iterdir()
            if (d / "lib" / "libze_intel_npu.so.1").exists() and (d / "lib" / COMPILER_LIB).exists()]
    return max(libs, key=lambda p: [int(x) if x.isdigit() else 0 for x in p.parent.name.split(".")], default=None)


def ensure() -> None:
    if not sys.platform.startswith("linux"):
        return  # LD_LIBRARY_PATH and execve are Linux-only; Windows NPU drivers install normally
    lib = user_driver_lib()
    if lib is None or os.environ.get(_GUARD):
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    if str(lib) in current.split(":"):
        return
    env = dict(os.environ, LD_LIBRARY_PATH=f"{lib}:{current}" if current else str(lib), **{_GUARD: "1"})
    os.execve(sys.executable, [sys.executable, *sys.argv], env)
