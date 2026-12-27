"""Resting test: models unload when unused and load again on use. Measures freed memory.

Run: uv run python tests/test_rest.py
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import tempfile
import time

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="translator-test-")

from translator import npu_env  # noqa: E402

npu_env.ensure()

from fastapi.testclient import TestClient  # noqa: E402

from translator.config import AppConfig  # noqa: E402
from translator.server import create_app  # noqa: E402


def memory_mb() -> tuple[float, float]:
    """(this process's RSS, memory in use on the whole system) in MB. The integrated GPU and the
    NPU borrow main RAM, so their buffers show up in the system figure, not always in RSS."""
    if sys.platform == "win32":
        return _windows_memory_mb()
    if sys.platform == "darwin":  # only this process: a Mac has no simple figure for the whole system
        rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout) / 1024
        return rss, rss
    rss = float(re.search(r"VmRSS:\s+(\d+)", open("/proc/self/status").read()).group(1)) / 1024
    info = open("/proc/meminfo").read()
    total = int(re.search(r"MemTotal:\s+(\d+)", info).group(1))
    avail = int(re.search(r"MemAvailable:\s+(\d+)", info).group(1))
    return rss, (total - avail) / 1024


def _windows_memory_mb() -> tuple[float, float]:
    """Windows: working set of this process, and memory in use on the system. A discrete GPU's
    own memory (VRAM) is in neither figure."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    class MSX(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + \
                   [(n, ctypes.c_ulonglong) for n in ("TotalPhys", "AvailPhys", "TotalPageFile", "AvailPageFile",
                                                      "TotalVirtual", "AvailVirtual", "AvailExtendedVirtual")]

    pmc = PMC()
    pmc.cb = ctypes.sizeof(pmc)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    m = MSX()
    m.dwLength = ctypes.sizeof(m)
    k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return pmc.WorkingSetSize / 1024**2, (m.TotalPhys - m.AvailPhys) / 1024**2


def main() -> int:
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    app = create_app(AppConfig(user_language="de", target_language="fr", wizard_done=True, keep_recordings=False,
                               rest_after_minutes=1))
    s = app.state.s
    with TestClient(app) as c:
        t0 = time.time()
        while s.engine_status not in ("ready", "error") and time.time() - t0 < 300:
            time.sleep(0.5)
        s.live._player = lambda a, r, *x, **k: type("P", (), {"wait": lambda self: 0, "poll": lambda self: 0,
                                                             "kill": lambda self: None})()
        c.post("/api/speak", json={"text": "Wo ist der Bahnhof?"})
        time.sleep(3)
        while s.live.state != "idle" or not s.live._jobs.empty():  # a slow computer still works on it
            time.sleep(0.2)
        loaded = memory_mb()
        r = c.post("/api/rest", json={})
        time.sleep(2)
        rested = memory_mb()
        check("rest now", r.status_code == 200 and s.engine_status == "resting", s.engine_status)
        print(f"   loaded:  process {loaded[0]:.0f} MB, whole system in use {loaded[1]:.0f} MB")
        print(f"   resting: process {rested[0]:.0f} MB, whole system in use {rested[1]:.0f} MB")
        check("memory freed (measured about 0.9 GB; the GPU driver keeps the rest)", loaded[1] - rested[1] > 500, f"{loaded[1] - rested[1]:.0f} MB freed on the system")

        st = c.get("/api/state").json()
        c.post("/api/translate-preview", json={"texts": ["Ja", "Nein"]})
        c.post("/api/toggle", json={"on": False})
        check("page visit and switch-off do not load", s.engine_status == "resting" and st["engine"]["status"] == "resting")

        t1 = time.time()
        r = c.post("/api/speak", json={"text": "Danke für die Hilfe."})
        took = time.time() - t1
        time.sleep(2)
        e = c.get("/api/transcript").json()[-1]
        check("typing loads it again", r.status_code == 200 and s.engine_status == "ready" and e["tgt"] == "fr",
              f"loaded and translated in {took:.1f} s: {e['translated']!r}")

        while s.live.state != "idle" or not s.live._jobs.empty():  # playback counts as use
            time.sleep(0.2)
        time.sleep(4)
        s.last_used = time.monotonic() - 120  # pretend 2 minutes unused (limit is 1 minute)
        t2 = time.time()
        while s.engine_status == "ready" and time.time() - t2 < 25:
            time.sleep(0.5)
        check("rests by itself when unused", s.engine_status == "resting", f"after {time.time() - t2:.0f} s")

        r = c.post("/api/toggle", json={"on": True})
        check("big button loads and listens", r.status_code == 200 and r.json()["listening"] and s.engine_status == "ready")
        s.last_used = time.monotonic() - 120
        time.sleep(18)
        check("never rests while listening", s.engine_status == "ready" and s.live.listening)
        c.post("/api/toggle", json={"on": False})
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
