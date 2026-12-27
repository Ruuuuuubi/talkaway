"""Helper processes (tailscale serve) that must stop when the app stops, in any way, on any OS.

Linux: PR_SET_PDEATHSIG, so the kernel sends SIGTERM to the helper when the app dies.
Windows: a Job Object with KILL_ON_JOB_CLOSE. The app holds the only handle to the job; when the
app exits or crashes, Windows closes the handle and ends every process in the job.
Mac: a small shell loop that watches the app and stops the helper when the app is gone.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

WINDOWS = sys.platform == "win32"
# No console window flashes up for helpers when the app runs without a console.
NO_WINDOW = subprocess.CREATE_NO_WINDOW if WINDOWS else 0

_job = None  # Windows job handle, kept for the life of the process


def find(exe: str) -> str | None:
    """A program on the PATH, or in its usual install folder. (An app started from the Mac's
    Applications folder gets a short PATH, without Homebrew.)"""
    found = shutil.which(exe)
    if found:
        return found
    known = {"tailscale": [r"C:\Program Files\Tailscale\tailscale.exe"] if WINDOWS else [
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale", "/opt/homebrew/bin/tailscale",
        "/usr/local/bin/tailscale"]}
    return next((p for p in known.get(exe, []) if Path(p).exists()), None)


def _env() -> dict[str, str] | None:
    # On a Mac the Tailscale app and its command are one program; this makes it act as the command.
    return dict(os.environ, TAILSCALE_BE_CLI="1") if sys.platform == "darwin" else None


def run(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW, env=_env())


def start_tied(cmd: list[str], log: Path | None = None) -> subprocess.Popen:
    """Start a helper that ends together with this app. Its output goes to `log`, if given, so
    an error (for example "Serve is not enabled on your tailnet") can be shown to the user."""
    out = open(log, "w", encoding="utf-8") if log else subprocess.DEVNULL  # noqa: SIM115 - child owns it
    if WINDOWS:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        try:
            _assign_to_job(proc)
        except OSError:
            pass  # still stopped by the normal shutdown path
        return proc

    def die_with_parent():  # if the app dies in any way, the kernel stops this helper too
        import ctypes
        import signal

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG

    if sys.platform.startswith("linux"):
        return subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, preexec_fn=die_with_parent)
    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=_env())
    watch = f"while kill -0 {os.getpid()} && kill -0 {proc.pid}; do sleep 2; done; kill {proc.pid}"
    subprocess.Popen(["/bin/sh", "-c", watch], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, start_new_session=True)
    return proc


def tie(proc: subprocess.Popen) -> None:
    """Windows: end `proc` when this app ends in any way. Elsewhere its closed stdin tells it to stop."""
    if WINDOWS:
        try:
            _assign_to_job(proc)
        except OSError:
            pass  # its closed stdin still ends it


def _assign_to_job(proc: subprocess.Popen) -> None:
    import ctypes
    from ctypes import wintypes

    global _job

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOps", "WriteOps", "OtherOps",
                                                    "ReadBytes", "WriteBytes", "OtherBytes")]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    if _job is None:
        job = k32.CreateJobObjectW(None, None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        info = EXTENDED()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise ctypes.WinError(ctypes.get_last_error())
        _job = job
    if not k32.AssignProcessToJobObject(_job, int(proc._handle)):
        raise ctypes.WinError(ctypes.get_last_error())
