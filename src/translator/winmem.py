"""Windows memory readings without extra packages: free RAM, this process's RAM, and its
dedicated graphics memory (PDH "GPU Process Memory" counters, Windows 10 1709 or later)."""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def available_mb() -> float | None:
    s = _MEMORYSTATUSEX()
    s.dwLength = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        return None
    return s.ullAvailPhys / 2**20


def process_ram_mb() -> float | None:
    c = _PROCESS_MEMORY_COUNTERS()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return c.WorkingSetSize / 2**20


class _FMT_VALUE(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("largeValue", ctypes.c_longlong)]


class _FMT_ITEM(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _FMT_VALUE)]


_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2


class GpuMemory:
    """This process's dedicated graphics memory in MB. read() returns None if unavailable."""

    def __init__(self):
        self._q = self._c = None
        try:
            pdh = ctypes.windll.pdh
            q, c = wintypes.HANDLE(), wintypes.HANDLE()
            if pdh.PdhOpenQueryW(None, None, ctypes.byref(q)) != 0:
                return
            path = f"\\GPU Process Memory(pid_{os.getpid()}_*)\\Dedicated Usage"
            if pdh.PdhAddEnglishCounterW(q, path, None, ctypes.byref(c)) != 0:
                pdh.PdhCloseQuery(q)
                return
            self._pdh, self._q, self._c = pdh, q, c
        except (OSError, AttributeError):
            pass

    def read(self) -> float | None:
        if self._q is None:
            return None
        pdh = self._pdh
        if pdh.PdhCollectQueryData(self._q) != 0:
            return None
        size, count = wintypes.DWORD(0), wintypes.DWORD(0)
        r = pdh.PdhGetFormattedCounterArrayW(self._c, _PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), None)
        if r & 0xFFFFFFFF != _PDH_MORE_DATA:
            return 0.0 if r == 0 else None  # no instance yet: the process holds no graphics memory
        buf = (ctypes.c_byte * size.value)()
        if pdh.PdhGetFormattedCounterArrayW(self._c, _PDH_FMT_LARGE, ctypes.byref(size), ctypes.byref(count), buf) != 0:
            return None
        items = ctypes.cast(buf, ctypes.POINTER(_FMT_ITEM))
        return sum(items[i].FmtValue.largeValue for i in range(count.value)) / 2**20

    def close(self):
        if self._q is not None:
            self._pdh.PdhCloseQuery(self._q)
            self._q = None
