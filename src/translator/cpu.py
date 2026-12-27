"""How many processor threads a model may use on this computer."""
from __future__ import annotations

import glob
import os
from pathlib import Path


def cores() -> int:
    """Real processor cores this program may use. Two threads that share one core are no faster together."""
    n = os.cpu_count() or 4
    if not hasattr(os, "sched_getaffinity"):
        return max(1, n // 2)  # Windows and Mac: most processors have two threads per core, or half slow cores
    allowed = os.sched_getaffinity(0)
    shared = set()
    for f in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"):
        if int(Path(f).parts[-3][3:]) in allowed:
            try:
                shared.add(Path(f).read_text().strip())
            except OSError:
                return max(1, len(allowed) // 2)
    return len(shared) or max(1, len(allowed) // 2)


def threads(most: int) -> int:
    """At least two where the computer has two: on a small computer nothing else needs the second one."""
    return min(most, max(cores(), min(2, os.cpu_count() or 2)))
