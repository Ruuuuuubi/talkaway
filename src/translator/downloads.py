"""Download progress for the page: model and voice downloads report MB done of MB total.

huggingface_hub writes into the target folder while it downloads (partial files included), so a
watcher thread measures how much that folder has grown, against the total size the Hub reports
for the files. Works for every download in the app without hooking into the Hub's own progress.
"""
from __future__ import annotations

import fnmatch
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

# Set by the web app: (event_type, payload) -> pushed to every open page.
emit: Callable[[str, dict], None] | None = None


def _folder_bytes(folder: Path) -> int:
    total = 0
    for p in folder.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue  # a partial file renamed while we looked
    return total


def remote_bytes(repo_id: str, patterns: list[str] | None = None, files: list[str] | None = None) -> int:
    """Total size of the files to download, from the Hub. 0 if offline or unknown."""
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        if files:
            return sum(int(getattr(f, "size", 0) or 0) for f in api.get_paths_info(repo_id, files))
        info = api.model_info(repo_id, files_metadata=True)
        sizes = [(s.rfilename, int(s.size or 0)) for s in info.siblings or []]
        if patterns:
            sizes = [(n, b) for n, b in sizes if any(fnmatch.fnmatch(n, p) for p in patterns)]
        return sum(b for _, b in sizes)
    except Exception:  # noqa: BLE001 - progress is a nicety; the download itself still runs
        return 0


@contextmanager
def watch(label: str, folder: Path, total: int):
    """Report progress of a download into `folder` every half second while the block runs."""
    if emit is None:
        yield
        return
    folder.mkdir(parents=True, exist_ok=True)
    start = _folder_bytes(folder)
    stop = threading.Event()

    def run():
        while not stop.wait(0.5):
            done = max(0, _folder_bytes(folder) - start)
            emit("download", {"label": label, "done": done, "total": total, "finished": False})

    t = threading.Thread(target=run, name="download-progress", daemon=True)
    emit("download", {"label": label, "done": 0, "total": total, "finished": False})
    t.start()
    ok = False
    try:
        yield
        ok = True
    finally:
        stop.set()
        t.join(timeout=2)
        emit("download", {"label": label, "done": total, "total": total, "finished": True, "ok": ok})
        time.sleep(0)  # let the final event go out before the next step
