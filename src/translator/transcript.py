"""Live transcript: timestamped entries with the original and the translated text."""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime

from . import languages


@dataclass
class Entry:
    id: int
    time: str  # HH:MM:SS
    direction: str  # outgoing | incoming | typed | system
    src: str
    tgt: str
    original: str
    translated: str
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0  # pipeline time, speech end -> audio ready

    def to_dict(self) -> dict:
        d = asdict(self)
        d["src_name"] = languages.name(self.src) if self.src else ""
        d["tgt_name"] = languages.name(self.tgt) if self.tgt else ""
        return d


class Transcript:
    def __init__(self):
        self._entries: list[Entry] = []
        self._lock = threading.Lock()
        self.started = datetime.now()

    def add(self, **kw) -> Entry:
        with self._lock:
            e = Entry(id=len(self._entries) + 1, time=datetime.now().strftime("%H:%M:%S"), **kw)
            self._entries.append(e)
            return e

    def entries(self) -> list[Entry]:
        with self._lock:
            return list(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    # -- exports ------------------------------------------------------------------------
    def full_log(self, md: bool = False) -> str:
        """Every entry, original and translation."""
        lines = [f"# Transcript {self.started:%Y-%m-%d %H:%M}", ""] if md else []
        for e in self.entries():
            who = {"outgoing": "You", "incoming": "Other", "third": "Other (another language)", "typed": "Typed"}.get(e.direction, e.direction)
            if md:
                lines.append(f"**{e.time} {who}** ({languages.name(e.src)}): {e.original}  ")
                if e.translated and e.translated != e.original:
                    lines.append(f"-> ({languages.name(e.tgt)}): {e.translated}")
                lines.append("")
            else:
                lines.append(f"[{e.time}] {who} ({e.src}): {e.original}")
                if e.translated and e.translated != e.original:
                    lines.append(f"[{e.time}]   -> ({e.tgt}): {e.translated}")
        return "\n".join(lines).strip() + "\n"

    def user_log(self, user_lang: str, md: bool = False) -> str:
        """The whole conversation in the user's language only."""
        lines = [f"# Transcript ({languages.name(user_lang)}) {self.started:%Y-%m-%d %H:%M}", ""] if md else []
        for e in self.entries():
            text = e.original if languages.same(e.src, user_lang) else e.translated
            if languages.same(e.tgt, user_lang) and e.direction == "incoming":
                text = e.translated
            who = {"outgoing": "You", "incoming": "Other", "third": "Other (another language)", "typed": "Typed"}.get(e.direction, e.direction)
            lines.append(f"**{e.time} {who}:** {text}  " if md else f"[{e.time}] {who}: {text}")
        return "\n".join(lines).strip() + "\n"
