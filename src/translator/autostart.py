"""Start the translator when the user signs in, in the background (no browser window).

Windows: a value under HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run, the same place
Task Manager's "Startup apps" lists and can switch off. Linux: an XDG autostart .desktop file.
Only the current user is affected; no administrator rights are needed.
"""
from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

NAME = "TalkAway"
OLD_NAME = "OfflineTranslator"  # an entry from before the new name counts, and is replaced
OLD_NAME_LINUX = "offline-translator"
ARGS = ["--no-browser", "--background"]
_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def _starter() -> Path | None:
    """The app's own starter in this environment (the venv the app runs from)."""
    if sys.platform == "win32":
        exe = Path(sys.prefix) / "Scripts" / "talkaway-gui.exe"
    else:
        exe = Path(sys.prefix) / "bin" / "talkaway"
    return exe if exe.exists() else None


def _desktop_file(name: str = "talkaway") -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "autostart" / f"{name}.desktop"


def supported() -> bool:
    return _starter() is not None and (sys.platform == "win32" or sys.platform.startswith("linux"))


def enabled() -> bool:
    if sys.platform == "win32":
        import winreg

        for name in (NAME, OLD_NAME):
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY) as k:
                    winreg.QueryValueEx(k, name)
                return True
            except OSError:
                pass
        return False
    return _desktop_file().exists() or _desktop_file(OLD_NAME_LINUX).exists()


def set_enabled(on: bool) -> None:
    exe = _starter()
    if on and exe is None:
        raise RuntimeError("The app starter was not found, so it cannot start with the computer.")
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
            if on:
                cmd = " ".join([f'"{exe}"', *ARGS])
                winreg.SetValueEx(k, NAME, 0, winreg.REG_SZ, cmd)
            for name in (OLD_NAME,) if on else (NAME, OLD_NAME):
                try:
                    winreg.DeleteValue(k, name)
                except FileNotFoundError:
                    pass
        return
    _desktop_file(OLD_NAME_LINUX).unlink(missing_ok=True)
    f = _desktop_file()
    if on:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(
            "[Desktop Entry]\nType=Application\nName=TalkAway\n"
            f"Exec={shlex.join([str(exe), *ARGS])}\n"
            "Comment=Offline speech translator, in the background\nX-GNOME-Autostart-enabled=true\n",
            encoding="utf-8",
        )
    else:
        f.unlink(missing_ok=True)
