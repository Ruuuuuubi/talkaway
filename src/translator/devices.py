"""Sound devices by name, for Call Mode (PortAudio through sounddevice).

On Windows only the WASAPI devices are listed: the same device also shows up under MME,
DirectSound and WDM-KS, and WASAPI has the lowest delay. Elsewhere the default host API is used.
A device is stored in the config by its name, because PortAudio's numbers change when a
device is plugged in or out. None means the system default.
"""
from __future__ import annotations

import sys

# Names that mean "what this computer plays", not a microphone. Feeding such a source back to the
# same speakers would loop, so Call Mode treats it with care (see call.py).
LOOPBACK_WORDS = ("loop", "stereo mix", "what u hear", "monitor of")


# Virtual microphones that come with common software. The first part of each pair is the output
# the translator plays into; the call app then uses the matching microphone (second part).
VIRTUAL_CABLES = (
    ("CABLE Input", "CABLE Output"),  # VB-CABLE
    ("VoiceMeeter Input", "VoiceMeeter Output"),
    ("Steam Streaming Microphone", "Steam Streaming Microphone"),  # installed with Steam
    ("BlackHole", "BlackHole"),  # Mac
)


def suggest(inputs: list[str], outputs: list[str], channels: dict[str, int] | None = None) -> dict:
    """Best guesses for the two Call Mode devices that have no default, with the microphone name the
    call app should use. Empty when nothing suitable is installed."""
    out: dict = {}
    for play, mic in VIRTUAL_CABLES:
        o = next((n for n in outputs if play.lower() in n.lower()), None)
        m = next((n for n in inputs if mic.lower() in n.lower()), None)
        if o and m:
            out["send"], out["call_app_mic"] = o, m
            break
    loops = [n for n in inputs if is_loopback(n) and n != out.get("call_app_mic")]
    # A stereo loopback hears both sides of the sound; a single channel may miss half of it.
    loop = max(loops, key=lambda n: (channels or {}).get(n, 1), default=None)
    if loop:
        out["their"] = loop
    return out


def _hostapi() -> int:
    import sounddevice as sd

    if sys.platform == "win32":
        for i, h in enumerate(sd.query_hostapis()):
            if "WASAPI" in h["name"]:
                return i
    return sd.default.hostapi if sd.default.hostapi >= 0 else 0


def listing() -> dict:
    """Input and output device names, plus the defaults, for the Options page."""
    try:
        import sounddevice as sd

        api = _hostapi()
        devs = [d for d in sd.query_devices() if d["hostapi"] == api]
        h = sd.query_hostapis(api)
        name = lambda i: sd.query_devices(i)["name"] if i is not None and i >= 0 else None  # noqa: E731
        inputs = [d["name"] for d in devs if d["max_input_channels"] > 0]
        outputs = [d["name"] for d in devs if d["max_output_channels"] > 0]
        return {
            "inputs": inputs,
            "outputs": outputs,
            "suggested": suggest(inputs, outputs, {d["name"]: d["max_input_channels"] for d in devs}),
            "default_input": name(h.get("default_input_device")),
            "default_output": name(h.get("default_output_device")),
            "ok": True,
        }
    except Exception as e:  # noqa: BLE001 - no sound system: the page says why
        return {"inputs": [], "outputs": [], "default_input": None, "default_output": None,
                "ok": False, "error": f"{type(e).__name__}: {e}"}


def find(name: str | None, kind: str) -> int | None:
    """PortAudio index of the named device ("input" or "output"); None = the default device.
    Raises LookupError if a named device is not there (unplugged)."""
    import sounddevice as sd

    api = _hostapi()
    h = sd.query_hostapis(api)
    if not name:
        i = h.get(f"default_{kind}_device")
        return i if i is not None and i >= 0 else None
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(sd.query_devices()):
        if d["hostapi"] == api and d[key] > 0 and d["name"] == name:
            return i
    raise LookupError(f"The sound device '{name}' was not found. Is it plugged in?")


def is_loopback(name: str | None) -> bool:
    return bool(name) and any(w in name.lower() for w in LOOPBACK_WORDS)


def resample(x, src: int, dst: int):
    """Linear resample between any two rates (speech quality is enough here)."""
    import numpy as np

    if src == dst or len(x) == 0:
        return np.asarray(x, dtype=np.float32)
    n = max(1, int(round(len(x) * dst / src)))
    return np.interp(np.linspace(0, len(x), n, endpoint=False), np.arange(len(x)), x).astype(np.float32)
