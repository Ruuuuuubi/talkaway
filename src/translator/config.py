"""User configuration, saved as JSON so later launches skip the first-run wizard."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import paths


# Starter quick phrases in the user's language. Other languages start empty (edit in Settings).
DEFAULT_PHRASES = {
    "en": ["One moment please", "Yes", "No"],
    "no": ["Et øyeblikk, takk", "Ja", "Nei"],
    "sv": ["Ett ögonblick, tack", "Ja", "Nej"],
    "da": ["Et øjeblik, tak", "Ja", "Nej"],
    "de": ["Einen Moment bitte", "Ja", "Nein"],
    "fr": ["Un instant, s'il vous plaît", "Oui", "Non"],
    "es": ["Un momento, por favor", "Sí", "No"],
}


@dataclass
class AppConfig:
    # Languages use Whisper-style codes ("en", "no", "fr"). See languages.py.
    user_language: str = "en"
    target_language: str | None = None  # None = auto-detect
    voice_gender: str = "female"  # "female" | "male"
    # Which Piper locale to use for a language that has several (en -> en_GB or en_US).
    piper_locale_overrides: dict[str, str] = field(default_factory=dict)

    compute_device: str = "AUTO"  # AUTO | NPU | GPU | CPU
    whisper_model: str | None = None  # None = pick from the hardware tier
    direction_override: str | None = None  # "de>fr" = treat all speech and typing as German into French
    third_language: str = "en"  # the extra language offered in the "Who is talking" buttons
    phone_access: bool = False  # also listen on this laptop's Tailscale address, for a phone on the tailnet
    translation_model: str = "600M"  # "600M" (standard), "1.3B" (better, slower) or an added model
    custom_models: list[dict] = field(default_factory=list)  # models added by link (custom.py)
    translation_device: str = "CPU"  # "CPU" | "CUDA" (NVIDIA GPU only)
    show_quick_phrases: bool = False  # quick phrase buttons under the typing box
    rest_after_minutes: int = 5  # unload the models after this long unused (0 = never)
    keep_recordings: bool = True  # last 30 sentences as WAV files, for troubleshooting (local only)
    speak_aloud: bool = True  # False = text only, no synthesized speech

    # Piper length_scale: < 1.0 is faster, > 1.0 is slower.
    incoming_speed: float = 1.0
    outgoing_speed: float = 1.0

    # Listen mode: translate what is heard (news, a video, a talk) into your language as text.
    listen_mode: bool = False
    listen_device: str | None = None  # None = the default microphone; a loopback = this PC's sound

    # Call Mode (Phase 3): translate a call in another app. Device names; None = system default.
    call_mode: bool = False
    call_mic_device: str | None = None  # your microphone
    call_their_device: str | None = None  # the call app's sound (virtual cable or loopback input)
    call_headphones_device: str | None = None  # where you hear the other person's translation
    call_send_device: str | None = None  # the virtual microphone the call app uses

    # Call-mode mixers (Phase 3), 0.0 - 1.0
    incoming_original_volume: float = 0.15
    outgoing_self_monitor_volume: float = 0.40
    outgoing_native_passthrough: float = 0.15

    vad_threshold: float = 0.5
    custom_announcement_file: str | None = None
    quick_phrases: list[str] = field(default_factory=lambda: ["One moment please", "Yes", "No"])

    wizard_done: bool = False

    @classmethod
    def load(cls, path: Path = paths.CONFIG_FILE) -> "AppConfig":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known})

    def save(self, path: Path = paths.CONFIG_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # atomic: a crash never leaves a half-written config
