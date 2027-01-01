"""Local web app: FastAPI server, one HTML page, one WebSocket for live events.

Binds to 127.0.0.1 only. Phase 5 exposes it to the phone through `tailscale serve`.
Audio in Local Mode plays on the laptop's speakers; the browser is only the control panel.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import threading
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import autostart, custom, models, hardware, languages, npu_env, paths, quiet, speedtest, storage, stt_fast
from .config import AppConfig
from .transcript import Transcript
from .tts import VoiceChoice, VoiceUnavailable

STATIC = Path(__file__).parent / "static"
PREVIEW_TEXT = "Hello. This is how this voice sounds."
# Changing these takes effect on the next app start. (Phone access now switches at once.)
RESTART_KEYS: set[str] = set()
CALL_KEYS = {"listen_mode", "listen_device", "call_mode", "call_mic_device", "call_their_device", "call_headphones_device", "call_send_device"}
CLOSE_GRACE_S = 5.0  # closing the last page stops listening (and the app) after this long


class EventBus:
    """Thread-safe fan-out from worker threads to all connected WebSockets."""

    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[WebSocket] = set()

    def emit(self, kind: str, payload: dict | None = None) -> None:
        if not self.loop:
            return
        msg = json.dumps({"type": kind, **(payload or {})}, ensure_ascii=False)
        self.loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._send(msg)))

    async def _send(self, msg: str) -> None:
        for ws in list(self.clients):
            try:
                await ws.send_text(msg)
            except Exception:  # noqa: BLE001 - a closed tab must not break the others
                self.clients.discard(ws)


class AppState:
    def __init__(self, config: AppConfig):
        self.config = config
        self.bus = EventBus()
        self.transcript = Transcript()
        self.report = hardware.probe(config.compute_device)
        custom.register_all(config, self.report.gpu_backend)
        self.engine = None
        self.live = None
        self.engine_status = "not_loaded"  # not_loaded | loading | ready | resting | error
        self.last_used = time.monotonic()  # resting starts this long after the last use
        self.engine_message = ""
        self.wake_s: float | None = None  # how long loading the models took last time on this computer
        self.restart_required = False
        self.switching = False  # a speech model is being loaded
        self.speed_results: dict[str, dict] = speedtest.load()  # last result per profile ("low", "high")
        self.phone_url: str | None = None  # set by main() when phone access over Tailscale is on
        self.phone_link = None  # the connected phone (phone mode), if any
        self.exit_when_closed = False  # set by main(): closing the last page stops the app
        self.background = False  # started with --background (at sign-in): never exits on page close
        self._ever_connected = False
        self._close_timer: asyncio.TimerHandle | None = None
        self._load_lock = threading.Lock()

    # -- engine lifecycle -----------------------------------------------------------------
    def load_engine_async(self) -> None:
        if self.engine_status in ("loading", "ready"):
            return
        threading.Thread(target=self._load_engine, name="engine-load", daemon=True).start()

    def _progress(self, msg: str) -> None:
        self.engine_message = msg
        self.bus.emit("progress", {"message": msg})

    def _make_live(self):
        """Face to face (LocalLive) or Call Mode (CallLive), from the config. A Call Mode device
        that is missing falls back to face to face, with the reason shown on the page."""
        from .live import LocalLive

        if self.config.listen_mode:
            try:
                from .call import ListenLive

                return ListenLive(self.engine, self.transcript, self._live_emit)
            except Exception as e:  # noqa: BLE001
                self.config.listen_mode = False
                self.config.save()
                self.bus.emit("error", {"message": f"Listen mode could not start: {e}"})
                self.bus.emit("config", {"config": asdict(self.config), "restart_required": self.restart_required})
        if self.config.call_mode:
            try:
                from .call import CallLive

                return CallLive(self.engine, self.transcript, self._live_emit)
            except Exception as e:  # noqa: BLE001
                self.config.call_mode = False  # the switch on the page goes back off
                self.config.save()
                self.bus.emit("error", {"message": f"Call Mode could not start: {e}"})
                self.bus.emit("config", {"config": asdict(self.config), "restart_required": self.restart_required})
        return LocalLive(self.engine, self.transcript, self._live_emit)

    def switch_live(self) -> None:
        """Mid-call switch (Phase 4): change between face to face and Call Mode, or change a call
        device, without stopping. Listening carries on and the last 10 seconds are kept."""
        old = self.live
        if old is None or self.engine is None:
            return
        was = old.listening
        old.stop()
        new = self._make_live()
        new.ring.copy_from(old.ring)
        if hasattr(old, "ring_them") and hasattr(new, "ring_them"):
            new.ring_them.copy_from(old.ring_them)
        self.live = new
        if was:
            try:
                new.start()
            except Exception as e:  # noqa: BLE001 - a device is missing: say so, stay stopped
                self.bus.emit("error", {"message": f"Could not start listening: {e}"})
        self.bus.emit("state", {"state": new.state})
        self.bus.emit("mode", {"mode": getattr(new, "mode", "local"), "listening": new.listening})

    def _load_engine(self) -> None:
        from .engine import Engine
        from .live import LocalLive

        with self._load_lock:
            self.engine_status = "loading"
            self.bus.emit("engine", {"status": "loading"})
            t0 = time.monotonic()
            try:
                first_npu = " The first start on the NPU compiles the model once (about 40 s)." \
                    if self.report.device == "NPU" else ""
                self._progress(f"Loading speech recognition on {self.report.device}.{first_npu}")
                self.engine = Engine(self.config, self.report, progress=self._progress)
                self.engine.on_speech_change = lambda: self.bus.emit("speech", {})
                self._progress("Loading voices")
                for lang in filter(None, {self.config.user_language, self.config.target_language}):
                    try:
                        self.engine.voices.preload(self.engine.voice_for(lang))
                    except VoiceUnavailable:
                        pass
                self.live = self._make_live()
                self.wake_s = round(time.monotonic() - t0, 1)
                self.engine_status = "ready"
                self.engine_message = ""
            except Exception as e:  # noqa: BLE001 - shown in the UI with the reason
                self.engine_status = "error"
                self.engine_message = f"{type(e).__name__}: {e}"
            self.bus.emit("engine", {"status": self.engine_status, "message": self.engine_message,
                                     "hardware": asdict(self.report)})

    # -- resting ----------------------------------------------------------------------------
    def touch(self) -> None:
        self.last_used = time.monotonic()

    def _live_emit(self, kind: str, data: dict) -> None:
        if kind in ("state", "entry"):
            self.touch()  # listening, speaking and translating all count as use
        self.bus.emit(kind, data)

    def rest(self, reason: str) -> bool:
        """Unload the models if nothing is happening. Returns True if it rested."""
        with self._load_lock:
            live = self.live
            if self.engine_status != "ready" or self.switching:
                return False
            if live and (live.listening or live.state != "idle" or not live._jobs.empty()):
                return False
            self.engine.rest()
            self.engine_status = "resting"
            self.engine_message = ""
        print(f"Resting: models unloaded ({reason}). Tap the big button to load them again.", flush=True)
        self.bus.emit("engine", {"status": "resting"})
        return True

    def wake(self) -> None:
        with self._load_lock:
            if self.engine_status != "resting":
                return
            self.engine_status = "loading"
            self.bus.emit("engine", {"status": "loading"})
            t0 = time.monotonic()
            try:
                self._progress(f"Loading the translator on {self.report.device}")
                self.engine.wake()
                for lang in filter(None, {self.config.user_language, self.config.target_language}):
                    try:
                        self.engine.voices.preload(self.engine.voice_for(lang))
                    except VoiceUnavailable:
                        pass
                self.engine_status = "ready"
                self.engine_message = ""
            except Exception as e:  # noqa: BLE001
                self.engine_status = "error"
                self.engine_message = f"{type(e).__name__}: {e}"
            self.touch()
            self.wake_s = round(time.monotonic() - t0, 1)
            print(f"Loaded again in {time.monotonic() - t0:.1f} s.", flush=True)
        self.bus.emit("engine", {"status": self.engine_status, "message": self.engine_message,
                                 "hardware": asdict(self.report)})

    def idle_watch(self) -> None:
        """Background loop: rest after `rest_after_minutes` without use (0 = never)."""
        while True:
            time.sleep(15)
            minutes = self.config.rest_after_minutes or 0
            if minutes > 0 and self.engine_status == "ready" and time.monotonic() - self.last_used > minutes * 60:
                self.rest(f"unused for {minutes} minutes")

    async def ensure_engine(self):
        """The engine, loading it first if it is resting. Every action that needs the models uses this."""
        if self.engine_status == "resting":
            await asyncio.to_thread(self.wake)
        if self.engine_status != "ready":
            raise HTTPException(409, "The translator is still loading." if self.engine_status == "loading"
                                else f"The translator could not start: {self.engine_message}")
        self.touch()
        return self.engine

    def shutdown(self) -> None:
        """Stop the microphone, then end the process (SIGTERM: no Ctrl+C confirmation)."""
        if self.live:
            self.live.stop()
        os.kill(os.getpid(), signal.SIGTERM)

    def page_closed_check(self) -> None:
        """Runs a few seconds after the last page disconnected (a reload reconnects sooner)."""
        self._close_timer = None
        if self.bus.clients:
            return
        if self.live and self.live.listening:
            self.live.stop()
        if self.exit_when_closed:
            print("The page was closed, so TalkAway stopped.", flush=True)
            self.shutdown()

    def require_engine(self):
        if self.engine_status != "ready":
            raise HTTPException(409, "The translator is still loading.")
        return self.engine


def _catalogue(state: AppState, query: str) -> list[dict]:
    """Searchable voice list: languages with a downloaded voice first."""
    from .tts import VoiceManager

    vm = state.engine.voices if state.engine else VoiceManager()
    gender = state.config.voice_gender
    by_locale: dict[str, list[str]] = {}
    for lang in languages.LANGUAGES.values():
        for loc in lang.piper:
            by_locale.setdefault(loc, []).append(lang.code)
    rows = []
    q = query.strip().lower()
    for loc, entry in vm.catalog.locales.items():
        codes = by_locale.get(loc, [])
        if q and not (q in entry["name"].lower() or q in loc.lower() or any(q == c for c in codes)):
            continue
        voices = []
        for g in ("female", "male", "unknown_gender"):
            if g in entry:
                v = entry[g]
                ch = VoiceChoice(loc, v["voice"], v["onnx"], v.get("speaker"), g.replace("_gender", ""),
                                 v["gender_source"])
                voices.append({"gender": ch.gender, "voice": ch.voice, "gender_source": ch.gender_source,
                               "downloaded": vm.is_downloaded(ch)})
        rows.append({"locale": loc, "name": entry["name"], "languages": codes, "voices": voices,
                     "downloaded": any(v["downloaded"] for v in voices),
                     "preferred_gender_available": any(v["gender"] == gender for v in voices)})
    rows.sort(key=lambda r: (not r["downloaded"], r["name"]))
    return rows


def _find_choice(state: AppState, locale: str, gender: str) -> VoiceChoice:
    from .tts import VoiceCatalog

    cat = state.engine.voices.catalog if state.engine else VoiceCatalog()
    entry = cat.locales.get(locale)
    key = gender if gender in ("female", "male") else "unknown_gender"
    if not entry or key not in entry:
        raise HTTPException(404, f"No {gender} voice for {locale}")
    v = entry[key]
    return VoiceChoice(locale, v["voice"], v["onnx"], v.get("speaker"), gender, v["gender_source"])


def create_app(config: AppConfig | None = None, autoload: bool = True, url: str | None = None,
               open_browser: bool = False) -> FastAPI:
    state = AppState(config or AppConfig.load())
    from . import downloads

    downloads.emit = state.bus.emit  # model and voice downloads show a progress bar
    app = FastAPI(title="TalkAway", docs_url=None, redoc_url=None, telemetry=quiet.FASTAPI)
    app.state.s = state

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        # Any web page can send requests to localhost. Refuse writes from other origins.
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            host = request.headers.get("host", "")
            if not _same_origin(request.headers):
                return JSONResponse({"detail": "Cross-origin request refused"}, status_code=403)
        response = await call_next(request)
        if request.url.path in ("/", "/subtitles") or request.url.path.startswith("/static/"):
            # Ask the browser to check for a newer page after an update (a cheap ETag check),
            # instead of showing an old style sheet or script next to new server code.
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.on_event("startup")
    async def _startup():
        state.bus.loop = asyncio.get_running_loop()
        if autoload and state.config.wizard_done:
            state.load_engine_async()
        threading.Thread(target=state.idle_watch, name="idle-watch", daemon=True).start()
        if url:
            # Printed only once the server is really listening.
            print(f"\nTranslator is running: {url}\n"
                  + ("To stop it: press Quit on the page.\n" if state.config.phone_access else
                     "To stop it: press Quit on the page, or close the page.\n") +
                  "Keep this window open while you use it.\n", flush=True)
            if open_browser:
                threading.Thread(target=_open_browser, args=(url,), daemon=True).start()

    # -- page -----------------------------------------------------------------------------
    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # -- state and config -----------------------------------------------------------------
    @app.get("/api/state")
    async def get_state():
        live = state.live
        return {
            "config": asdict(state.config),
            "hardware": asdict(state.report),
            "engine": {"status": state.engine_status, "message": state.engine_message, "wake_s": state.wake_s},
            "live": {"listening": bool(live and live.listening), "state": live.state if live else "idle",
                     "mode": getattr(live, "mode", "local") if live else "local"},
            "auto_target": state.engine.auto_target if state.engine else None,
            "restart_required": state.restart_required,
            "languages": [{"code": l.code, "name": l.name, "voice": bool(l.piper), "whisper": l.whisper,
                           "translate": bool(l.nllb), "locales": list(l.piper)}
                          for l in sorted(languages.LANGUAGES.values(), key=lambda l: l.name)],
            "models": [{"repo": repo, "label": m["label"], "device": hardware.device_for(repo, state.report.devices)
                        if not m.get("fast") else "GPU" if hardware.fast_on_gpu(repo, state.report) else "CPU",
                        "languages": sorted(languages.name(c) for c in stt_fast.LANGUAGES[repo]) if m.get("fast") else None,
                        "added": bool(m.get("custom"))}
                       for repo, m in hardware.MODELS.items()],
            # Options: where each step can run on this computer. The first entry is the suggestion.
            "speech_devices": [{"id": d, "label": f"{d}: {name.strip()}" if d != "CPU" else f"CPU: {name.strip()}"}
                               for d, name in state.report.devices.items()],
            "translation_devices": state.report.translation_devices,
            "best_model": hardware.best_speech_model(state.report.device, state.config.user_language,
                                                     state.config.target_language, hardware.roomy_card(state.report)),
            "best_translation": hardware.best_translation_model(state.report.device, state.report.ram_gb),
            "phone_url": state.phone_url,
            "translation_models": {k: models.is_downloaded(v) for k, v in models.NLLB_MODELS.items()},
            "estimates": {
                "speech": {repo: {"gb": models.memory_estimate_gb(f), "downloaded": models.is_downloaded(f),
                                  "mb": round(models.size_mb(f))}
                           for repo in hardware.MODELS
                           for f in [hardware.files_repo(repo, state.report.device, state.report.gpu_backend)]},
                "translation": {k: {"gb": models.memory_estimate_gb(v), "downloaded": models.is_downloaded(v),
                                    "mb": round(models.size_mb(v))} for k, v in models.NLLB_MODELS.items()},
                "speed_tests": {k: {kk: vv for kk, vv in speedtest.plan(k, state.config, state.report).items()
                                    if not kk.startswith("_")} for k in ("low", "high")},
            },
            "speed_results": state.speed_results,
            "phone_connected": bool(state.live and state.live.phone_connected),
            "speech": {
                "model": state.engine.speech_model if state.engine else
                         state.config.whisper_model or state.report.whisper_model,
                "auto": state.config.whisper_model is None,
                "whisper": state.report.whisper_model,  # finds the language, and writes the other languages
                "loading": next((m.repo for m in ((state.engine.fast, state.engine.tiny) if state.engine else ())
                                 if m and not m.ready and not m.closed), None),
                # TinyASR beside another newer model: the languages that it writes
                "tiny": sorted(languages.name(c) for c in state.engine.tiny.languages) if state.engine and state.engine.tiny_ready else [],
                "tiny_hears": bool(state.engine and state.engine._tiny_hears()),  # it also finds the language
                "device": state.engine.fast.device if state.engine and state.engine.fast_ready else
                          "CPU" if state.engine and state.engine.tiny_ready else state.report.device,
                "probe_device": state.engine.prober.device if state.engine and state.engine.prober else None,
                "switching": state.switching,
            },
        }

    @app.get("/api/autostart")
    async def get_autostart():
        return {"supported": autostart.supported(), "enabled": autostart.enabled(),
                "windows": os.name == "nt"}

    @app.post("/api/autostart")
    async def set_autostart(body: dict[str, Any]):
        try:
            autostart.set_enabled(bool(body.get("on")))
        except (OSError, RuntimeError) as e:
            raise HTTPException(500, f"Could not change the start setting: {e}") from e
        return await get_autostart()

    @app.post("/api/config")
    async def set_config(patch: dict[str, Any]):
        known = {f.name for f in fields(AppConfig)}
        bad = set(patch) - (known - {"custom_models"})  # added models go through their own check
        if bad:
            raise HTTPException(400, f"Unknown settings: {sorted(bad)}")
        for k, v in patch.items():
            if k in ("user_language", "target_language", "third_language") and v:
                languages.get(v)
            if k == "direction_override" and v:
                src, _, tgt = str(v).partition(">")
                if not src or not tgt:
                    raise HTTPException(400, "direction_override must look like 'de>fr'")
                languages.get(src), languages.get(tgt)
            setattr(state.config, k, v)
        # One mode at a time: switching one on switches the other off.
        if patch.get("listen_mode"):
            state.config.call_mode = False
        if patch.get("call_mode"):
            state.config.listen_mode = False
        if ({"user_language", "target_language"} & set(patch)) and "direction_override" not in patch:
            state.config.direction_override = None  # a fixed direction for the old pair makes no sense
        state.config.save()
        if set(patch) & RESTART_KEYS:
            state.restart_required = True
        if state.live and "vad_threshold" in patch:
            state.live.segmenter.cfg.threshold = float(patch["vad_threshold"])
        if state.engine and "target_language" in patch:
            state.engine.auto_target = None
        if state.engine and {"user_language", "target_language"} & set(patch):
            await asyncio.to_thread(state.engine.follow_languages)
        if "phone_access" in patch:
            await asyncio.to_thread(set_phone_access, state, bool(patch["phone_access"]))
        if CALL_KEYS & set(patch) and state.live is not None and state.engine_status == "ready":
            if state.live.phone_connected and (state.config.call_mode or state.config.listen_mode):
                state.config.call_mode = state.config.listen_mode = False
                state.config.save()
                raise HTTPException(409, "The phone is connected. Disconnect it first.")
            await asyncio.to_thread(state.switch_live)
        if "compute_device" in patch:
            state.report = hardware.probe(state.config.compute_device)
            if state.engine and not state.engine.resting:
                _background_switch(state, "Moving speech recognition to the "
                                   f"{state.report.device}", lambda: state.engine.switch_device(state.report))
            elif state.engine:
                state.engine.report = state.report
        if "translation_device" in patch and state.engine and not state.engine.resting:
            _background_switch(state, f"Moving translation to the {patch['translation_device']}",
                               lambda: state.engine.switch_translation_device(patch["translation_device"]))
        state.bus.emit("config", {"config": asdict(state.config), "restart_required": state.restart_required})
        return {"ok": True, "restart_required": state.restart_required}

    @app.get("/api/phone/status")
    async def get_phone_status():
        return await asyncio.to_thread(phone_status, state)

    @app.post("/api/hardware/recheck")
    async def recheck():
        state.report = hardware.probe(state.config.compute_device)
        return asdict(state.report)

    @app.post("/api/setup/finish")
    async def finish_setup(body: dict[str, Any]):
        for k in ("user_language", "voice_gender", "target_language"):
            if k in body:
                value = body[k]
                setattr(state.config, k, (value or None) if k == "target_language" else value)
        languages.get(state.config.user_language)
        from .config import DEFAULT_PHRASES

        if state.config.quick_phrases == DEFAULT_PHRASES["en"]:
            state.config.quick_phrases = list(DEFAULT_PHRASES.get(state.config.user_language, []))
        if not state.config.wizard_done:  # the first setup picks the models; later changes are the user's
            state.config.translation_model = hardware.best_translation_model(state.report.device, state.report.ram_gb)
        state.config.wizard_done = True
        state.config.save()
        if state.engine:
            await asyncio.to_thread(state.engine.follow_languages)
        state.load_engine_async()
        return {"ok": True}

    # -- live controls --------------------------------------------------------------------
    @app.post("/api/toggle")
    async def toggle(body: dict[str, Any]):
        if not body.get("on") and state.engine_status == "resting":
            return {"listening": False}  # switching off must not load the models
        await state.ensure_engine()
        if body.get("on"):
            try:
                state.live.start()
            except Exception as e:  # noqa: BLE001 - no microphone, unplugged, or not allowed
                state.live.stop()
                raise HTTPException(409, _no_sound(e)) from e
        else:
            state.live.stop()
        return {"listening": state.live.listening}

    @app.get("/subtitles")
    async def subtitles():
        return FileResponse(STATIC / "subtitles.html")

    @app.get("/api/audio-devices")
    async def audio_devices():
        from . import devices

        return await asyncio.to_thread(devices.listing)

    @app.post("/api/replay")
    async def replay(body: dict[str, Any] | None = None):
        """Phase 4: translate the last 10 seconds again, with the languages chosen now."""
        state.require_engine()
        n = await asyncio.to_thread(state.live.replay)
        return {"sentences": n}

    @app.post("/api/redo")
    async def redo(body: dict[str, Any]):
        await state.ensure_engine()
        try:
            lang = state.live.redo(int(body["id"]))
        except KeyError as e:
            raise HTTPException(409, str(e).strip("'\""))
        return {"ok": True, "as": lang}

    @app.post("/api/say-again")
    async def say_again(body: dict[str, Any]):
        """Speak a translation from the transcript once more."""
        await state.ensure_engine()
        try:
            state.live.say_again(int(body["id"]))
        except KeyError as e:
            raise HTTPException(409, str(e).strip("'\""))
        return {"ok": True}

    @app.post("/api/translation-model")
    async def switch_translation(body: dict[str, Any]):
        eng = await state.ensure_engine()
        size = body.get("size")
        if size not in models.NLLB_MODELS:
            raise HTTPException(400, "Unknown translation model")
        if state.switching:
            raise HTTPException(409, "A model is already loading.")
        state.switching = True

        def run():
            first = size == "1.3B" and not models.is_downloaded(models.NLLB_LARGE_REPO)
            state.bus.emit("progress", {"message": "Downloading the larger translation model (1.4 GB) the first time"
                                        if first else "Loading the translation model"})
            try:
                eng.switch_translator(size)
                state.config.save()
            except Exception as e:  # noqa: BLE001
                state.bus.emit("error", {"message": f"Could not load the translation model: {e}"})
            finally:
                state.switching = False
                state.bus.emit("speech", {})

        threading.Thread(target=run, daemon=True).start()
        return {"ok": True}

    @app.post("/api/rest")
    async def rest_now():
        ok = await asyncio.to_thread(state.rest, "Rest now was pressed")
        if not ok:
            raise HTTPException(409, "Stop listening first, then rest.")
        return {"ok": True}

    @app.post("/api/load")
    async def load_now():
        await state.ensure_engine()
        return {"ok": True}

    @app.post("/api/quit")
    async def quit_app():
        asyncio.get_running_loop().call_later(0.3, state.shutdown)
        return {"ok": True}

    @app.on_event("shutdown")
    async def _shutdown():
        if state.live:
            state.live.stop()
        if state.engine:
            state.engine._drop_fast()
            state.engine._drop_tiny()
        state.phone_closing = True  # the watch must not start the helper again now
        with _phone_lock:
            helper = getattr(state, "tailscale_proc", None)
        if helper and helper.poll() is None:
            helper.terminate()  # the phone address goes away with the app
        if url:
            print("The translator has stopped. You can close this window.", flush=True)

    @app.post("/api/panic")
    async def panic():
        if state.live:
            state.live.panic()
        return {"ok": True}

    @app.post("/api/speak")
    async def speak(body: dict[str, Any]):
        await state.ensure_engine()
        text = str(body.get("text", "")).strip()
        if not text:
            raise HTTPException(400, "Type something to speak.")
        state.live.say(text)
        return {"ok": True}

    @app.post("/api/translate-preview")
    async def translate_preview(body: dict[str, Any]):
        """What the quick phrases will say in the current target language, before speaking.
        Never wakes a resting translator (the page asks for this on every load)."""
        if state.engine_status == "resting":
            return {"target": None, "items": [{"text": x, "translated": "", "method": "none"}
                                              for x in body.get("texts", [])[:20]]}
        eng = await state.ensure_engine()
        tgt = eng.target
        user = state.config.user_language
        out = []
        for text in body.get("texts", [])[:20]:
            if not tgt or languages.same(tgt, user):
                out.append({"text": text, "translated": text, "method": "none"})
                continue
            tl = await asyncio.to_thread(eng.translator.translate, text, user, tgt)
            out.append({"text": text, "translated": tl.text, "method": tl.method})
        return {"target": tgt, "items": out}

    @app.post("/api/announce")
    async def announce(body: dict[str, Any] | None = None):
        eng = await state.ensure_engine()
        lang = (body or {}).get("lang") or eng.target
        if not lang:
            raise HTTPException(409, "Choose the other language at the top first.")
        languages.get(lang)
        custom = state.config.custom_announcement_file

        def run():
            try:
                if custom:
                    import numpy as np
                    import soundfile as sf

                    data, rate = sf.read(custom, dtype="int16", always_2d=True)
                    audio = data.mean(axis=1).astype(np.int16)
                else:
                    audio, rate = eng.announcement(lang)
                state.live.play_audio(audio, rate)
            except Exception as e:  # noqa: BLE001
                state.bus.emit("error", {"message": f"Announcement failed: {e}"})

        threading.Thread(target=run, daemon=True).start()
        return {"ok": True, "lang": lang}

    @app.post("/api/model")
    async def switch_model(body: dict[str, Any]):
        eng = await state.ensure_engine()
        repo = body.get("repo")
        if repo != "auto" and repo not in hardware.MODELS:
            raise HTTPException(400, "Unknown speech model")
        if state.switching:
            raise HTTPException(409, "A speech model is already loading.")
        state.switching = True
        was_listening = bool(state.live and state.live.listening)

        def run():
            label = "the best model for your languages" if repo == "auto" else hardware.MODELS[repo]["label"]
            state.bus.emit("progress", {"message": f"Loading {label}. The first time takes up to a minute."})
            try:
                if was_listening:
                    state.live.stop()
                eng.switch_model(None if repo == "auto" else repo)
                state.config.save()
                if was_listening:
                    state.live.start()
            except Exception as e:  # noqa: BLE001
                state.bus.emit("error", {"message": f"Could not load {label}: {e}"})
            finally:
                state.switching = False
                state.bus.emit("speech", {})

        threading.Thread(target=run, daemon=True).start()
        return {"ok": True}

    # -- models added by link -----------------------------------------------------------------
    @app.post("/api/custom-model/check")
    async def custom_check(body: dict[str, Any]):
        """What a Hugging Face link leads to, before anything is downloaded."""
        try:
            found = await asyncio.to_thread(custom.inspect, str(body.get("link", "")), state.report.gpu_backend)
        except custom.NotUsable as e:
            raise HTTPException(400, str(e))
        return {k: found[k] for k in ("repo", "kind", "use", "mb", "licence")}

    @app.post("/api/custom-model/add")
    async def custom_add(body: dict[str, Any]):
        if state.switching:
            raise HTTPException(409, "A model is already loading.")
        link = str(body.get("link", ""))
        try:
            custom.parse(link)
        except custom.NotUsable as e:
            raise HTTPException(400, str(e))
        state.switching = True

        def run():
            try:
                entry = custom.add(link, state.config, state.report.gpu_backend,
                                   lambda m: state.bus.emit("progress", {"message": m}))
                state.bus.emit("custom-model", {"added": entry["repo"], "use": entry["use"]})
            except Exception as e:  # noqa: BLE001 - shown on the page with the reason
                state.bus.emit("custom-model", {"error": str(e)})
            finally:
                state.switching = False
                state.bus.emit("progress", {"message": ""})
                state.bus.emit("speech", {})

        threading.Thread(target=run, name="custom-model", daemon=True).start()
        return {"ok": True}

    # -- speed test and storage ------------------------------------------------------------
    @app.post("/api/speedtest")
    async def speed_test(body: dict[str, Any]):
        profile = body.get("profile")
        if profile not in ("low", "high"):
            raise HTTPException(400, "Unknown profile")
        if state.switching or state.engine_status == "loading":
            raise HTTPException(409, "Wait until the translator has finished loading.")
        if state.live and state.live.listening:
            raise HTTPException(409, "Switch off translation before the speed test.")
        try:
            speedtest.plan(profile, state.config, state.report)
        except ValueError as e:
            raise HTTPException(400, str(e))
        state.switching = True

        def run():
            # Unload the translator first, so the memory measured is the test's own.
            was_ready = state.engine_status == "ready"
            if was_ready:
                state.switching = False
                state.rest("speed test")
                state.switching = True
            try:
                res = speedtest.run(profile, state.config, state.report,
                                    lambda m: state.bus.emit("speedtest", {"progress": m}))
                state.speed_results[profile] = res
                speedtest.save(state.speed_results)
                state.bus.emit("speedtest", {"result": res})
            except Exception as e:  # noqa: BLE001
                state.bus.emit("speedtest", {"error": str(e)})
            finally:
                state.switching = False
            if was_ready:
                state.wake()

        threading.Thread(target=run, name="speedtest", daemon=True).start()
        return {"ok": True}

    @app.get("/api/storage")
    async def storage_report():
        return await asyncio.to_thread(storage.report, state.config, state.report)

    @app.post("/api/storage/delete")
    async def storage_delete(body: dict[str, Any]):
        try:
            freed = await asyncio.to_thread(storage.delete, str(body.get("id", "")), state.config, state.report)
        except ValueError as e:
            raise HTTPException(400, str(e))
        state.bus.emit("speech", {})  # download flags and estimates change
        return {"ok": True, "freed": freed}

    # -- transcript -----------------------------------------------------------------------
    @app.get("/api/transcript")
    async def transcript_entries():
        return [e.to_dict() for e in state.transcript.entries()]

    @app.get("/api/transcript/{kind}")
    async def transcript_export(kind: str, fmt: str = "txt", download: bool = False):
        md = fmt == "md"
        if kind == "full":
            text = state.transcript.full_log(md)
        elif kind == "user":
            text = state.transcript.user_log(state.config.user_language, md)
        else:
            raise HTTPException(404, "Unknown log")
        headers = {}
        if download:
            name = f"transcript-{kind}-{state.transcript.started:%Y%m%d-%H%M}.{fmt}"
            headers["Content-Disposition"] = f'attachment; filename="{name}"'
        return PlainTextResponse(text, headers=headers, media_type="text/markdown" if md else "text/plain")

    @app.post("/api/transcript/clear")
    async def transcript_clear():
        state.transcript.clear()
        state.bus.emit("cleared", {})
        return {"ok": True}

    # -- voice catalogue ------------------------------------------------------------------
    @app.get("/api/voices")
    async def voices(q: str = ""):
        return _catalogue(state, q)

    @app.post("/api/voices/download")
    async def voice_download(body: dict[str, Any]):
        choice = _find_choice(state, body["locale"], body["gender"])
        vm = state.engine.voices if state.engine else None

        def run():
            from .tts import VoiceManager

            try:
                (vm or VoiceManager()).download(choice)
                state.bus.emit("voices", {"downloaded": choice.voice})
            except Exception as e:  # noqa: BLE001
                state.bus.emit("error", {"message": f"Download of {choice.voice} failed: {e}"})

        threading.Thread(target=run, daemon=True).start()
        return {"ok": True}

    @app.post("/api/voices/delete")
    async def voice_delete(body: dict[str, Any]):
        from .tts import VoiceManager

        choice = _find_choice(state, body["locale"], body["gender"])
        (state.engine.voices if state.engine else VoiceManager()).delete(choice)
        return {"ok": True}

    @app.post("/api/voices/preview")
    async def voice_preview(body: dict[str, Any]):
        eng = await state.ensure_engine()
        choice = _find_choice(state, body["locale"], body["gender"])
        lang = next((l.code for l in languages.LANGUAGES.values() if body["locale"] in l.piper), "en")

        def run():
            try:
                text = eng.translator.translate(PREVIEW_TEXT, "en", lang).text
                audio, rate, _ = eng.voices.synthesize(text, choice, 1.0)
                state.live.play_audio(audio, rate)
                state.bus.emit("voices", {"downloaded": choice.voice})
            except Exception as e:  # noqa: BLE001
                state.bus.emit("error", {"message": f"Preview failed: {e}"})

        threading.Thread(target=run, daemon=True).start()
        return {"ok": True}

    # -- events ---------------------------------------------------------------------------
    @app.websocket("/ws/phone")
    async def ws_phone(socket: WebSocket):
        """Phone mode: binary messages are microphone audio (16 kHz int16); JSON text messages
        confirm playback. Only one phone at a time; a new one replaces the old one."""
        if not _same_origin(socket.headers):
            await socket.close(code=1008)
            return
        if not state.live:
            await socket.close(code=1013)
            return
        await socket.accept()
        loop = asyncio.get_running_loop()
        out: asyncio.Queue = asyncio.Queue()

        def send(msg: dict) -> None:
            loop.call_soon_threadsafe(out.put_nowait, msg)

        from .phone import PhoneLink

        if getattr(state.live, "mode", "local") in ("call", "listen"):
            # The phone becomes the microphone and speaker: that is face to face, so the mode ends.
            state.config.call_mode = state.config.listen_mode = False
            state.config.save()
            await asyncio.to_thread(state.switch_live)
            state.bus.emit("config", {"config": asdict(state.config), "restart_required": state.restart_required})
        link = PhoneLink(send, state.live._on_audio)
        if state.phone_link:
            state.phone_link.close()
        state.phone_link = link
        await asyncio.to_thread(state.live.use_phone, link)
        send({"type": "mic", "on": state.live.listening})
        print("Phone connected: it is now the microphone and speaker.", flush=True)
        received = 0

        async def sender():
            while True:
                await socket.send_json(await out.get())

        task = asyncio.create_task(sender())
        try:
            while True:
                msg = await socket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    if not received:
                        print("Phone microphone audio is arriving.", flush=True)
                    received += len(msg["bytes"])
                    link.feed(msg["bytes"])
                elif msg.get("text"):
                    data = json.loads(msg["text"])
                    if data.get("type") == "played":
                        link.played(int(data.get("id", 0)))
        except WebSocketDisconnect:
            pass
        finally:
            print(f"Phone disconnected ({received / 32000:.0f} s of microphone audio received).", flush=True)
            task.cancel()
            link.close()
            if state.phone_link is link:
                state.phone_link = None
                # Not awaited: when the connection drops abruptly this task is being cancelled, and an
                # awaited cleanup would be cancelled with it, leaving the app "listening" to a gone phone.
                threading.Thread(target=state.live.use_laptop, name="phone-gone", daemon=True).start()

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        if not _same_origin(socket.headers):
            await socket.close(code=1008)
            return
        await socket.accept()
        state.bus.clients.add(socket)
        state._ever_connected = True
        if state._close_timer:
            state._close_timer.cancel()
            state._close_timer = None
        try:
            while True:
                await socket.receive_text()  # keep-alive pings from the page
        except WebSocketDisconnect:
            pass
        finally:
            state.bus.clients.discard(socket)
            if not state.bus.clients:
                state._close_timer = asyncio.get_running_loop().call_later(CLOSE_GRACE_S, state.page_closed_check)

    return app


def _background_switch(state, message: str, work) -> None:
    """Reload a model in a worker thread, pausing the microphone meanwhile; reports to the page."""
    if state.switching:
        raise HTTPException(409, "A model is already loading.")
    state.switching = True
    was_listening = bool(state.live and state.live.listening)

    def run():
        state.bus.emit("progress", {"message": f"{message}. The first time can take a minute."})
        try:
            if was_listening:
                state.live.stop()
            work()
            state.config.save()
            if was_listening:
                state.live.start()
        except Exception as e:  # noqa: BLE001
            state.bus.emit("error", {"message": f"{message} failed: {e}"})
        finally:
            state.switching = False
            state.bus.emit("speech", {})

    threading.Thread(target=run, daemon=True).start()


def _open_browser(url: str) -> None:
    """Open the page in the default browser; say so, and give a hint if it fails."""
    import shutil
    import subprocess

    print("Opening TalkAway in your browser ...", flush=True)
    opener = shutil.which("xdg-open")
    ok = False
    if opener:
        try:
            ok = subprocess.run([opener, url], timeout=15, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL).returncode == 0
        except (subprocess.SubprocessError, OSError):
            ok = False
    if not ok:
        import webbrowser

        ok = webbrowser.open(url)
    if not ok:
        print(f"Could not open the browser. Type {url} into your browser's address bar.", flush=True)


def _no_sound(e: Exception) -> str:
    """Why listening could not start, in words the user can act on."""
    if isinstance(e, LookupError):  # a device chosen for a call is gone; the text names it
        return str(e.args[0]) if e.args else "A sound device was not found."
    if "PortAudio library not found" in str(e):
        return "The sound package PortAudio is missing. Run the TalkAway install command again; it offers to install it."
    print(f"The microphone could not start: {type(e).__name__}: {e}", flush=True)
    return "The microphone could not start. Check that one is connected and that TalkAway may use it, then tap again."


def _same_origin(headers) -> bool:
    """True if there is no Origin header, or it matches the host the page was served from
    (directly, or through `tailscale serve`, which passes the original host along)."""
    origin = headers.get("origin")
    if not origin:
        return True
    o = origin.split("://", 1)[-1]
    hosts = {headers.get("host", ""), headers.get("x-forwarded-host", "")}
    return o in hosts


def _tailscale_ip() -> str | None:
    """This computer's Tailscale IPv4 address (100.x.y.z), or None if Tailscale is not up."""
    import subprocess

    from . import childproc

    exe = childproc.find("tailscale")
    if not exe:
        return None
    try:
        out = childproc.run([exe, "ip", "-4"], timeout=3).stdout.split()
    except (subprocess.SubprocessError, OSError):
        return None
    return next((ip for ip in out if ip.startswith("100.")), None)


# Fedora Workstation's default firewall zone (which applies to tailscale0) only accepts ports
# 1025-65535, so port 443 was silently blocked for the phone (2026-12-19). 8443 is allowed.
PHONE_HTTPS_PORT = 8443
TAILSCALE_LOG = paths.CACHE_DIR / "tailscale-serve.log"


_phone_lock = threading.Lock()  # one start of the helper at a time


def restart_phone_helper(state) -> bool:
    """Start the Tailscale helper again if it stopped while phone access is on. True if it runs."""
    with _phone_lock:
        helper = getattr(state, "tailscale_proc", None)
        if not state.config.phone_access or getattr(state, "phone_closing", False):
            return False
        if helper is None or helper.poll() is None:
            return helper is not None
        print(f"{time.strftime('%H:%M:%S')} The phone link stopped (code {helper.returncode}). Starting it again.",
              flush=True)
        proc, url = _tailscale_https(getattr(state, "port", 7860))
        if proc is None:  # Tailscale is off or not connected now: keep the old one, so this is tried again
            return False
        state.tailscale_proc = proc
        state.phone_url = url
    time.sleep(1.5)  # an immediate failure shows up here
    ok = proc.poll() is None
    if ok:
        print(f"{time.strftime('%H:%M:%S')} The phone link works again: {url}", flush=True)
    return ok


def watch_phone(state, every: float = 5.0, longest: float = 60.0) -> None:
    """The Tailscale helper can stop by itself while the app runs (seen 2026-12-25), and then the
    phone page is dead. Look every few seconds; after a failed start, wait longer each time."""
    wait = every
    while not getattr(state, "phone_closing", False):
        time.sleep(wait)
        helper = getattr(state, "tailscale_proc", None)
        if helper is None or helper.poll() is None:
            wait = every
            continue
        try:
            ok = restart_phone_helper(state)
        except Exception as e:  # noqa: BLE001 - the watch must survive anything
            print(f"The phone link could not start: {type(e).__name__}: {e}", flush=True)
            ok = False
        wait = every if ok else min(wait * 2, longest)


def set_phone_access(state, on: bool) -> None:
    """Start or stop the phone address while the app runs (no restart). The HTTPS address goes
    through `tailscale serve`, which forwards to 127.0.0.1, so no extra port is opened here."""
    if on:
        with _phone_lock:
            helper = getattr(state, "tailscale_proc", None)
            if helper and helper.poll() is None:
                return
            proc, url = _tailscale_https(getattr(state, "port", 7860))
            state.tailscale_proc = proc
            state.phone_url = url
        if proc is not None:
            time.sleep(1.5)  # an immediate failure ("Serve is not enabled ...") shows up in the log
        print(f"Phone: open {url} on your phone." if url else "Phone access: Tailscale HTTPS is not ready.", flush=True)
    else:
        with _phone_lock:  # if the watch starts a new helper right now, stop that one
            helper = getattr(state, "tailscale_proc", None)
            if helper and helper.poll() is None:
                helper.terminate()
            state.tailscale_proc = None
            state.phone_url = None
    # On the go the computer's page is usually closed, so with phone access the app keeps running.
    if getattr(state, "port", None):  # started by main(), not by a test
        state.exit_when_closed = not on and not state.background


def phone_status(state) -> dict:
    """Checklist for the Phone section: what is done and what is missing, in order."""
    import json as _json
    import subprocess

    from . import childproc

    out = {"installed": False, "running": False, "phone_seen": False, "phone_name": "", "dns_name": "", "https": False, "enabled": state.config.phone_access,
           "helper_running": False, "helper_error": "", "url": state.phone_url or "", "port": PHONE_HTTPS_PORT}
    exe = childproc.find("tailscale")
    out["installed"] = bool(exe)
    if exe:
        try:
            st = _json.loads(childproc.run([exe, "status", "--json"], timeout=5).stdout or "{}")
        except (subprocess.SubprocessError, OSError, ValueError):
            st = {}
        out["running"] = st.get("BackendState") == "Running"
        out["dns_name"] = (st.get("Self") or {}).get("DNSName", "").rstrip(".")
        out["https"] = bool(st.get("CertDomains"))
        # A phone on the same tailnet (Tailscale reports each device's operating system).
        phones = [x for x in (st.get("Peer") or {}).values() if str(x.get("OS", "")).lower() in ("ios", "android")]
        out["phone_seen"] = bool(phones)
        out["phone_name"] = (phones[0].get("HostName", "") if phones else "")
        if out["dns_name"] and not out["url"]:
            out["url"] = f"https://{out['dns_name']}:{PHONE_HTTPS_PORT}"
    helper = getattr(state, "tailscale_proc", None)
    out["helper_running"] = bool(helper and helper.poll() is None)
    if helper and not out["helper_running"]:
        try:
            out["helper_error"] = TAILSCALE_LOG.read_text(encoding="utf-8", errors="replace").strip()[-600:]
        except OSError:
            out["helper_error"] = "The Tailscale helper stopped."
    return out


def _tailscale_https(port: int):
    """Serve this app at https://<computer>.<tailnet>.ts.net while the app runs (the phone's browser
    only allows the microphone on HTTPS). Runs `tailscale serve` in the foreground as a child
    process that ends with the app, so nothing stays configured after the app
    stops. Returns (process, url) or (None, None)."""
    import json as _json
    import subprocess

    from . import childproc

    exe = childproc.find("tailscale")
    if not exe:
        return None, None
    try:
        st = _json.loads(childproc.run([exe, "status", "--json"], timeout=5).stdout)
    except (subprocess.SubprocessError, OSError, ValueError):
        return None, None
    name = (st.get("Self") or {}).get("DNSName", "").rstrip(".")
    if not name or not st.get("CertDomains"):
        print("Tailscale HTTPS is not enabled for this tailnet, so the phone microphone cannot work.", flush=True)
        return None, None
    proc = childproc.start_tied([exe, "serve", f"--https={PHONE_HTTPS_PORT}", f"http://127.0.0.1:{port}"],
                                log=TAILSCALE_LOG)
    return proc, f"https://{name}:{PHONE_HTTPS_PORT}"


def _listen_socket(host: str, port: int):
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if os.name == "nt":
        # On Windows SO_REUSEADDR lets a second app take the same port; this forbids it instead.
        s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    return s


def _already_running(url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"{url}/api/state", timeout=1.5) as r:
            return r.status == 200 and b'"hardware"' in r.read(2_000_000)
    except Exception:  # noqa: BLE001 - nothing there, or something else on the port
        return False


def _confirming_server(config):
    """uvicorn server where Ctrl+C must be pressed twice, so a copy attempt does not stop it."""
    import time

    import uvicorn

    class Server(uvicorn.Server):
        _last_ctrl_c = 0.0

        def handle_exit(self, sig, frame):
            if sig == signal.SIGINT and time.monotonic() - self._last_ctrl_c > 3.0:
                self._last_ctrl_c = time.monotonic()
                copy = ("select it and press Enter" if os.name == "nt" else "use Cmd+C" if sys.platform == "darwin"
                        else "use Ctrl+Shift+C")
                print("\nPress Ctrl+C again within 3 seconds to stop the translator.\n"
                      f"(To copy text in this window, {copy}.)\n", flush=True)
                return
            super().handle_exit(sig, frame)

    return Server(config)


def gui_main() -> None:
    """Start from a shortcut with no console window (also the Linux app menu and the Mac app).
    Output goes to the log file, because pythonw has no stdout: a plain print() would crash it."""
    paths.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log = open(paths.LOG_FILE, "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - lives until exit
    sys.stdout = sys.stderr = log
    print(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} start ---", flush=True)
    main()


def main() -> None:
    npu_env.ensure()
    p = argparse.ArgumentParser(description="TalkAway, the speech translator on your own computer")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--background", action="store_true",
                   help="keep running when the page is closed (used when starting at sign-in)")
    a = p.parse_args()
    import uvicorn

    paths.ensure_dirs()
    url = f"http://{a.host}:{a.port}"
    if _already_running(url):
        # A second start (for example the desktop shortcut clicked twice) just shows the page.
        print(f"The translator is already running: {url}", flush=True)
        if not a.no_browser:
            _open_browser(url)
        return
    print("Starting TalkAway ...", flush=True)
    app = create_app(url=url, open_browser=not a.no_browser)
    # On the go the laptop page is usually closed and the phone may lock its screen, so with
    # phone access on, closing pages only stops listening; Quit (or Ctrl+C twice) ends the app.
    app.state.s.background = a.background
    app.state.s.exit_when_closed = not app.state.s.config.phone_access and not a.background
    app.state.s.port = a.port
    server = _confirming_server(uvicorn.Config(app, host=a.host, port=a.port, log_level="warning"))
    sockets = [_listen_socket(a.host, a.port)]
    if app.state.s.config.phone_access:
        # Phone access: listen on the Tailscale address too. Only devices on the user's own
        # tailnet can reach it; the Wi-Fi network cannot (the app never listens on 0.0.0.0).
        ts_proc, https_url = _tailscale_https(a.port)
        app.state.s.tailscale_proc = ts_proc
        if https_url:
            app.state.s.phone_url = https_url
            print(f"Phone: open {https_url} on your phone (Tailscale must be on there too).", flush=True)
        ip = _tailscale_ip()
        if ip and not https_url:
            try:
                sockets.append(_listen_socket(ip, a.port))
                app.state.s.phone_url = f"http://{ip}:{a.port}"
                print(f"Phone (Tailscale): open {app.state.s.phone_url} on your phone.", flush=True)
            except OSError as e:
                print(f"Phone access failed on {ip}: {e}", flush=True)
        elif not https_url:
            print("Phone access is on, but Tailscale is not connected on this laptop.", flush=True)
    threading.Thread(target=watch_phone, args=(app.state.s,), name="phone-watch", daemon=True).start()
    try:
        server.run(sockets=sockets)
    finally:
        app.state.s.phone_closing = True
        ts_proc = getattr(app.state.s, "tailscale_proc", None)  # maybe a newer one than at the start
        if ts_proc and ts_proc.poll() is None:
            ts_proc.terminate()
