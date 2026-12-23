"""API test of the web app with the real engine. Uses a temporary config folder and a fake
audio player, so it changes no user settings and makes no sound.

Run: uv run python tests/test_server.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="translator-test-")

from translator import npu_env  # noqa: E402

npu_env.ensure()

from fastapi.testclient import TestClient  # noqa: E402

from translator.config import AppConfig  # noqa: E402
from translator.server import create_app  # noqa: E402


class SilentProc:
    def poll(self): return 0
    def wait(self): return 0
    def kill(self): pass


def main() -> int:
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    app = create_app(AppConfig(user_language="en", target_language="fr", wizard_done=True))
    s = app.state.s
    with TestClient(app) as c:
        t0 = time.time()
        while s.engine_status not in ("ready", "error") and time.time() - t0 < 300:
            time.sleep(0.5)
        check("engine loads", s.engine_status == "ready", f"{s.engine_status} in {time.time() - t0:.1f} s on {s.report.device}")
        s.live._player = lambda a, r: SilentProc()

        r = c.get("/")
        check("page", r.status_code == 200 and "Stop <kbd>" in r.text)
        st = c.get("/api/state").json()
        check("state", st["engine"]["status"] == "ready" and len(st["languages"]) > 90,
              f"{len(st['languages'])} languages, badge {st['hardware']['label']}")

        real = s.live.mic.start  # a computer without a microphone: a clear message, and not "listening"

        def no_mic():
            raise RuntimeError("Error querying device -1")

        s.live.mic.start = no_mic
        r = c.post("/api/toggle", json={"on": True})
        check("no microphone", r.status_code == 409 and "microphone" in r.json()["detail"] and not s.live.listening,
              r.json()["detail"])
        s.live.mic.start = real

        with c.websocket_connect("/ws") as ws:
            c.post("/api/speak", json={"text": "Good morning, where is the station?"})
            got = None
            t1 = time.time()
            while time.time() - t1 < 30:
                ev = ws.receive_json()
                if ev["type"] == "entry":
                    got = ev
                    break
            check("type-to-speak + websocket", bool(got) and got["direction"] == "typed" and got["tgt"] == "fr",
                  f"{got and got['translated']!r}")

            c.post("/api/speak", json={"text": "Bonjour, où est la gare ?"})
            got2 = None
            t1 = time.time()
            while time.time() - t1 < 30:
                ev = ws.receive_json()
                if ev["type"] == "entry":
                    got2 = ev
                    break
            check("typed in the other language", bool(got2) and got2["src"] == "fr" and got2["tgt"] == "en",
                  f"{got2 and (got2['src'], got2['tgt'], got2['translated'])!r}")

        r = c.post("/api/announce", json={"lang": "en"})
        check("announce in your language", r.status_code == 200 and r.json()["lang"] == "en")
        r = c.post("/api/announce", json={"lang": "fr"})
        check("announce in the other language", r.status_code == 200 and r.json()["lang"] == "fr")
        check("unknown model refused", c.post("/api/model", json={"repo": "nope"}).status_code == 400)
        st2 = c.get("/api/state").json()
        check("speech info", st2["speech"]["model"] and st2["speech"]["probe_device"] in ("NPU", "GPU", "CPU")
              and len(st2["models"]) >= 5, st2["speech"])

        full = c.get("/api/transcript/full").text
        user = c.get("/api/transcript/user?fmt=md").text
        check("full log", "Good morning" in full and "->" in full, full.strip().splitlines()[-1])
        check("user log (md)", user.startswith("# Transcript (English)") and "Good morning" in user)
        d = c.get("/api/transcript/full?fmt=md&download=true")
        check("save header", "attachment" in d.headers.get("content-disposition", ""))

        r = c.post("/api/config", json={"incoming_speed": 1.2, "vad_threshold": 0.6})
        check("config saved", r.status_code == 200 and s.live.segmenter.cfg.threshold == 0.6
              and AppConfig.load().incoming_speed == 1.2)
        check("unknown key refused", c.post("/api/config", json={"nope": 1}).status_code == 400)
        # Phone access switches at once now; no restart is asked for.
        r = c.post("/api/config", json={"phone_access": False}).json()
        check("phone access needs no restart", r["restart_required"] is False and s.phone_url is None)
        # Start with the computer: only read here (switching it on changes the real sign-in list).
        au = c.get("/api/autostart").json()
        check("autostart readable", set(au) >= {"supported", "enabled", "windows"})
        # The speech device switches while the app runs (no restart), in the background.
        r = c.post("/api/config", json={"compute_device": "CPU"}).json()
        deadline = time.time() + 300
        while time.time() < deadline and (s.switching or s.engine.stt.device != "CPU"):
            time.sleep(0.5)
        check("device switch", s.engine.stt.device == "CPU" and s.report.device == "CPU",
              f"now on {s.engine.stt.device}")

        bad = c.post("/api/panic", json={}, headers={"Origin": "http://evil.example"})
        check("cross-origin refused", bad.status_code == 403)
        check("same-origin allowed", c.post("/api/panic", json={}, headers={"Origin": "http://testserver"}).status_code == 200)

        v = c.get("/api/voices?q=sv").json()
        check("voice search", any(row["locale"] == "sv_SE" for row in v), [row["locale"] for row in v])
        allv = c.get("/api/voices").json()
        first_not = next(i for i, row in enumerate(allv) if not row["downloaded"])
        check("downloaded pinned first", all(row["downloaded"] for row in allv[:first_not])
              and not any(row["downloaded"] for row in allv[first_not:]), f"{first_not} downloaded locales on top")

        pv = c.post("/api/translate-preview", json={"texts": ["Yes", "No", "Where is the hospital?"]}).json()
        methods = [i["method"] for i in pv["items"]]
        check("phrase preview", pv["items"][0]["translated"] == "Oui" and methods == ["glossary", "glossary", "nllb"],
              [(i["translated"], i["method"]) for i in pv["items"]])

        r = c.post("/api/toggle", json={"on": True}).json()
        time.sleep(0.5)
        r2 = c.post("/api/toggle", json={"on": False}).json()
        check("toggle", r["listening"] is True and r2["listening"] is False)
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
