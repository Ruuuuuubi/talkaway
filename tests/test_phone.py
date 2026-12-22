"""Phone mode test: a fake phone sends speech over /ws/phone and must get the translated
speech back as WAV, while the laptop microphone and speaker stay unused.

Run: uv run python tests/test_phone.py
"""
from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
import threading
import time

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="translator-test-")

from translator import npu_env  # noqa: E402

npu_env.ensure()

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from translator.config import AppConfig  # noqa: E402
from translator.server import create_app  # noqa: E402
from translator.stt import resample  # noqa: E402


def main() -> int:
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    app = create_app(AppConfig(user_language="de", target_language="fr", wizard_done=True, keep_recordings=False))
    s = app.state.s
    laptop_played = []
    with TestClient(app) as c:
        t0 = time.time()
        while s.engine_status not in ("ready", "error") and time.time() - t0 < 300:
            time.sleep(0.5)
        s.live._player = lambda a, r, *x, **k: laptop_played.append(len(a))
        laptop_mic_started = []
        s.live.mic.start = lambda: laptop_mic_started.append(1)

        a, r, _ = s.engine.voices.synthesize("Où est la gare la plus proche ?", s.engine.voice_for("fr"))
        speech = (resample(a.astype(np.float32) / 32768.0, r) * 32767).astype(np.int16)
        silence = np.zeros(16000, dtype=np.int16)
        audio = np.concatenate([silence // 2, speech, silence])

        with c.websocket_connect("/ws/phone", headers={"origin": "http://testserver"}) as ph:
            first = ph.receive_json()
            check("phone gets mic state", first == {"type": "mic", "on": False}, first)
            check("state shows phone", c.get("/api/state").json()["phone_connected"] is True)
            c.post("/api/toggle", json={"on": True})
            msg = ph.receive_json()
            check("mic switched on at the phone", msg == {"type": "mic", "on": True}, msg)

            def stream():  # 4096-sample blocks in real time, like the phone page
                for i in range(0, len(audio), 4096):
                    ph.send_bytes(audio[i:i + 4096].tobytes())
                    time.sleep(4096 / 16000)
            th = threading.Thread(target=stream)
            t_start = time.time()
            th.start()
            play = None
            seen = []
            while time.time() - t_start < 30:
                m = ph.receive_json()
                if m["type"] == "play":
                    play = m
                    break
                seen.append(m)
            ok = False
            dur = 0.0
            if play:
                wav, rate = sf.read(io.BytesIO(base64.b64decode(play["wav"])))
                dur = len(wav) / rate
                ok = dur > 0.5
                ph.send_json({"type": "played", "id": play["id"]})  # the phone finished playing
            check("translated speech sent to the phone", ok, f"{dur:.1f} s of audio")
            check("phone mic off before it speaks", {"type": "mic", "on": False} in seen, seen)
            t_back = time.time()
            back = ph.receive_json()
            check("phone mic back on after playback", back == {"type": "mic", "on": True},
                  f"{back}, {time.time() - t_back:.1f} s after 'played'")
            th.join()
            entries = c.get("/api/transcript").json()
            e = entries[-1] if entries else {}
            check("French -> German", e.get("src") == "fr" and e.get("tgt") == "de", e.get("translated"))
            check("laptop speaker unused", not laptop_played, laptop_played)
            check("laptop microphone unused", not laptop_mic_started, laptop_mic_started)
        st = {}
        for _ in range(20):  # the switch back to the laptop runs in the background
            time.sleep(0.25)
            st = c.get("/api/state").json()
            if st["phone_connected"] is False and st["live"]["listening"] is False:
                break
        check("phone gone: listening stopped", st["phone_connected"] is False and st["live"]["listening"] is False,
              f"phone_connected={st.get('phone_connected')}, listening={st.get('live')}")
        bad = c.websocket_connect
        try:
            with bad("/ws/phone", headers={"origin": "http://evil.example"}) as w:
                w.receive_json()
            check("other websites refused", False)
        except Exception:  # noqa: BLE001 - closed by the server, as wanted
            check("other websites refused", True)
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
