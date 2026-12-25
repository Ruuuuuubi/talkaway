"""Phone link test: if the Tailscale helper stops by itself, the app must start it again.
Needs no models, no Tailscale and no phone (a sleeping process stands in for the helper).

Run: uv run python tests/test_phone_link.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

os.environ["XDG_CONFIG_HOME"] = tempfile.mkdtemp(prefix="translator-test-")

from translator import server  # noqa: E402

URL = "https://computer.example.ts.net:8443"


def main() -> int:
    fails = 0
    started = []
    mode = {"now": "ok"}

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    def fake_helper(port):
        if mode["now"] == "tailscale off":
            started.append(None)
            return None, None
        code = "import time; time.sleep(60)" if mode["now"] == "ok" else "raise SystemExit(1)"
        started.append(subprocess.Popen([sys.executable, "-c", code]))
        return started[-1], URL

    def wait_for(test, seconds=8.0):
        t0 = time.time()
        while time.time() - t0 < seconds:
            if test():
                return True
            time.sleep(0.05)
        return False

    def runs():
        return state.tailscale_proc is not None and state.tailscale_proc.poll() is None

    server._tailscale_https = fake_helper
    state = SimpleNamespace(config=SimpleNamespace(phone_access=True), tailscale_proc=None, phone_url=None)
    watch = threading.Thread(target=server.watch_phone, args=(state, 0.1, 0.4), daemon=True)
    try:
        server.set_phone_access(state, True)
        watch.start()
        time.sleep(1.0)
        check("a running helper is left alone", len(started) == 1 and runs(), f"{len(started)} started")

        first = state.tailscale_proc
        first.kill()
        check("a stopped helper starts again", wait_for(lambda: state.tailscale_proc is not first and runs()),
              f"{len(started)} started")
        check("the phone address stays the same", state.phone_url == URL, state.phone_url)

        mode["now"] = "tailscale off"
        time.sleep(2.0)
        state.tailscale_proc.kill()
        check("Tailscale off: it keeps trying", wait_for(lambda: started.count(None) >= 3), f"{started.count(None)} tries")
        check("Tailscale off: the address is kept", state.phone_url == URL, state.phone_url)
        mode["now"] = "ok"
        check("Tailscale back: the link works again", wait_for(runs))

        time.sleep(2.0)
        mode["now"] = "fails"
        n = len(started)
        state.tailscale_proc.kill()
        time.sleep(6.0)
        check("a helper that fails at once is not started in a rush", 2 <= len(started) - n <= 6, f"{len(started) - n} in 6 s")
        mode["now"] = "ok"
        check("and it recovers", wait_for(runs))

        time.sleep(2.0)
        n = len(started)
        server.set_phone_access(state, False)
        time.sleep(1.0)
        check("phone access off: stays off", len(started) == n and state.tailscale_proc is None and state.phone_url is None)

        server.set_phone_access(state, True)
        state.phone_closing = True
        n = len(started)
        state.tailscale_proc.kill()
        watch.join(3)
        check("the app closes: no new helper", len(started) == n and not watch.is_alive())
    finally:
        state.phone_closing = True
        for p in started:
            if p and p.poll() is None:
                p.kill()
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
