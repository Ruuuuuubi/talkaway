"""STRICT RULE: the app goes online only to download models and voices. Nothing else may go out.

Starts the real app as a user does, uses it from start to quit, and watches it in two ways:
  1. inside every Python process of the app (network_guard/sitecustomize.py): each attempt is written down and stopped;
  2. from outside: the connections that the operating system lists for the app and the programs it starts. This
     also sees parts that are not written in Python.
Before that, it checks that both watchers work, by trying forbidden connections on purpose.

Run it before every release and after every new or updated package:
    uv run python tests/test_network.py
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 7899
TMP = Path(tempfile.mkdtemp(prefix="translator-network-"))
LOG = TMP / "attempts.txt"
ENV = {**os.environ, "NETWORK_GUARD_LOG": str(LOG), "XDG_CONFIG_HOME": str(TMP / "config"), "PYTHONIOENCODING": "utf-8",
       "PYTHONPATH": os.pathsep.join(filter(None, [str(HERE / "network_guard"), os.environ.get("PYTHONPATH")]))}
fails = 0


def check(name: str, ok: bool, detail="") -> None:
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail != "" else ""), flush=True)


def outside(ip: str) -> bool:
    a = ipaddress.ip_address(ip.split("%")[0])
    a = getattr(a, "ipv4_mapped", None) or a
    return not (a.is_loopback or a.is_unspecified)


# -- watcher 2: what the operating system lists -----------------------------------------------
def _windows():
    """(processes: pid -> parent, connections: [(pid, address, port)])"""
    import ctypes
    from ctypes import wintypes

    k32, iph = ctypes.WinDLL("kernel32"), ctypes.WinDLL("iphlpapi")

    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("pri", ctypes.c_long), ("flags", wintypes.DWORD), ("exe", ctypes.c_char * 260)]

    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32First.argtypes = k32.Process32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    snap, e, parents = k32.CreateToolhelp32Snapshot(2, 0), Entry(), {}
    e.size = ctypes.sizeof(e)
    more = k32.Process32First(snap, ctypes.byref(e))
    while more:
        parents[e.pid] = e.parent
        more = k32.Process32Next(snap, ctypes.byref(e))
    k32.CloseHandle(snap)
    out = []
    for family, row in ((socket.AF_INET, 24), (socket.AF_INET6, 56)):
        size = wintypes.DWORD(0)
        iph.GetExtendedTcpTable(None, ctypes.byref(size), False, int(family), 5, 0)
        buf = ctypes.create_string_buffer(size.value + 4096)
        size = wintypes.DWORD(len(buf))
        if iph.GetExtendedTcpTable(buf, ctypes.byref(size), False, int(family), 5, 0):
            continue
        raw = buf.raw
        for i in range(int.from_bytes(raw[:4], "little")):
            r = raw[4 + i * row:4 + (i + 1) * row]
            if family == socket.AF_INET:
                state, ip, port, pid = r[0:4], r[12:16], r[16:18], r[20:24]
            else:
                ip, port, state, pid = r[24:40], r[44:46], r[48:52], r[52:56]
            if int.from_bytes(state, "little") != 2:  # 2 = only listening
                out.append((int.from_bytes(pid, "little"), socket.inet_ntop(family, ip), int.from_bytes(port, "big")))
    return parents, out


def _linux():
    parents, owner = {}, {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            parents[int(p.name)] = int((p / "stat").read_text().rsplit(")", 1)[1].split()[1])
            for fd in (p / "fd").iterdir():
                m = re.match(r"socket:\[(\d+)\]", os.readlink(fd))
                if m:
                    owner[m[1]] = int(p.name)
        except OSError:
            continue
    out = []
    for name in ("tcp", "tcp6", "udp", "udp6"):
        try:
            lines = Path(f"/proc/net/{name}").read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            c = line.split()
            host, port = c[2].split(":")
            raw = b"".join(bytes.fromhex(host[i:i + 8])[::-1] for i in range(0, len(host), 8))
            if c[9] in owner:
                out.append((owner[c[9]], str(ipaddress.ip_address(raw)), int(port, 16)))
    return parents, out


def _mac():
    run = lambda *a: subprocess.run(a, capture_output=True, text=True).stdout  # noqa: E731
    parents = {int(a): int(b) for a, b in (line.split() for line in run("ps", "-axo", "pid=,ppid=").splitlines())}
    out, pid = [], 0
    for line in run("lsof", "-nP", "-i", "-FPn").splitlines():
        if line[0] == "p":
            pid = int(line[1:])
        elif line[0] == "n" and "->" in line:
            host, port = line.split("->")[1].rsplit(":", 1)
            out.append((pid, host.strip("[]"), int(port)))
    return parents, out


listing = {"win32": _windows, "darwin": _mac}.get(sys.platform, _linux)


class Watcher:
    """Looks many times per second at the connections of a process and of all programs it starts."""

    def __init__(self, pid: int):
        self.pids, self.found, self.looks = {pid}, set(), 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.wait(0.01):
            parents, connections = listing()
            while new := {p for p, up in parents.items() if up in self.pids} - self.pids:
                self.pids |= new
            self.looks += 1
            self.found |= {(ip, port) for pid, ip, port in connections if pid in self.pids and outside(ip)}

    def stop(self):
        self._stop.set()
        self._thread.join()
        return self.found


# -- do the watchers work? ----------------------------------------------------------------------
def own_address() -> str | None:
    """This computer's address in its own network. A connection to it never leaves the computer."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))  # only asks the system which address it would use; sends nothing
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def prove_watchers() -> None:
    LOG.write_text("")
    code = "import urllib.request as u\ntry: u.urlopen('https://www.google-analytics.com/x', timeout=3)\nexcept OSError as e: print(e)"
    out = subprocess.run([sys.executable, "-c", code], env=ENV, capture_output=True, text=True).stdout
    check("watcher 1 sees and stops a report to Google", "FORBIDDEN www.google-analytics.com" in LOG.read_text() and "not allowed" in out)
    ip = own_address()
    if not ip or not outside(ip):
        return check("watcher 2 can be tested (the computer must be in a network)", False)
    server = socket.socket()
    server.bind((ip, 0))
    server.listen()
    # without the guard on PYTHONPATH: only the operating system can tell
    p = subprocess.Popen([sys.executable, "-c", f"import socket, time; s = socket.create_connection(('{ip}', {server.getsockname()[1]})); time.sleep(.3)"])
    w = Watcher(p.pid)
    p.wait()
    check("watcher 2 sees a connection that watcher 1 does not know", (ip, server.getsockname()[1]) in w.stop(), f"{w.looks} looks")
    server.close()


# -- use the app -----------------------------------------------------------------------------------
def call(path: str, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read() or b"{}")


def ready(p, limit: float = 900) -> bool:
    t = time.time()
    while time.time() - t < limit and p.poll() is None:
        try:
            s = call("/api/state")
            if s["engine"]["status"] == "error":
                print("  ", s["engine"]["message"])
                return False
            if s["engine"]["status"] == "ready" and not s["speech"]["loading"]:
                return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


def say(audio) -> dict:
    """Speaks one sentence through the phone connection, and returns what the app made of it."""
    import numpy as np
    from websockets.sync.client import connect

    before = len(call("/api/transcript"))
    with connect(f"ws://127.0.0.1:{PORT}/ws/phone", origin=f"http://127.0.0.1:{PORT}", max_size=None) as ph:
        call("/api/toggle", {"on": True})
        quiet = np.zeros(16_000, np.int16)
        x = np.concatenate([quiet // 2, audio, quiet, quiet])
        for i in range(0, len(x), 4096):
            ph.send(x[i:i + 4096].tobytes())
            time.sleep(4096 / 16_000)
        t = time.time()
        while time.time() - t < 60:
            m = json.loads(ph.recv(timeout=60))
            if m["type"] == "play":
                ph.send(json.dumps({"type": "played", "id": m["id"]}))
                break
        call("/api/toggle", {"on": False})
    entries = call("/api/transcript")
    return entries[-1] if len(entries) > before else {}


def use_the_app(clip, hindi) -> tuple[list[str], set]:
    """One whole run. Returns (attempts in Python, connections seen by the system)."""
    LOG.write_text("")
    (TMP / "config" / "talkaway").mkdir(parents=True, exist_ok=True)
    from translator.config import AppConfig

    AppConfig(user_language="de", target_language="fr", wizard_done=True, keep_recordings=False).save(
        TMP / "config" / "talkaway" / "config.json")
    out = open(TMP / "app.log", "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "-c", "from translator.server import main; main()", "--no-browser", "--background", "--port", str(PORT)],
                         env=ENV, stdout=out, stderr=subprocess.STDOUT)
    w = Watcher(p.pid)
    try:
        check("the app starts and loads its models", ready(p), "" if p.poll() is None else (TMP / "app.log").read_text(encoding="utf-8")[-600:])
        for page in ("/", "/subtitles", "/static/app.js", "/static/style.css"):
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}{page}", timeout=30).read()
        e = say(clip)
        check("a spoken sentence is translated", e.get("src") == "fr" and e.get("tgt") == "de" and bool(e.get("translated")), e.get("translated", ""))
        call("/api/translate-preview", {"texts": ["Ja", "Wo ist der Bahnhof?"]})
        for path in ("/api/storage", "/api/voices", "/api/audio-devices", "/api/phone/status", "/api/autostart"):
            call(path)
        call("/api/hardware/recheck", {})
        call("/api/config", {"target_language": "hi"})
        check("it changes the language", ready(p))
        s = call("/api/state")["speech"]
        check("TinyASR writes Hindi", s["tiny"] == ["Hindi"], s)
        e = say(hindi)
        check("a Hindi sentence is translated", e.get("src") == "hi" and bool(e.get("translated")), e.get("translated", ""))
        call("/api/rest", {})
        check("it rests", call("/api/state")["engine"]["status"] == "resting")
        call("/api/load", {})
        check("it wakes up", ready(p))
        call("/api/quit", {})
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            pass
        check("it quits", p.poll() is not None)
    finally:
        if p.poll() is None:
            p.kill()
        found = w.stop()
        out.close()
    print(f"   watched {len(w.pids)} processes, {w.looks} looks at the system's list")
    return LOG.read_text(encoding="utf-8").splitlines(), found


def main() -> int:
    prove_watchers()

    # ONNX Runtime gives its events to Windows, not to the network: check that they are switched off first of all
    stub = TMP / "stub"
    stub.mkdir()
    (stub / "onnxruntime.py").write_text("def disable_telemetry_events(): print('OFF')\ndef __getattr__(n): raise AttributeError(n)\n")
    got = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, {str(stub)!r}); sys.platform = 'win32'; import translator"],
                         env=ENV, capture_output=True, text=True).stdout.strip()
    check("ONNX Runtime's events are switched off before anything else", got == "OFF", got)
    import translator
    from translator import quiet
    from openvino_telemetry import Telemetry

    check("OpenVINO's reports are off", Telemetry.opted_out_by_env())
    from huggingface_hub import constants

    check("Hugging Face's reports are off", constants.HF_HUB_DISABLE_TELEMETRY)
    from translator.server import create_app

    check("FastAPI's reports are off", all(create_app.__globals__["quiet"].FASTAPI[k] is False for k in quiet.FASTAPI)
          and "telemetry=quiet.FASTAPI" in Path(translator.__file__).with_name("server.py").read_text(encoding="utf-8"))
    page = " ".join(f.read_text(encoding="utf-8") for f in Path(translator.__file__).with_name("static").glob("*.*") if f.suffix in (".html", ".css", ".js"))
    loads = re.findall(r"""(?:src=|@import|url\(|fetch\(|import\(|<link[^>]*href=)\s*["'(]*(?:https?:)?//[^"')\s]+""", page)
    check("the page loads nothing from other websites", not loads, loads)

    import numpy as np
    from translator.stt import resample
    from translator.tts import VoiceManager

    v = VoiceManager()

    def spoken(text, lang):
        a, rate, _ = v.synthesize(text, v.catalog.choose(lang, "female"))
        return (resample(a.astype(np.float32) / 32768, rate) * 32767).astype(np.int16)

    clips = spoken("Où est la gare la plus proche ?", "fr"), spoken("सबसे नज़दीकी रेलवे स्टेशन कहाँ है?", "hi")

    attempts, found = use_the_app(*clips)
    if any(x.startswith("download ") for x in attempts):
        print("   It downloaded models or voices. A second run must need no internet at all.")
        bad = [x for x in attempts if not x.startswith("download ")]
        check("STRICT, first run: nothing but downloads", not bad, bad)
        attempts, found = use_the_app(*clips)
    check("STRICT: no part of the app tried to reach another computer", not attempts, sorted(set(attempts)))
    check("STRICT: the system saw no connection to another computer", not found, sorted(found))
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
