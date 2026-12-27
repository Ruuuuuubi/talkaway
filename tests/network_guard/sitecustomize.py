"""Python loads this file by itself at the start of every process that has this folder on PYTHONPATH.

It writes down each attempt to reach another computer, and stops it, so nothing leaves during the test.
Only the places that the app downloads its models and voices from are let through. Used by test_network.py."""
import ipaddress
import os
import sys

_log = os.environ.get("NETWORK_GUARD_LOG")
DOWNLOADS = ("huggingface.co", "hf.co", "raw.githubusercontent.com")
_let_through = set()  # addresses that belong to the download places
_busy = False


def _inside(host) -> bool:
    """True for this computer itself."""
    host = host.decode() if isinstance(host, bytes) else host
    if host in (None, "", "localhost"):
        return True
    try:
        ip = ipaddress.ip_address(str(host).split("%")[0])
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def _watch(event, args):
    global _busy
    if _busy or not event.startswith("socket."):
        return
    if event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        host = args[0]
    elif event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        where = args[1] if len(args) > 1 else None
        if not isinstance(where, tuple):
            return  # a file on this computer, or a socket that is already connected
        host = where[0]
    else:
        return
    if _inside(host):
        return
    name = host.decode() if isinstance(host, bytes) else str(host)
    good = name in _let_through or any(name == d or name.endswith("." + d) for d in DOWNLOADS)
    _busy = True
    try:
        if good and event == "socket.getaddrinfo":
            import socket

            _let_through.update(a[4][0] for a in socket.getaddrinfo(name, args[1]))
        with open(_log, "a", encoding="utf-8") as f:
            f.write(f"{'download' if good else 'FORBIDDEN'} {name} {event} {' '.join(sys.orig_argv[1:4])[:90]}\n")
    finally:
        _busy = False
    if not good:
        raise OSError(f"network guard: {name} is not allowed")


if _log:
    sys.addaudithook(_watch)
