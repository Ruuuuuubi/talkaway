"""Strict rule: TalkAway reports nothing to anybody. It goes online only to download models and voices.

Some packages report on their own unless a program tells them not to. All of them are switched off here, before
anything else of the app runs (translator/__init__.py). tests/test_network.py watches a whole run of the app
and fails if anything else goes out. A new package needs both: a look for reporting, and that test.
"""
from __future__ import annotations

import os
import sys

OFF = {
    # OpenVINO tells Google Analytics about each start: version, system, a number that stays the same for this computer
    "OPENVINO_TELEMETRY_OPTOUT": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",  # huggingface_hub
    "DO_NOT_TRACK": "1",  # the general request, read by huggingface_hub and others
    "FASTAPI_OTEL_AUTO_CONFIGURE": "false",  # FastAPI could send reports if a sender is installed and set up
    "OTEL_SDK_DISABLED": "true",
}
# The same for FastAPI(telemetry=...): no notes about requests are made at all.
FASTAPI = {"tracing": False, "metrics": False, "logs": False, "operation_spans": False, "auto_configure": False}


def switch_off() -> None:
    os.environ.update(OFF)  # also reaches the programs that the app starts
    if sys.platform == "win32":  # ONNX Runtime gives events to Windows, which can send them to Microsoft
        try:
            import onnxruntime
        except ImportError:  # shown later, where it is needed
            return
        onnxruntime.disable_telemetry_events()
