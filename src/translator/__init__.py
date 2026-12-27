"""Offline real-time translator for Windows, Mac and Linux."""
import os as _os

# Plain HTTP downloads from Hugging Face instead of Xet: Xet assembles each file elsewhere and
# writes it at the end, so the download progress bar (downloads.py) would stay at 0 % until done.
# Must be set before huggingface_hub is imported.
_os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from . import quiet as _quiet  # noqa: E402

_quiet.switch_off()  # strict rule: no package reports anything to anybody. Before any other import.

__version__ = "0.1.0"
