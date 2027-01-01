"""TinyASR by Telegram: very small speech models for 75 languages (Apache-2.0).

One pack of about 35 MB knows one to seven languages, and needs 0.1 GB of memory and one processor core. The app
uses it for languages that the other models write badly, such as Hindi, Bengali, Amharic, Burmese or Persian. Measured
on 2027-01-01 with recordings of real people: docs/MODELS.md.

The engine (tinyasr/tinyasr.wasm) is the WebAssembly file that its developer publishes: web/tinyasr-relaxed.wasm from
github.com/dkaraush/tinyasr at 82df8aaa, unchanged. It runs inside wasmtime. Such a file can only use what it is given,
and it is given a clock and nothing else: it cannot reach the network, the files or the microphone.
"""
from __future__ import annotations

import ctypes
import gzip
import json
import time
from pathlib import Path

import numpy as np

REPO = "TelegramMessenger/TinyASR"
REVISION = "688bb321efd4609a4ff1378647faba0a6ce4e48e"  # the packs must fit the engine, so always this version
ENGINE = Path(__file__).parent / "tinyasr" / "tinyasr.wasm"

# pack -> {the app's language code: TinyASR's own code}
_PACKS = {
    "en-ru-uk": {"en": "en", "ru": "ru", "uk": "uk"}, "en-es-it-pt": {"es": "es", "it": "it", "pt": "pt"},
    "fr-de": {"fr": "fr", "de": "de"}, "pl-cs-sk": {"pl": "pl", "cs": "cs", "sk": "sk"},
    "nl-sv-no-da-is-af": {"nl": "nl", "sv": "sv", "no": "no-Bokmål", "nn": "no-Nynorsk", "da": "da", "is": "is", "af": "af"},
    "ro-sq": {"ro": "ro", "sq": "sq"}, "hu-fi-et": {"hu": "hu", "fi": "fi", "et": "et"}, "el": {"el": "el"},
    "bg-sr-hr-bs-sl-mk": {"bg": "bg", "sr": "sr", "hr": "hr", "bs": "bs", "sl": "sl", "mk": "mk"}, "be": {"be": "be"},
    "lt-lv": {"lt": "lt", "lv": "lv"}, "hi-mr-ur": {"hi": "hi", "mr": "mr", "ur": "ur"}, "bn": {"bn": "bn"},
    "gu-bn-pa-si-or-as": {"gu": "gu", "pa": "pa", "si": "si", "as": "as"},
    "ta-te-kn-ml": {"ta": "ta", "te": "te", "kn": "kn", "ml": "ml"}, "zh": {"zh": "zh-Hans"}, "ja": {"ja": "ja"},
    "yue": {"yue": "yue"}, "ko": {"ko": "ko"}, "ar": {"ar": "ar"}, "fa": {"fa": "fa"}, "am": {"am": "am"}, "he": {"he": "he"},
    "id-ms": {"id": "id", "ms": "ms"}, "vi": {"vi": "vi"}, "th-lo": {"th": "th", "lo": "lo"}, "my": {"my": "my"},
    "en-km": {"km": "km"}, "tr-az": {"tr": "tr", "az": "az"}, "uz": {"uz": "uz-Latn"}, "kk-ky": {"kk": "kk"},
    "tg": {"tg": "tg"}, "tk": {"tk": "tk"}, "mn": {"mn": "mn"}, "tt-ba": {"tt": "tt", "ba": "ba"}, "ka-hy": {"ka": "ka", "hy": "hy"},
}
PACK = {code: (pack, own) for pack, codes in _PACKS.items() for code, own in codes.items()}
LANGUAGES = frozenset(PACK)
# Whisper turbo makes at least twice as many mistakes in these, so TinyASR also writes them on a computer with a
# graphics card. In the others the two are close, and Whisper turbo is the safer choice with background noise.
BEFORE_TURBO = frozenset(
    "am as az ba be bn fa gu hi hy ka kk km kn lo lt lv mk ml mn mr my pa si sq sr ta te tg tk tt uz".split())

# The languages that TinyLID tells apart, by the app's codes. It hears the ones in BEFORE_TURBO better than the small Whisper.
HEARS = LANGUAGES | {"ca", "ne", "sw", "tl"}

_SHARED = ["models/silero_vad.onnx.gz", "models/tinylid.bin.gz"]  # finds the speech, and which language it is


def files(languages) -> list[str]:
    """What these languages need from the repository."""
    return _SHARED + sorted({f"models/{PACK[c][0]}.tzf.gz" for c in languages})


class _Box:
    """One running copy of the engine, with its own memory."""

    def __init__(self, engine, module):
        import wasmtime

        self._store = wasmtime.Store(engine)
        clock = wasmtime.Func(self._store, wasmtime.FuncType([], [wasmtime.ValType.f64()]), time.perf_counter)
        self._parts = wasmtime.Instance(self._store, module, [clock]).exports(self._store)
        self._memory = self._parts["memory"]

    def call(self, name: str, *args):
        return self._parts[name](self._store, *args)

    def _at(self, place: int) -> int:  # asked every time: the memory moves when it grows
        return ctypes.addressof(self._memory.data_ptr(self._store).contents) + place

    def put(self, data: bytes, kind: str = "tinyasr") -> int:
        place = self.call(f"{kind}_alloc", len(data))
        ctypes.memmove(self._at(place), data, len(data))
        return place

    def text(self, place: int) -> str:
        return ctypes.string_at(self._at(place)).decode("utf-8", "replace") if place else ""

    def numbers(self, place: int, count: int) -> np.ndarray:
        return np.frombuffer(ctypes.string_at(self._at(place), 4 * count), "<f4")


class TinyEngine:
    def __init__(self, folder: Path):
        import wasmtime

        self._folder = Path(folder) / "models"
        self._engine = wasmtime.Engine()
        self._module = wasmtime.Module(self._engine, ENGINE.read_bytes())
        self._silence = self._read("silero_vad.onnx.gz")
        self._packs: dict[str, tuple[_Box, int, int]] = {}
        self._detector = None

    def _read(self, name: str) -> bytes:
        return gzip.decompress((self._folder / name).read_bytes())

    def open(self, language: str) -> tuple[_Box, int, int]:
        pack = PACK[language][0]
        if pack not in self._packs:
            box, data = _Box(self._engine, self._module), self._read(f"{pack}.tzf.gz")
            error = box.call("tinyasr_alloc", 512)
            a, b = box.put(data), box.put(self._silence)
            model = box.call("tinyasr_load", a, len(data), b, len(self._silence), error, 512)
            box.call("tinyasr_dealloc", a, len(data))
            box.call("tinyasr_dealloc", b, len(self._silence))
            if not model:
                raise RuntimeError(f"TinyASR: {box.text(error)}")
            self._packs[pack] = box, model, error
        return self._packs[pack]

    def write(self, audio: np.ndarray, language: str) -> str:
        """Speech (16 kHz) as text. Now and then the careful way gives no text at all for a good recording
        (github.com/dkaraush/tinyasr/issues/107). The quick way then does."""
        return self._write(audio, language, 0) or self._write(audio, language, 1)

    def _write(self, audio: np.ndarray, language: str, beam: int) -> str:
        box, model, error = self.open(language)
        name = PACK[language][1].encode() + b"\0"
        at = box.put(name)
        job = box.call("tinyasr_file_new", model, at, beam, error, 512)
        box.call("tinyasr_dealloc", at, len(name))
        if not job:
            raise RuntimeError(f"TinyASR: {box.text(error)}")
        try:
            data = np.asarray(audio, "<f4").tobytes()
            at = box.put(data)
            box.call("tinyasr_file_push", job, at, len(audio))
            box.call("tinyasr_dealloc", at, len(data))
            box.call("tinyasr_file_finish", job)
            out = ""
            while part := box.call("tinyasr_file_next", job):
                for word in json.loads(box.text(part)):
                    out += word["text"] if word.get("join") else " " + word["text"]
        finally:
            box.call("tinyasr_file_free", job)
        return " ".join(out.split())

    def probabilities(self, audio: np.ndarray) -> dict[str, float]:
        """{language code: probability} from TinyLID, a small model that only tells languages apart."""
        if self._detector is None:
            box, data = _Box(self._engine, self._module), self._read("tinylid.bin.gz")
            at = box.put(data, "tinylid")
            model = box.call("tinylid_load", at, len(data))
            box.call("tinylid_dealloc", at, len(data))
            if not model:
                raise RuntimeError("TinyLID could not be opened")
            names = [box.text(box.call("tinylid_language", model, i)) for i in range(box.call("tinylid_num_languages", model))]
            self._detector = box, model, names
        box, model, names = self._detector
        data = np.asarray(audio, "<f4").tobytes()
        at, out = box.put(data, "tinylid"), box.call("tinylid_alloc", 4 * len(names))
        failed = box.call("tinylid_predict", model, at, len(audio), 16_000, 0, out)
        found = {} if failed else dict(zip(names, box.numbers(out, len(names)).tolist()))
        box.call("tinylid_dealloc", at, len(data))
        box.call("tinylid_dealloc", out, 4 * len(names))
        return found
