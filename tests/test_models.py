"""Model choice, added models and safety of the links: no downloads, no models needed.

Run: uv run python tests/test_models.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="translator-test-")
os.environ["XDG_CONFIG_HOME"] = _TMP
os.environ["XDG_DATA_HOME"] = os.environ["LOCALAPPDATA"] = _TMP  # models go to a folder of their own

import numpy as np  # noqa: E402

from translator import custom, hardware, languages, models, paths, stt_fast, stt_tiny  # noqa: E402
from translator.config import AppConfig  # noqa: E402
from translator.engine import Engine  # noqa: E402
from translator.stt import Transcript, _as_input  # noqa: E402
from translator.stt_ort import ONNX_FILES  # noqa: E402

fails = 0


def check(name: str, ok: bool, detail="") -> None:
    global fails
    fails += not ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail != "" else ""))


def refused(fn, *a) -> str:
    try:
        fn(*a)
    except custom.NotUsable as e:
        return str(e)
    return ""


class _Whisper:
    """Stands in for Whisper: always hears the last candidate."""
    languages = set(languages.LANGUAGES)
    device = "GPU"

    def detect_between(self, audio, candidates):
        return candidates[-1]

    def transcribe(self, audio, language):
        return Transcript("whisper", language, "GPU", 0.1, False)

    def transcribe_between(self, audio, candidates):
        return Transcript("whisper", candidates[-1], "GPU", 0.1, True)


class _Fast:
    ready = True
    repo, device, languages = hardware.NANO, "CPU", stt_fast.NANO_LANGUAGES

    def transcribe(self, audio, language):
        return Transcript("nano", language, "CPU", 0.1, False)


def main() -> int:
    # -- which model for which computer and languages
    best = hardware.best_speech_model
    check("graphics card, English and German: Nano beside Whisper", best("GPU", "en", "de") == hardware.NANO)
    check("large graphics card: the full Cohere model", best("GPU", "en", "de", True) == hardware.COHERE)
    check("... also if it knows only one of the two", best("GPU", "en", "cs", True) == hardware.COHERE)
    check("graphics card, neither known to Cohere: Whisper turbo", best("GPU", "sv", "cs", True) == hardware.WHISPER_TURBO)
    check("no card: never the full Cohere model by itself", best("CPU", "en", "de", True) == hardware.NANO)
    card = lambda gb, backend="directml", device="GPU": types.SimpleNamespace(  # noqa: E731
        device=device, gpu_backend=backend, gpus=[{"vram_gb": gb}])
    pick = lambda report, **c: hardware.fast_model(AppConfig(**c), report)  # noqa: E731
    two = {"user_language": "en", "target_language": "de"}
    check("Automatic by card size", (pick(card(8), **two), pick(card(4), **two), pick(card(16, "openvino"), **two),
                                     pick(card(16, device="CPU"), **two))
          == (hardware.COHERE, hardware.NANO, hardware.NANO, hardware.NANO))
    check("the user's own choice wins", pick(card(16), **two, whisper_model=hardware.WHISPER_TURBO) is None
          and pick(card(16), **two, whisper_model=hardware.PARAKEET) == hardware.PARAKEET)
    check("no card, English and German: Nano", best("CPU", "en", "de") == hardware.NANO)
    check("no card, Czech and German: Nano, with TinyASR for Czech", best("CPU", "cs", "de") == hardware.NANO)
    check("no card, Czech and Slovak: only TinyASR", best("CPU", "cs", "sk") == hardware.TINY)
    check("no card, Maltese: Parakeet, which is the only one that knows it", best("CPU", "en", "mt") == hardware.PARAKEET)
    check("no card, one known language: a newer model", hardware.is_fast(best("CPU", "en", "hi")))
    check("no card, neither known: TinyASR", best("CPU", "hi", "sw") == hardware.TINY)
    check("... and Whisper if TinyASR does not know them either", best("CPU", "ha", "sw") == hardware.WHISPER_SMALL)
    tiny = lambda report, **c: hardware.tiny_languages(AppConfig(**c), report)  # noqa: E731
    pc, old = card(8), card(0, "", "CPU")
    say = lambda a, b, **c: {"user_language": a, "target_language": b, **c}  # noqa: E731
    check("no card: TinyASR takes what the newer model does not know", (tiny(old, **say("en", "hi")), tiny(old, **say("hi", "ta")),
          tiny(old, **say("en", "de")), tiny(old, **say("en", "tr")), tiny(old, **say("en", "sw")), tiny(old, **say("cs", "de")),
          tiny(old, **say("ja", "mt"))) == (("hi",), ("hi", "ta"), (), ("tr",), (), ("cs",), ("ja",)))
    check("... and every way to write one language", all(tiny(old, **say("en", c)) == tuple(sorted(g)) for g in languages._SAME for c in g))
    check("graphics card: only where Whisper turbo is much worse", (tiny(pc, **say("en", "hi")), tiny(pc, **say("en", "tr"))) == (("hi",), ()))
    check("chosen in Options: TinyASR writes all it knows, on any computer", tiny(pc, **say("en", "de", whisper_model=hardware.TINY)) == ("de", "en")
          and hardware.fast_model(AppConfig(**say("en", "de", whisper_model=hardware.TINY)), pc) is None)
    check("another model chosen in Options: no TinyASR", tiny(old, **say("en", "hi", whisper_model=hardware.NANO)) == ())
    check("other person on Auto", best("CPU", "en", None) == hardware.NANO)
    known = set(languages.LANGUAGES)
    check("language codes exist", stt_fast.NANO_LANGUAGES <= known and stt_fast.PARAKEET_LANGUAGES <= known
          and stt_tiny.BEFORE_TURBO <= stt_tiny.LANGUAGES <= stt_tiny.HEARS <= known)
    check("only the packs that are needed", stt_tiny.files(["hi", "ur", "am"])[2:] == ["models/am.tzf.gz", "models/hi-mr-ur.tzf.gz"])
    tm = hardware.best_translation_model
    check("translation model per computer", (tm("GPU", 32), tm("GPU", 8), tm("CPU", 32)) == ("1.3B", "600M", "600M"))
    if sys.platform == "win32":  # which device a Windows computer gets, by its graphics
        from translator import stt_ort

        hardware._openvino_devices, stt_ort.directml_available = (lambda: {"CPU": "CPU"}), (lambda: True)
        got = {}
        for name, vendor, gb in (("Radeon RX", "AMD", 16.0), ("Radeon Graphics", "AMD", 0.5), ("GeForce", "NVIDIA", 8.0)):
            hardware._windows_gpus = lambda: [{"name": name, "vendor": vendor, "vram_gb": gb}]
            got[name] = hardware.probe("AUTO").device
        check("small built-in graphics use the processor", got == {"Radeon RX": "GPU", "Radeon Graphics": "CPU", "GeForce": "GPU"}, got)
        check("... but Options can still choose the graphics", hardware.probe("GPU").device == "GPU")
    for backend in ("directml", "openvino", ""):
        check(f"every model has its files ({backend or 'no card'})",
              all(models.required_files(hardware.files_repo(r, d, backend)) for r in hardware.MODELS for d in ("GPU", "CPU")))

    # -- the newer model writes its own languages, Whisper the rest
    eng = Engine.__new__(Engine)
    eng.stt, eng.fast, eng.prober, a = _Whisper(), _Fast(), None, np.zeros(16_000, np.float32)
    check("known language: newer model", eng.transcribe(a, "de").text == "nano")
    check("other language: Whisper", eng.transcribe(a, "hi").text == "whisper")
    r = eng.transcribe_between(a, ["en", "de"])
    check("pair: Whisper picks, newer model writes", (r.text, r.language, r.detected) == ("nano", "de", True))
    check("mixed pair: Whisper writes its own", eng.transcribe_between(a, ["en", "hi"]).text == "whisper")
    # -- a newer model that is not ready, or stops, never costs a sentence
    eng.report = types.SimpleNamespace(notes=[])
    eng.fast.ready = False
    check("still loading: Whisper writes", eng.transcribe(a, "de").text == "whisper"
          and eng.transcribe_between(a, ["en", "de"]).text == "whisper")

    class Broken(_Fast):
        def transcribe(self, audio, language):
            raise RuntimeError("stopped")

    eng.fast = Broken()
    check("stops in the middle: Whisper writes the same sentence", eng.transcribe(a, "de").text == "whisper" and eng.report.notes)
    from translator.stt_worker import WorkerSTT

    w = WorkerSTT(hardware.NANO, lambda: Path(tempfile.mkdtemp()))
    check("missing files: says so, does not hang", not w.wait(60) and w.error and w._proc.poll() is not None, w.error[:60])
    eng.fast = None
    check("without a newer model", eng.transcribe_between(a, ["en", "de"]).text == "whisper")

    # -- TinyASR beside the others: it writes its languages, and TinyLID tells which one was spoken
    class Tiny(_Fast):
        repo, languages, asked, answer = hardware.TINY, frozenset({"hi"}), 0, {"hi": 0.9, "en": 0.1, "other": 0.0}

        def transcribe(self, audio, language):
            return Transcript("tiny", language, "CPU", 0.1, False)

        def probabilities(self, audio):
            Tiny.asked += 1
            if self.answer is None:
                raise RuntimeError("stopped")
            return self.answer

    eng.config, eng.auto_target = AppConfig(user_language="en", target_language="hi"), None
    eng.fast, eng.tiny = _Fast(), Tiny()
    check("each language by its own model", [eng.transcribe(a, c).text for c in ("en", "hi", "sw")] == ["nano", "tiny", "whisper"])
    r = eng.transcribe_between(a, ["en", "hi"])
    eng.probabilities(a)
    check("TinyLID picks the language, once per sentence", (r.text, r.language, Tiny.asked) == ("tiny", "hi", 1), Tiny.asked)
    eng.tiny.answer = None
    check("TinyLID stops: Whisper picks", eng.detect_between(np.zeros(16_000, np.float32), ["en", "de"]) == "de"
          and "TinyASR stopped" in eng.report.notes[-1])
    eng.config.target_language = "ha"  # a language that TinyLID does not know: it would guess
    check("TinyLID is not asked about a language it does not know", not eng._tiny_hears())
    eng.tiny = None

    # -- the strict rule, for the TinyASR engine: it can use a clock and nothing else
    import hashlib

    import wasmtime

    module = wasmtime.Module(wasmtime.Engine(), stt_tiny.ENGINE.read_bytes())
    wants = [(i.module, i.name) for i in module.imports]
    check("STRICT: the TinyASR engine asks for a clock and nothing else", wants == [("env", "now")], wants)
    check("... and is the file that was checked", hashlib.sha256(stt_tiny.ENGINE.read_bytes()).hexdigest()
          == "02f5b68c069a71596817992adfdfeb1657e979b39fdb9463c48ecbef7acf1e1d")

    def starts(extra: str) -> bool:
        engine = wasmtime.Engine()
        try:
            stt_tiny._Box(engine, wasmtime.Module(engine, f'(module (import "env" "now" (func (result f64))) {extra} (memory (export "memory") 1))'))
            return True
        except wasmtime.WasmtimeError:
            return False

    check("... an engine that asks for more does not start", starts("") and not starts('(import "net" "send" (func))'))

    # -- small computers: one language check per sentence, and no Whisper that nobody needs
    from translator import cpu, langprob, stt, tts

    class Prober(langprob.LanguageProber):
        asked = 0

        def __init__(self):
            pass

        def probabilities(self, audio):
            Prober.asked += 1
            return {"de": 0.7, "en": 0.2, "hi": 0.1}

    class Lazy(stt.WhisperSTT):
        def __init__(self):
            self.device, self.languages, self.opened_now = "CPU", set(languages.LANGUAGES), 0

        opened = property(lambda self: bool(self.opened_now))

        def open(self):
            self.opened_now += 1

        def transcribe(self, audio, language):
            return Transcript("whisper", language, "CPU", 0.1, False)

    small = Engine.__new__(Engine)
    small.config, small.auto_target = AppConfig(user_language="en", target_language="de"), None
    small.report = types.SimpleNamespace(whisper_model=hardware.WHISPER_SMALL, notes=[], device="CPU")
    small.stt, small.prober, small.fast = Lazy(), Prober(), _Fast()
    small.fast.wait = lambda: True
    got = small.transcribe_between(a, ["en", "de"])
    third = small.third_language(a, "en", "de")
    small.probabilities(a)
    check("small computer: one language check for a sentence", (got.text, got.language, third, Prober.asked) == ("nano", "de", None, 1), Prober.asked)
    small.probabilities(np.zeros(16_000, np.float32))
    check("... and a new one for the next sentence", Prober.asked == 2)
    small._open_whisper()
    check("Whisper stays closed when the newer model writes both languages", not small.stt.opened)
    small.config.target_language = "hi"
    small._open_whisper()
    check("... and opens when it does not", small.stt.opened)
    small.stt, small.config.target_language, small.fast.wait = Lazy(), "de", lambda: False
    small._open_whisper()
    check("... and when the newer model fails to load", small.stt.opened)
    big = tts.VoiceCatalog(small=False).choose("en", "female").voice
    light = tts.VoiceCatalog(small=True).choose("en", "female")
    check("small computer: lighter voice of the same speaker", (big, light.voice, light.onnx) == (
        "en_GB-cori-high", "en_GB-cori-medium", "en/en_GB/cori/medium/en_GB-cori-medium.onnx"))
    check("a large voice that is already here stays", (paths.VOICES_DIR / "en/en_GB/cori/high").mkdir(parents=True) is None
          and (paths.VOICES_DIR / "en/en_GB/cori/high/en_GB-cori-high.onnx").write_text("x")
          and tts.VoiceCatalog(small=True).choose("en", "female").voice == big)
    real_count, os.cpu_count = os.cpu_count, lambda: 2
    check("two processor threads: both are used", cpu.threads(4) == 2 or len(os.sched_getaffinity(0)) > 2)
    os.cpu_count = real_count

    # -- a loud voice, a little above full level, must not become silence
    loud = _as_input(np.array([0.5, -1.02, 1.3], np.float32))
    check("loud sound is clipped, not made silent", np.allclose(loud, [0.5, -1.0, 1.0]), str(loud))
    check("int16 sound is scaled", np.allclose(_as_input(np.array([16384, -32768], np.int16)), [0.5, -1.0]))

    # -- links
    for link in ("https://huggingface.co/owner/name", "huggingface.co/owner/name/tree/main", " owner/name ",
                 "https://hf.co/owner/name?x=1"):
        check(f"link {link.strip()}", custom.parse(link) == "owner/name")
    for link in ("https://example.com/owner/name", "owner", "", "../../etc", "a/../b", "owner/..",
                 "https://huggingface.co/datasets/x", "file:///c:/x"):
        check(f"refused link {link!r}", bool(refused(custom.parse, link)))

    ov, ct2 = set(models._OV_FILES), {"model.bin", "config.json", "sentencepiece.bpe.model", "shared_vocabulary.json"}
    check("formats", (custom.kind_of(ov), custom.kind_of(set(ONNX_FILES)), custom.kind_of(ct2),
                      custom.kind_of({"model.safetensors"})) == ("whisper-ov", "whisper-onnx", "nllb", None))
    check("only known files are fetched", "evil.py" not in custom.wanted_files("nllb", ct2 | {"evil.py", "x.pkl"}))

    import huggingface_hub

    hub: dict[str, set] = {"a/ov": ov | {"evil.py"}, "a/ct2": ct2, "a/raw": {"model.safetensors"}, "a/onnx": set(ONNX_FILES)}

    class Api:
        def model_info(self, repo, files_metadata=True):
            files = [types.SimpleNamespace(rfilename=f, size=2**20) for f in sorted(hub[repo])]
            return types.SimpleNamespace(siblings=files, card_data={"license": "mit"}, sha="abc")

    huggingface_hub.HfApi = Api
    e = custom.inspect("a/ov")
    check("inspect", (e["kind"], e["licence"], e["mb"], "evil.py" in e["files"]) == ("whisper-ov", "mit", len(ov), False))
    check("original format: says what to look for", "openvino" in refused(custom.inspect, "a/raw"))
    check("graphics card version without a card", "graphics cards" in refused(custom.inspect, "a/onnx", "openvino"))
    check("already in the list", "already" in refused(custom.inspect, hardware.WHISPER_TURBO))

    # -- add, use, forget (the download is replaced by writing small files)
    def fake_download(repo, progress=None):
        d = models.local_dir(repo)
        for f in models.required_files(repo):
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(content.get(f, "x"), encoding="utf-8")
        return d

    real, models.ensure = models.ensure, fake_download
    cfg = AppConfig()
    content = {"generation_config.json": '{"lang_to_id": {"<|en|>": 1, "<|de|>": 2}}'}
    custom.add("a/ov", cfg)
    check("added model is listed, remembered and stored apart", "a/ov" in hardware.MODELS
          and AppConfig.load().custom_models[0]["repo"] == "a/ov" and models.is_downloaded("a/ov")
          and models.local_dir("a/ov").parent == paths.MODELS_DIR and models.local_dir("a/ov").name == "custom--a--ov")
    from translator import storage

    freed = storage.delete("model:custom--a--ov", cfg, types.SimpleNamespace(whisper_model=None, device="CPU", gpu_backend=""))
    check("deleting it takes it out of the list", freed > 0 and "a/ov" not in hardware.MODELS and not cfg.custom_models
          and not models.CUSTOM)
    content = {"shared_vocabulary.json": '["eng_Latn"]'}
    custom.add("a/ct2", cfg)
    check("translation model added", models.NLLB_MODELS.get("a/ct2") == "a/ct2")
    custom.forget("a/ct2", cfg)
    content = {"shared_vocabulary.json": '["__en__"]'}
    check("wrong content is refused and removed", "NLLB" in refused(custom.add, "a/ct2", cfg)
          and "a/ct2" not in models.NLLB_MODELS and not (paths.MODELS_DIR / "custom--a--ct2").exists())
    models.ensure = real
    cfg.custom_models = [{"repo": "../../x/y", "kind": "nllb", "files": []}, "junk", {"repo": "a/b"}]
    custom.register_all(cfg)
    check("damaged settings are ignored", not models.CUSTOM)

    print("ALL PASSED" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
