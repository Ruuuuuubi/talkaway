"""Models the user adds by a Hugging Face link: checked first, then downloaded.

Only formats the app can already run are accepted, and only the known files are downloaded.
They hold weights and graphs, never Python code, so adding a model cannot run a program:
  whisper-ov    Whisper converted for OpenVINO  (processor, Intel graphics)
  whisper-onnx  Whisper as fp16 ONNX            (AMD, NVIDIA and Intel graphics on Windows)
  nllb          NLLB-200 converted for CTranslate2 (translation)
"""
from __future__ import annotations

import json
import re
import shutil

from . import hardware, models
from .stt_ort import ONNX_FILES

_NAME = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}")
KINDS = {"whisper-ov": "Speech recognition", "whisper-onnx": "Speech recognition", "nllb": "Translation"}
NLLB_NEEDED = ["model.bin", "config.json", "sentencepiece.bpe.model"]
VOCAB = ("shared_vocabulary.txt", "shared_vocabulary.json")
FORMATS = ("The app can use Whisper models converted for OpenVINO or ONNX (fp16), and NLLB-200 models "
           "converted for CTranslate2.")


class NotUsable(ValueError):
    """The link does not lead to a model this app can run. The text says why."""


def parse(link: str) -> str:
    """'https://huggingface.co/owner/name/tree/main' or 'owner/name' -> 'owner/name'."""
    s = link.strip().split("?")[0].split("#")[0]
    m = re.fullmatch(r"(?:https?://)?(?:www\.)?(huggingface\.co|hf\.co)/(.+)", s)
    if m:
        s = "/".join(m[2].strip("/").split("/")[:2])
    elif "://" in s:
        raise NotUsable("Only links to huggingface.co work here.")
    if not _NAME.fullmatch(s) or ".." in s or s.split("/")[0] in ("datasets", "spaces"):
        raise NotUsable("Paste a link to a model page, like https://huggingface.co/owner/model-name.")
    return s


def kind_of(files: set[str]) -> str | None:
    if set(models._OV_FILES) <= files:
        return "whisper-ov"
    if set(ONNX_FILES) <= files:
        return "whisper-onnx"
    if set(NLLB_NEEDED) <= files and any(v in files for v in VOCAB):
        return "nllb"
    return None


def wanted_files(kind: str, files: set[str]) -> list[str]:
    if kind == "whisper-ov":
        extra = {"config.json", "openvino_tokenizer.bin", "openvino_detokenizer.bin", "preprocessor_config.json",
                 "tokenizer.json", "tokenizer_config.json", "openvino_decoder_with_past_model.xml",
                 "openvino_decoder_with_past_model.bin", "openvino_config.json"}
        return models._OV_FILES + sorted(extra & files)
    if kind == "whisper-onnx":
        # Large exports keep their weights in a second file beside the graph.
        return ONNX_FILES + sorted(f for f in files if re.fullmatch(
            r"onnx/(encoder_model|decoder_model|decoder_with_past_model)_fp16\.onnx_data(_\d+)?", f))
    return NLLB_NEEDED + [v for v in VOCAB if v in files][:1] + sorted({"special_tokens_map.json"} & files)


def _why_not(files: set[str]) -> str:
    if any(f.endswith((".safetensors", ".pt", ".pth", ".gguf")) or f == "pytorch_model.bin" for f in files):
        return ("This is the original version of a model, in a format the app cannot run. Look on Hugging Face "
                "for a converted copy: search for the model's name with \"openvino\", \"onnx\" or \"ct2\". " + FORMATS)
    return "The app cannot run this model. " + FORMATS


def inspect(link: str, gpu_backend: str = "") -> dict:
    """What the link leads to, without downloading the model. Raises NotUsable with the reason."""
    repo = parse(link)
    if repo in hardware.MODELS or repo in models.NLLB_MODELS.values() or any(
            repo == m.get("onnx") for m in hardware.MODELS.values()):
        raise NotUsable("This model is already in the list.")
    from huggingface_hub import HfApi
    from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

    try:
        info = HfApi().model_info(repo, files_metadata=True)
    except GatedRepoError as e:
        raise NotUsable("This model needs a Hugging Face account and permission, so the app cannot download it.") from e
    except RepositoryNotFoundError as e:
        raise NotUsable(f"There is no public model called {repo} on Hugging Face.") from e
    except Exception as e:  # noqa: BLE001 - offline, time-out
        raise NotUsable("Hugging Face could not be reached. Check the internet connection.") from e
    sizes = {s.rfilename: int(s.size or 0) for s in info.siblings or []}
    kind = kind_of(set(sizes))
    if kind is None:
        raise NotUsable(_why_not(set(sizes)))
    if kind == "whisper-onnx" and gpu_backend != "directml":
        raise NotUsable("This version is for graphics cards on Windows, and this computer cannot use it. "
                        "Look for the same model converted for OpenVINO.")
    files = wanted_files(kind, set(sizes))
    card = getattr(info, "card_data", None)
    return {"repo": repo, "kind": kind, "use": KINDS[kind], "mb": round(sum(sizes[f] for f in files) / 2**20),
            "licence": str((card.get("license") if card else None) or "not stated"), "files": files,
            "revision": info.sha}


def _check_content(entry: dict) -> None:
    """After the download: is it really the kind of model its file names promise?"""
    d = models.local_dir(entry["repo"])
    try:
        if entry["kind"] == "nllb":
            vocab = next(d / v for v in VOCAB if (d / v).is_file()).read_text(encoding="utf-8")
            ok, why = "eng_Latn" in vocab, "It is a translation model, but not an NLLB-200 one."
        else:
            gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8"))
            ok, why = len(gen.get("lang_to_id") or {}) > 1, "It is a Whisper model for one language only."
    except (OSError, ValueError, StopIteration):
        ok, why = False, "Its files could not be read."
    if not ok:
        raise NotUsable(why)


def _valid(entry) -> bool:
    return (isinstance(entry, dict) and entry.get("kind") in KINDS and isinstance(entry.get("files"), list)
            and isinstance(entry.get("repo"), str) and bool(_NAME.fullmatch(entry["repo"])) and ".." not in entry["repo"])


def register(entry: dict, gpu_backend: str = "") -> None:
    """Put an added model in the same tables as the built-in ones, so everything else just works."""
    repo, name = entry["repo"], entry["repo"].split("/")[-1]
    models.CUSTOM[repo] = entry
    if entry["kind"] == "nllb":
        models.NLLB_MODELS[repo] = repo
        return
    onnx = entry["kind"] == "whisper-onnx"
    hardware.MODELS[repo] = {"label": f"{name} (added by you)", "devices": ["GPU"] if onnx else ["CPU"] if gpu_backend == "directml" else ["GPU", "CPU"],
                             "onnx": repo if onnx else None, "vram_gb": 0.0, "custom": True,
                             "download_gb": round(entry.get("mb", 0) / 1024, 1)}


def register_all(config, gpu_backend: str = "") -> None:
    for entry in config.custom_models:
        if _valid(entry):
            register(entry, gpu_backend)


def add(link: str, config, gpu_backend: str = "", progress=None) -> dict:
    """Check, download, check the content, then remember it. Leaves nothing behind if it fails."""
    entry = inspect(link, gpu_backend)
    models.CUSTOM[entry["repo"]] = entry  # the download needs its file list
    try:
        models.ensure(entry["repo"], progress)
        _check_content(entry)
    except NotUsable:
        forget(entry["repo"], config)
        raise
    except Exception:
        models.CUSTOM.pop(entry["repo"], None)  # a broken download may be continued later
        raise
    register(entry, gpu_backend)
    config.custom_models = [e for e in config.custom_models if e.get("repo") != entry["repo"]] + [entry]
    config.save()
    return entry


def forget(repo: str, config) -> None:
    """Delete an added model's files and take it out of the lists."""
    if repo not in models.CUSTOM:
        raise ValueError("Unknown model")
    shutil.rmtree(models.local_dir(repo), ignore_errors=True)
    models.CUSTOM.pop(repo, None)
    models.NLLB_MODELS.pop(repo, None)
    if hardware.MODELS.get(repo, {}).get("custom"):
        hardware.MODELS.pop(repo)
    if any(e.get("repo") == repo for e in config.custom_models):
        config.custom_models = [e for e in config.custom_models if e.get("repo") != repo]
        config.save()
