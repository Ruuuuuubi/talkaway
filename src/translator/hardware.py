"""First-run hardware probe: which device runs each step, which models fit, and is audio usable.

Speech recognition backends:
  OpenVINO   Intel CPU/GPU/NPU (Linux and Windows), and any other processor, also in a Mac
  DirectML   any DirectX 12 GPU on Windows: AMD, NVIDIA, Intel (stt_ort.py)

States (from the spec):
  A  NPU ready     - "NPU" in available_devices
  B  NPU blocked   - /dev/accel/accel0 exists but OpenVINO does not list "NPU"
  C  GPU ready     - "GPU" in available_devices, no NPU
  D  CPU only
State B still runs on the GPU or CPU, and carries fix instructions.
"""
from __future__ import annotations

import ctypes.util
import functools
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import cpu, languages, stt_fast, stt_tiny

NPU_NODE = Path("/dev/accel/accel0")

WHISPER_TURBO = "OpenVINO/whisper-large-v3-turbo-int8-ov"
WHISPER_SMALL = "OpenVINO/whisper-small-int8-ov"
WHISPER_LARGE = "OpenVINO/whisper-large-v3-int8-ov"

# Newer models that need no graphics card, for some languages only (stt_fast.py). Whisper runs
# beside them: it finds the language, and writes down the languages they do not know.
COHERE, NANO, PARAKEET, TINY = stt_fast.COHERE, stt_fast.NANO, stt_fast.PARAKEET, stt_fast.TINY

# Speech models the user can pick, with the device each runs best on. Accuracy measured
# 2026-12-19 on synthetic voices (character similarity, 1.00 = exact):
#   small  NPU  language A 0.85  language B 0.91  0.22 s per sentence
#   turbo  GPU  language A 0.96  language B 0.98  0.45 s
#   large  GPU  language A 0.97  language B 0.98  1.70 s
# large-v3-turbo compiles on the NPU but its first inference hits the kernel job timeout.
MODELS = {
    COHERE: {"label": "Cohere Transcribe 2 (most accurate, 14 languages)", "devices": ["GPU", "CPU"],
             "fast": True, "onnx": None, "vram_gb": 2.0, "download_gb": 1.6},
    NANO: {"label": "Cohere Nano (accurate, no graphics card needed, 14 languages)", "devices": ["CPU"],
           "fast": True, "onnx": None, "vram_gb": 0.0, "download_gb": 0.5},
    PARAKEET: {"label": "Parakeet v3 (fastest, no graphics card needed, 25 European languages)", "devices": ["CPU"],
               "fast": True, "onnx": None, "vram_gb": 0.0, "download_gb": 0.6},
    TINY: {"label": "TinyASR (least memory, no graphics card needed, 70 languages)", "devices": ["CPU"],
           "fast": True, "onnx": None, "vram_gb": 0.0, "download_gb": 0.05},
    WHISPER_SMALL: {"label": "Whisper small (about 100 languages, less accurate)", "devices": ["NPU", "GPU", "CPU"],
                    "onnx": "onnx-community/whisper-small", "vram_gb": 1.0, "download_gb": 0.8},
    WHISPER_TURBO: {"label": "Whisper turbo (accurate, about 100 languages)", "devices": ["GPU", "CPU"],
                    "onnx": "onnx-community/whisper-large-v3-turbo", "vram_gb": 3.0, "download_gb": 1.9},
    WHISPER_LARGE: {"label": "Whisper large-v3 (accurate, slow, about 100 languages)", "devices": ["GPU", "CPU"],
                    "onnx": "onnx-community/whisper-large-v3-ONNX", "vram_gb": 6.0, "download_gb": 4.7},
}
# On the NPU the small model is the only one that runs (turbo hits the driver job timeout).
_NPU_FIRST = {WHISPER_SMALL}
WHISPER_NPU = WHISPER_SMALL


def device_for(repo: str, devices: dict[str, str] | list[str], gpu_backend: str = "openvino") -> str:
    """Best available device for a speech model."""
    order = MODELS.get(repo, {"devices": ["GPU", "CPU"]})["devices"]
    if repo in _NPU_FIRST and "NPU" not in devices:
        order = ["GPU", "CPU"]
    elif repo in _NPU_FIRST:
        order = ["NPU", "CPU"]  # Intel laptop: keep the GPU for the accurate model
    for d in order:
        if d == "CPU" or d in devices:
            return d
    return "CPU"


def files_repo(repo: str, device: str, gpu_backend: str) -> str:
    """The download that `repo` really uses on `device`: on DirectML GPUs (Windows, AMD or
    NVIDIA) the fp16 ONNX export, otherwise the OpenVINO model itself."""
    if device == "GPU" and gpu_backend == "directml":
        return MODELS.get(repo, {}).get("onnx") or repo
    return repo


def is_fast(repo: str | None) -> bool:
    return bool(repo and MODELS.get(repo, {}).get("fast"))


def fast_on_gpu(repo: str | None, report) -> bool:
    """Only the full Cohere model gains from a graphics card, and only DirectML can run it there."""
    return repo == COHERE and report.device == "GPU" and report.gpu_backend == "directml"


def roomy_card(report) -> bool:
    """Room for the full Cohere model (1.8 GB) beside Whisper turbo and the language check (3.5 GB)."""
    return report.device == "GPU" and report.gpu_backend == "directml" and bool(report.gpus) \
        and report.gpus[0]["vram_gb"] >= 7.5


def best_speech_model(device: str, user: str, other: str | None, roomy: bool = False) -> str:
    """Automatic: the model for this computer and these two languages (docs/MODELS.md).
    Cohere made the fewest mistakes on any computer, above all with background noise, so it writes the
    languages it knows: the full model on a card with room for it, else Nano. With a graphics card
    Whisper turbo writes the other languages. Without one, the newer models are far more accurate than
    the small Whisper, so the one that knows most of the pair is used. TinyASR takes the languages that are
    left (tiny_languages)."""
    pair = [c for c in (user, other) if c]
    if device == "GPU":
        if any(c in stt_fast.NANO_LANGUAGES for c in pair):
            return COHERE if roomy else NANO
        return WHISPER_TURBO
    for repo in (NANO, PARAKEET):
        if all(c in stt_fast.LANGUAGES[repo] for c in pair):
            return repo
    known = {repo: sum(c in stt_fast.LANGUAGES[repo] for c in pair) for repo in (NANO, PARAKEET)}
    best = max(known, key=known.get)
    if known[best]:
        return best
    return TINY if any(c in stt_tiny.LANGUAGES for c in pair) else default_model(device)


def fast_model(config, report, other: str | None = None) -> str | None:
    """The newer model to use beside Whisper with these settings, or None: the user's choice, or, on
    Automatic (whisper_model is None), the best one for the two languages."""
    repo = config.whisper_model or best_speech_model(
        report.device, config.user_language, config.target_language or other, roomy_card(report))
    return repo if is_fast(repo) and repo != TINY else None


def tiny_languages(config, report, other: str | None = None) -> tuple[str, ...]:
    """The languages of this conversation that TinyASR writes, beside the other models. On Automatic: those that
    the newer model does not know. On a graphics card Whisper turbo keeps the ones that it writes well."""
    pair = [c for c in (config.user_language, config.target_language or other) if c]
    if config.whisper_model == TINY:
        good = stt_tiny.LANGUAGES
    elif config.whisper_model is None:
        fast = fast_model(config, report, other)
        good = (stt_tiny.BEFORE_TURBO if report.device == "GPU" else stt_tiny.LANGUAGES) - stt_fast.LANGUAGES.get(fast, frozenset())
    else:  # the user's own choice
        return ()
    return tuple(sorted({a for c in pair if c in good for a in languages.aliases(c) if a in stt_tiny.LANGUAGES}))


def best_translation_model(device: str, ram_gb: float) -> str:
    """The larger NLLB translates clearly better (docs/MODELS.md). It takes about twice as long and
    1.4 GB of memory, so it is only the first choice where speech recognition is quick anyway."""
    return "1.3B" if device == "GPU" and (ram_gb >= 15 or not ram_gb) else "600M"


def default_model(device: str) -> str:
    return {"NPU": WHISPER_NPU, "GPU": WHISPER_TURBO}.get(device, WHISPER_SMALL)


NPU_DRIVER_URL = "https://github.com/intel/linux-npu-driver/releases"
GPU_DRIVER_URL = "https://github.com/intel/compute-runtime/releases"


@dataclass
class HardwareReport:
    state: str  # "A" | "B" | "C" | "D"
    label: str  # badge text: "NPU Active" | "GPU Active" | "CPU Fallback"
    device: str  # OpenVINO device for Whisper
    whisper_model: str  # Hugging Face repo id
    devices: dict[str, str] = field(default_factory=dict)  # device -> full name
    npu_node_present: bool = False
    npu_node_accessible: bool = False
    npu_userspace_found: bool = False
    npu_compiler_found: bool = False
    gpu_userspace_found: bool = False
    pipewire_ok: bool = False
    pipewire_server: str = ""
    pipewire_missing: list[str] = field(default_factory=list)
    tailscale_installed: bool = False
    os: str = ""  # "windows" | "linux" | "mac"
    gpu_backend: str = ""  # "openvino" | "directml" | "" (no usable GPU)
    gpus: list[dict] = field(default_factory=list)  # [{"name", "vendor", "vram_gb"}]
    ram_gb: float = 0.0
    audio: str = ""  # "PipeWire" | "Windows audio" | "Mac audio" | "Linux audio" | ""
    translation_devices: list[str] = field(default_factory=lambda: ["CPU"])  # "CUDA" with an NVIDIA GPU
    recommendations: list[str] = field(default_factory=list)  # plain sentences for the setup screen
    fixes: list[str] = field(default_factory=list)  # shell lines or URLs, shown with Copy buttons
    notes: list[str] = field(default_factory=list)
    probe_seconds: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def _distro() -> str:
    try:
        text = Path("/etc/os-release").read_text()
    except OSError:
        return ""
    ids = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            ids[k] = v.strip('"').lower()
    return " ".join(filter(None, (ids.get("ID"), ids.get("ID_LIKE"))))


def _lib_present(*patterns: str) -> bool:
    dirs = ["/usr/lib64", "/usr/lib", "/usr/lib/x86_64-linux-gnu", "/usr/local/lib"]
    return any(glob.glob(f"{d}/{p}") for d in dirs for p in patterns)


def _npu_compiler_present() -> bool:
    """True if a model compiler for the NPU exists: the driver's, or OpenVINO's own plugin one.

    Older drivers ship libnpu_driver_compiler.so; 1.39 ships libopenvino_intel_npu_compiler*.so.
    """
    names = ("libnpu_driver_compiler.so*", "libopenvino_intel_npu_compiler_loader.so*")
    if _lib_present(*names):
        return True
    ld_dirs = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    if any(glob.glob(f"{d}/{n}") for d in ld_dirs for n in names):
        return True
    try:
        import openvino

        libs = Path(openvino.__file__).parent / "libs"
        return any(libs.glob("libopenvino_intel_npu_compiler.so*"))
    except ImportError:
        return False


def _openvino_devices() -> dict[str, str]:
    import openvino as ov  # imported here so a broken install shows as a clean error

    core = ov.Core()
    out = {}
    for dev in core.available_devices:
        try:
            out[dev] = str(core.get_property(dev, "FULL_DEVICE_NAME")).strip()
        except Exception:  # noqa: BLE001 - a device that cannot report its name is still a device
            out[dev] = dev
    return out


def _pipewire() -> tuple[bool, str, list[str]]:
    missing = [t for t in ("pactl", "pw-link", "pw-cat") if not shutil.which(t)]
    if "pactl" in missing:
        return False, "", missing
    try:
        info = subprocess.run(["pactl", "info"], capture_output=True, text=True, timeout=3).stdout
    except (subprocess.SubprocessError, OSError):
        return False, "", missing
    server = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("Server Name")), "")
    return ("PipeWire" in server and not missing), server, missing


# -- shared helpers ------------------------------------------------------------------------
def _find_tailscale() -> str | None:
    from . import childproc

    return childproc.find("tailscale")


def _ram_gb() -> float:
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 1024**3, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (OSError, ValueError, AttributeError):
        return 0.0


@functools.lru_cache(maxsize=1)
def small_computer() -> bool:
    """Little memory (8 GB or less) or two processor cores: choose what is light over what is nicest."""
    return 0 < _ram_gb() < 9 or cpu.cores() <= 2


def _vendor(name: str) -> str:
    n = name.lower()
    if "nvidia" in n or "geforce" in n or "quadro" in n or "rtx" in n:
        return "NVIDIA"
    if "amd" in n or "radeon" in n:
        return "AMD"
    if "intel" in n or "arc" in n.split():
        return "Intel"
    return "other"


def _windows_gpus() -> list[dict]:
    """Display adapters from the registry, with their real memory size. (WMI's AdapterRAM stops
    at 4 GB.) Virtual displays (remote desktop, streaming) have no memory size and are skipped."""
    import winreg

    key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    out = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key)
    except OSError:
        return out
    for i in range(64):
        try:
            sub = winreg.EnumKey(root, i)
        except OSError:
            break
        if not sub.isdigit():
            continue
        try:
            k = winreg.OpenKey(root, sub)
            name = str(winreg.QueryValueEx(k, "DriverDesc")[0])
        except OSError:
            continue
        mem = 0
        for value in ("HardwareInformation.qwMemorySize", "HardwareInformation.MemorySize"):
            try:
                v = winreg.QueryValueEx(k, value)[0]
                mem = int.from_bytes(v, "little") if isinstance(v, bytes) else int(v)
                if mem:
                    break
            except (OSError, ValueError, TypeError):
                continue
        if mem <= 0:
            continue
        out.append({"name": name, "vendor": _vendor(name), "vram_gb": round(mem / 1024**3, 1)})
    out.sort(key=lambda g: -g["vram_gb"])
    return out


def _cuda_devices() -> int:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001 - no CUDA runtime is the normal case
        return 0


def _recommend(r: HardwareReport) -> None:
    """Plain-language advice per step, sized by GPU memory and RAM. Also picks the default model."""
    gpu = r.gpus[0] if r.gpus else None
    if r.device == "GPU" and gpu:
        fits = [repo for repo, m in MODELS.items() if not m.get("fast") and not m.get("custom")
                and m["vram_gb"] <= max(gpu["vram_gb"], 0.1)]
        best = WHISPER_TURBO if WHISPER_TURBO in fits else (fits[0] if fits else WHISPER_SMALL)
        r.whisper_model = best
        r.recommendations.append(
            f"Speech recognition: GPU ({gpu['name']}, {gpu['vram_gb']:g} GB), "
            f"{MODELS[best]['label'].split(' (')[0]}. Fast and accurate.")
        if WHISPER_LARGE in fits:
            r.recommendations.append("Your GPU also has room for the most accurate model (large-v3). "
                                     "Options -> Test speed shows how long each model takes on this computer.")
    elif r.device == "NPU":
        r.recommendations.append("Speech recognition: the processor and the Intel NPU. The most suitable model "
                                 "for your languages is chosen when you finish this setup.")
    else:
        r.recommendations.append("Speech recognition: the processor. No graphics card is needed: the most suitable model for your languages is chosen when you finish "
                                 "this setup.")
    if "CUDA" in r.translation_devices:
        r.recommendations.append("Translation: NVIDIA GPU (CUDA) is available; the CPU is also fine.")
    else:
        r.recommendations.append("Translation and voices: the processor. They are quick there.")
    if r.ram_gb and r.ram_gb < 8:
        r.recommendations.append(f"Only {r.ram_gb:g} GB of memory: keep the standard translation model.")


def probe(override: str = "AUTO") -> HardwareReport:
    """Run the probe. `override` is the Settings compute-device choice: AUTO | NPU | GPU | CPU."""
    if sys.platform == "win32":
        return probe_windows(override)
    if sys.platform == "darwin":
        return probe_mac()
    from .audio_in import use_pipewire

    r = _probe_linux(override)
    r.os, r.ram_gb = "linux", _ram_gb()
    r.audio = "PipeWire" if use_pipewire() else _port_audio(r.notes, "Linux audio")
    r.gpu_backend = "openvino" if "GPU" in r.devices else ""
    if "GPU" in r.devices:
        r.gpus = [{"name": r.devices["GPU"], "vendor": "Intel", "vram_gb": 0.0}]
    if _cuda_devices():
        r.translation_devices = ["CPU", "CUDA"]
    _recommend_linux(r)
    return r


def _recommend_linux(r: HardwareReport) -> None:
    # Intel laptop rules measured 2026-12-19 (README); only the advice text is added here.
    if r.device != "GPU":
        return _recommend(r)
    r.recommendations.append(f"Speech recognition: {r.device}, {MODELS.get(r.whisper_model, {}).get('label', r.whisper_model)}.")
    r.recommendations.append("Translation and voices: CPU.")


def probe_mac() -> HardwareReport:
    """Mac with an Apple chip: every step runs on the processor. None of the packages the app uses
    can run these models on Apple's graphics."""
    t0 = time.perf_counter()
    notes: list[str] = []
    try:
        chip = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=3).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        chip = ""
    r = HardwareReport(
        state="D", label="CPU Fallback", device="CPU", whisper_model=default_model("CPU"),
        devices={"CPU": chip or "CPU"}, tailscale_installed=bool(_find_tailscale()), notes=notes, os="mac",
        ram_gb=_ram_gb(), audio=_port_audio(notes, "Mac audio"))
    _recommend(r)
    r.probe_seconds = round(time.perf_counter() - t0, 3)
    return r


def probe_windows(override: str = "AUTO") -> HardwareReport:
    """Windows: GPU through DirectML (AMD, NVIDIA) or OpenVINO (Intel), else the CPU."""
    from .stt_ort import directml_available

    t0 = time.perf_counter()
    notes: list[str] = []
    fixes: list[str] = []
    try:
        ov_devices = _openvino_devices()
    except Exception as e:  # noqa: BLE001
        ov_devices = {"CPU": "CPU"}
        notes.append(f"OpenVINO could not list devices: {e}")
    gpus = _windows_gpus()
    dml = directml_available()
    devices = {"CPU": ov_devices.get("CPU", "CPU")}
    if "NPU" in ov_devices:
        devices["NPU"] = ov_devices["NPU"]
    backend = ""
    top = gpus[0] if gpus else None
    if top and top["vendor"] == "Intel" and "GPU" in ov_devices:
        devices["GPU"], backend = ov_devices["GPU"], "openvino"  # measured on Intel: OpenVINO is fastest
    elif top and dml:
        devices["GPU"], backend = f"{top['name']} (DirectML)", "directml"
    elif top:
        notes.append(f"{top['name']} found, but DirectML is not available, so the GPU cannot be used. "
                     "Update the graphics driver.")
        fixes.append("https://www.amd.com/support" if top["vendor"] == "AMD" else
                     "https://www.nvidia.com/drivers" if top["vendor"] == "NVIDIA" else
                     "https://www.intel.com/content/www/us/en/download-center/home.html")

    small_gpu = backend == "directml" and top["vram_gb"] < MODELS[WHISPER_TURBO]["vram_gb"]
    if "GPU" in devices and not small_gpu:
        state, device = "C", "GPU"
    elif "NPU" in devices:
        state, device = "A", "NPU"
    else:
        state, device = "D", "CPU"
        if small_gpu:  # built-in AMD graphics: too small for turbo, and the small model gains nothing there
            notes.append(f"{top['name']} has {top['vram_gb']:g} GB of graphics memory, too little for the accurate "
                         "Whisper, so speech recognition uses the processor. Options can change this.")
    if override in ("NPU", "GPU", "CPU") and (override == "CPU" or override in devices):
        device = override
    elif override not in ("AUTO", "", None):
        notes.append(f"Requested device {override} is not available; using {device}.")

    r = HardwareReport(
        state=state, label={"NPU": "NPU Active", "GPU": "GPU Active", "CPU": "CPU Fallback"}[device],
        device=device, whisper_model=default_model(device), devices=devices,
        tailscale_installed=bool(_find_tailscale()), fixes=fixes, notes=notes,
        os="windows", gpu_backend=backend, gpus=gpus, ram_gb=_ram_gb(), audio=_port_audio(notes, "Windows audio"),
        translation_devices=["CPU", "CUDA"] if (top and top["vendor"] == "NVIDIA" and _cuda_devices()) else ["CPU"],
    )
    _recommend(r)
    r.probe_seconds = round(time.perf_counter() - t0, 3)
    return r


def _port_audio(notes: list[str], label: str) -> str:
    try:
        import sounddevice as sd

        sd.query_devices(kind="input")
        sd.query_devices(kind="output")
        return label
    except Exception as e:  # noqa: BLE001 - no microphone or no speakers
        notes.append(f"No microphone or speakers found ({e}). Phone mode and typing still work.")
        return ""


def _intel_graphics() -> bool:
    """True if a graphics device in this Linux computer is from Intel (PCI vendor 8086)."""
    for f in glob.glob("/sys/class/drm/renderD*/device/vendor"):
        try:
            if Path(f).read_text().strip() == "0x8086":
                return True
        except OSError:
            pass
    return False


def _probe_linux(override: str = "AUTO") -> HardwareReport:
    t0 = time.perf_counter()
    distro = _distro()
    devices = _openvino_devices()
    npu_present = NPU_NODE.exists()
    npu_access = npu_present and os.access(NPU_NODE, os.R_OK | os.W_OK)
    npu_userspace = _lib_present("libze_intel_npu.so*", "libze_intel_vpu.so*")
    gpu_userspace = _lib_present("libze_intel_gpu.so*", "libigdrcl.so*", "intel-opencl/libigdrcl.so*")
    has_ze_loader = bool(ctypes.util.find_library("ze_loader"))

    fixes: list[str] = []
    notes: list[str] = []

    npu_compiler = _npu_compiler_present()

    if "NPU" in devices and npu_compiler:
        state, device = "A", "NPU"
    elif "NPU" in devices:
        # OpenVINO lists the NPU, but nothing can compile a model for it. Seen on Fedora 45:
        # its intel-npu-driver package ships the user-mode driver without the compiler.
        state = "B"
        device = "GPU" if "GPU" in devices else "CPU"
        notes.append("The NPU driver is installed, but the NPU compiler library is missing, "
                     "so no model can run on the NPU. Unpack the upstream release's "
                     "intel-level-zero-npu and intel-driver-compiler-npu libraries into "
                     "~/.local/share/talkaway/npu-driver/<version>/lib")
        fixes.append(NPU_DRIVER_URL)
    elif npu_present:
        state = "B"
        device = "GPU" if "GPU" in devices else "CPU"
        notes.append("An Intel NPU was found, but OpenVINO cannot use it yet.")
        if not npu_access:
            notes.append("Your user has no access to /dev/accel/accel0.")
            fixes.append("sudo usermod -a -G render $USER   # then log out and back in")
        if not (npu_userspace and has_ze_loader):
            notes.append("The NPU user-space driver (Level Zero) is not installed.")
            if "fedora" in distro:
                fixes.append("sudo dnf install intel-npu-driver oneapi-level-zero")
            else:
                fixes.append(NPU_DRIVER_URL)
    elif "GPU" in devices:
        state, device = "C", "GPU"
    else:
        state, device = "D", "CPU"

    if "GPU" not in devices and _intel_graphics() and not gpu_userspace:
        notes.append("An Intel GPU is present, but its compute runtime is not installed.")
        if "fedora" in distro:
            fixes.append("sudo dnf install intel-compute-runtime intel-level-zero")
        else:
            fixes.append(GPU_DRIVER_URL)

    # Manual override from Settings, if that device exists.
    if override in ("NPU", "GPU", "CPU") and (override == "CPU" or override in devices):
        device = override
    elif override not in ("AUTO", "", None):
        notes.append(f"Requested device {override} is not available; using {device}.")

    # Quality first: with a GPU, speech recognition uses large-v3-turbo there. The NPU then
    # runs nothing; it is used when there is no GPU, or when the user picks the fast model.
    if override in ("AUTO", "", None) and "GPU" in devices:
        device = "GPU"
    model = default_model(device)
    label = {"NPU": "NPU Active", "GPU": "GPU Active", "CPU": "CPU Fallback"}[device]

    pw_ok, pw_server, pw_missing = _pipewire()

    return HardwareReport(
        state=state,
        label=label,
        device=device,
        whisper_model=model,
        devices=devices,
        npu_node_present=npu_present,
        npu_node_accessible=npu_access,
        npu_userspace_found=npu_userspace and has_ze_loader,
        npu_compiler_found=npu_compiler,
        gpu_userspace_found=gpu_userspace,
        pipewire_ok=pw_ok,
        pipewire_server=pw_server,
        pipewire_missing=pw_missing,
        tailscale_installed=bool(_find_tailscale()),
        fixes=fixes,
        notes=notes,
        probe_seconds=round(time.perf_counter() - t0, 3),
    )
