#!/usr/bin/env python3
"""Cross-platform installer (macOS / Windows / Linux).

Detects the OS, CPU architecture and GPU, then creates a virtual environment
with the right PyTorch build (CUDA / ROCm / Apple MPS / CPU) and the selected
feature groups.

Runs on any Python >= 3.8 using only the standard library. If no suitable
Python (3.10-3.12) is installed, it gets one via `uv` (bootstrapped
automatically if missing).

Usage:
    python install.py                          # attack + Kokoro TTS, auto-detect GPU
    python install.py --extras attack,kokoro,f5
    python install.py --all                    # every feature group
    python install.py --accelerator cpu        # force CPU-only PyTorch
    python install.py --dry-run                # show what would happen
    python install.py --with-aasist2           # optional original fairseq backend for AASIST2 (Linux, Python 3.10)
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.request
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WINDOWS = platform.system() == "Windows"
SUPPORTED_PYTHONS = ["3.11", "3.12", "3.10"]  # preference order
ALL_EXTRAS = ["attack", "kokoro", "f5", "coqui", "use", "analysis", "aesthetics", "mcp", "dev"]
DEFAULT_EXTRAS = ["attack", "kokoro"]
# Extras that need the attack stack (torch etc.) as well.
NEEDS_ATTACK = {"kokoro", "f5", "coqui", "use", "analysis", "aesthetics"}
# Extras that pull torchaudio (must come from the same index as torch).
NEEDS_TORCHAUDIO = {"f5", "coqui"}
NLTK_DATA = ["averaged_perceptron_tagger_eng", "averaged_perceptron_tagger",
             "universal_tagset", "wordnet", "omw-1.4"]
CUDA_TAGS = ["cu130", "cu129", "cu128", "cu126", "cu124", "cu121", "cu118"]
CACHE_DIR = Path(os.environ.get("LING_ADV_CACHE_DIR") or (Path.home() / ".cache" / "audio_linguistic_adversarial"))


# ----------------------------------------------------------------------------- utils
def log(msg=""):
    print(msg, flush=True)


def step(msg):
    log("\n==> " + msg)


def warn(msg):
    log("[warning] " + msg)


def die(msg):
    log("[error] " + msg)
    sys.exit(1)


def run(cmd, dry=False, check=True, env=None):
    printable = " ".join('"%s"' % c if " " in str(c) else str(c) for c in cmd)
    log("$ " + printable)
    if dry:
        return 0
    res = subprocess.run([str(c) for c in cmd], env=env)
    if check and res.returncode != 0:
        die("command failed (exit %d): %s" % (res.returncode, printable))
    return res.returncode


def capture(cmd):
    try:
        out = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=30)
        return out.returncode, (out.stdout or "") + (out.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def venv_python(venv_dir):
    return venv_dir / ("Scripts/python.exe" if IS_WINDOWS else "bin/python")


def python_version_of(python_exe):
    code, out = capture([python_exe, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"])
    return out.strip() if code == 0 else None


# ----------------------------------------------------------------------- detection
def detect_platform():
    system = platform.system()  # Darwin / Windows / Linux
    machine = platform.machine().lower()
    machine = {"amd64": "x86_64", "aarch64": "arm64"}.get(machine, machine)
    info = {
        "os": system,
        "os_version": platform.release(),
        "machine": machine,
        "python_running_installer": platform.python_version(),
        "nvidia_gpu": None,
        "nvidia_driver_cuda": None,
        "rocm": False,
        "apple_silicon": False,
        "rosetta": False,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "uv": shutil.which("uv"),
    }

    if system == "Darwin":
        code, out = capture(["sysctl", "-n", "sysctl.proc_translated"])
        info["rosetta"] = code == 0 and out.strip() == "1"
        info["apple_silicon"] = machine == "arm64" or info["rosetta"]

    if system in ("Linux", "Windows") and shutil.which("nvidia-smi"):
        code, out = capture(["nvidia-smi"])
        if code == 0:
            m = re.search(r"CUDA Version:\s*([\d.]+)", out)
            info["nvidia_driver_cuda"] = m.group(1) if m else None
            code, names = capture(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
            info["nvidia_gpu"] = names.strip().splitlines()[0] if code == 0 and names.strip() else "NVIDIA GPU"

    if system == "Linux" and (shutil.which("rocminfo") or Path("/opt/rocm").exists()):
        info["rocm"] = True
    return info


def choose_accelerator(info, requested):
    if requested != "auto":
        return requested
    if info["os"] == "Darwin":
        return "mps" if info["apple_silicon"] else "cpu"
    if info["nvidia_gpu"]:
        return "cuda"
    if info["rocm"]:
        return "rocm"
    return "cpu"


def validate(info, accel, extras, args):
    if info["os"] not in ("Darwin", "Windows", "Linux"):
        die("Unsupported OS: %s" % info["os"])
    if accel == "mps" and info["os"] != "Darwin":
        die("--accelerator mps is only available on macOS.")
    if accel == "rocm" and info["os"] != "Linux":
        die("ROCm builds of PyTorch are Linux-only.")
    if accel == "cuda" and info["os"] == "Darwin":
        die("CUDA is not available on macOS; use mps or cpu.")
    if info["os"] == "Darwin" and info["machine"] == "x86_64" and not info["rosetta"]:
        warn("Intel Macs only get PyTorch <= 2.2 from pip; recent transformers / sentence-transformers "
             "may not resolve. Apple Silicon, Linux or Windows is recommended.")
    if info["rosetta"]:
        warn("This Python runs under Rosetta (x86_64 on Apple Silicon). The environment will be created "
             "for arm64 via uv where possible; prefer a native arm64 Python.")
    if info["os"] == "Windows" and info["machine"] == "arm64":
        warn("Windows on ARM: PyTorch wheels are limited; CPU-only, and some packages may need to build from source.")
    if args.with_aasist2 and not (info["os"] == "Linux"):
        warn("--with-aasist2 only adds the original fairseq backend for AASIST2, which installs on Linux "
             "(Python 3.10). Skipping it: AASIST2 already runs on every platform via transformers.")
        args.with_aasist2 = False
    if "f5" in extras and not info["ffmpeg"]:
        warn("F5-TTS uses torchcodec, which needs FFmpeg (shared libraries) on the system. " + ffmpeg_hint(info))
    if "coqui" in extras:
        warn("CoquiTTS uses XTTS v2 weights under the Coqui Public Model License (non-commercial use, "
             "https://coqui.ai/cpml). Set COQUI_TOS_AGREED=1 in .env once you accept it.")
    if "coqui" in extras and accel in ("cpu", "mps"):
        warn("XTTS v2 is very slow without an NVIDIA GPU.")


def ffmpeg_hint(info):
    if info["os"] == "Darwin":
        return "Install with: brew install ffmpeg  (or: conda install -c conda-forge ffmpeg)"
    if info["os"] == "Windows":
        return "Install a *shared* FFmpeg build and add its bin/ to PATH (or: conda install -c conda-forge ffmpeg)."
    return "Install with your package manager, e.g. sudo apt install ffmpeg  (or: conda install -c conda-forge ffmpeg)"


# ------------------------------------------------------------------------- uv
def uv_supports_torch_backend(uv):
    code, out = capture([uv, "pip", "install", "--help"])
    return code == 0 and "--torch-backend" in out


def bootstrap_uv(dry):
    """Install uv into a private bootstrap venv (no system changes)."""
    bdir = CACHE_DIR / "bootstrap-uv"
    uv = bdir / ("Scripts/uv.exe" if IS_WINDOWS else "bin/uv")
    if uv.exists():
        return str(uv)
    step("uv not found; bootstrapping it into %s" % bdir)
    if dry:
        return str(uv)
    try:
        venv.create(str(bdir), with_pip=True, clear=True)
    except Exception as e:
        warn("Could not create bootstrap venv (%s). On Debian/Ubuntu: sudo apt install python3-venv" % e)
        return None
    if run([venv_python(bdir), "-m", "pip", "install", "--quiet", "--upgrade", "uv"], check=False) != 0:
        warn("pip install uv failed.")
        return None
    return str(uv) if uv.exists() else None


# --------------------------------------------------------------- python discovery
def find_compatible_python(preferred):
    """For pip mode: find an installed Python 3.10-3.12 interpreter."""
    wanted = [preferred] if preferred else SUPPORTED_PYTHONS
    cands = []
    for ver in wanted:
        if IS_WINDOWS and shutil.which("py"):
            code, out = capture(["py", "-%s" % ver, "-c", "import sys; print(sys.executable)"])
            if code == 0 and out.strip():
                cands.append(out.strip().splitlines()[-1])
        exe = shutil.which("python%s" % ver)
        if exe:
            cands.append(exe)
    cands.append(sys.executable)
    for exe in cands:
        v = python_version_of(exe)
        if v and v in wanted:
            return exe, v
    return None, None


# --------------------------------------------------------------- torch index (pip mode)
def url_ok(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=15) as r:
            return r.status == 200
    except Exception:
        return False


def pip_torch_index(info, accel):
    """Return the --index-url for torch in pip mode, or None for PyPI default."""
    if accel == "mps":
        return None  # PyPI macOS wheels include MPS
    if accel == "cpu":
        return None if info["os"] == "Darwin" else "https://download.pytorch.org/whl/cpu"
    if accel == "rocm":
        die("ROCm in pip mode: pass --torch-index-url https://download.pytorch.org/whl/rocmX.Y (or use uv mode).")
    driver = info["nvidia_driver_cuda"]
    drv = tuple(int(x) for x in driver.split(".")[:2]) if driver else (99, 0)
    for tag in CUDA_TAGS:
        num = tag[2:]
        tag_ver = (int(num[:-1]), int(num[-1]))
        if tag_ver > drv:
            continue
        url = "https://download.pytorch.org/whl/%s" % tag
        if url_ok(url + "/torch/"):
            log("Using PyTorch index %s (driver supports CUDA %s)" % (url, driver))
            return url
    warn("No matching CUDA index found; falling back to CPU PyTorch.")
    return "https://download.pytorch.org/whl/cpu"


# ------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Cross-platform installer for audio_linguistic_adversarial")
    ap.add_argument("--extras", default=",".join(DEFAULT_EXTRAS),
                    help="Comma-separated feature groups: %s (default: %s). Use 'none' for the API-only core."
                    % (",".join(ALL_EXTRAS), ",".join(DEFAULT_EXTRAS)))
    ap.add_argument("--all", action="store_true", help="Install every feature group")
    ap.add_argument("--accelerator", default="auto", choices=["auto", "cpu", "cuda", "rocm", "mps"],
                    help="PyTorch build to install (default: auto-detect)")
    ap.add_argument("--torch-index-url", default=None, help="Explicit PyTorch wheel index (advanced)")
    ap.add_argument("--venv", default=str(ROOT / ".venv"), help="Virtual environment directory (default: .venv)")
    ap.add_argument("--python", default=None, choices=SUPPORTED_PYTHONS, help="Python version for the venv")
    ap.add_argument("--no-uv", action="store_true", help="Use venv + pip instead of uv (needs Python 3.10-3.12 installed)")
    ap.add_argument("--recreate", action="store_true", help="Delete and recreate the venv")
    ap.add_argument("--with-aasist2", action="store_true",
                    help="Also install the original fairseq backend for AASIST2 (Linux only; not needed to run AASIST2)")
    ap.add_argument("--download-models", action="store_true", help="Pre-download detector checkpoints")
    ap.add_argument("--skip-verify", action="store_true", help="Skip the post-install import check")
    ap.add_argument("--dry-run", action="store_true", help="Print the plan without changing anything")
    args = ap.parse_args()

    extras = ALL_EXTRAS[:] if args.all else [e.strip() for e in args.extras.split(",") if e.strip() and e.strip() != "none"]
    unknown = [e for e in extras if e not in ALL_EXTRAS]
    if unknown:
        die("Unknown extras %s; choose from %s" % (unknown, ALL_EXTRAS))
    if NEEDS_ATTACK & set(extras) and "attack" not in extras:
        extras.insert(0, "attack")
    if args.with_aasist2 and "attack" not in extras:
        extras.insert(0, "attack")

    step("Detecting platform")
    info = detect_platform()
    accel = choose_accelerator(info, args.accelerator)
    for k, v in info.items():
        log("  %-26s %s" % (k, v))
    log("  %-26s %s" % ("accelerator", accel))
    log("  %-26s %s" % ("extras", ",".join(extras) or "(core only)"))
    validate(info, accel, extras, args)

    py_ver = args.python or ("3.10" if args.with_aasist2 else "3.11")
    if args.with_aasist2 and py_ver != "3.10":
        warn("fairseq needs Python 3.10; using 3.10 for the venv.")
        py_ver = "3.10"
    needs_torch = "attack" in extras

    venv_dir = Path(args.venv).resolve()
    vpy = venv_python(venv_dir)

    # --- tool selection
    uv = None
    if not args.no_uv:
        uv = info["uv"] or bootstrap_uv(args.dry_run)
        if not uv:
            warn("Falling back to venv + pip.")

    # --- virtual environment
    step("Preparing virtual environment at %s" % venv_dir)
    if venv_dir.exists():
        if not (venv_dir / "pyvenv.cfg").exists():
            die("%s exists but is not a virtual environment; choose another --venv." % venv_dir)
        existing = python_version_of(vpy)
        if args.recreate or existing not in SUPPORTED_PYTHONS or (args.python and existing != args.python) \
                or (args.with_aasist2 and existing != "3.10"):
            if not args.recreate:
                die("Existing venv uses Python %s (need %s). Re-run with --recreate to rebuild it."
                    % (existing, py_ver))
            log("Removing existing venv (--recreate)")
            if not args.dry_run:
                shutil.rmtree(venv_dir)
        else:
            log("Reusing existing venv (Python %s)" % existing)
            py_ver = existing

    if not venv_dir.exists():
        if uv:
            run([uv, "venv", venv_dir, "--python", py_ver, "--seed"], dry=args.dry_run)
        else:
            exe, found = find_compatible_python(args.python or (py_ver if args.with_aasist2 else None))
            if not exe:
                die("No Python %s found. Install one (python.org, or `uv`), or drop --no-uv so the installer "
                    "can fetch it automatically." % "/".join(SUPPORTED_PYTHONS))
            py_ver = found
            run([exe, "-m", "venv", venv_dir], dry=args.dry_run)

    # --- install
    step("Installing packages")
    spec = "%s[%s]" % (ROOT, ",".join(extras)) if extras else str(ROOT)
    torch_pkgs = ["torch"] + (["torchaudio"] if NEEDS_TORCHAUDIO & set(extras) else [])

    if uv:
        base = [uv, "pip", "install", "--python", vpy]
        if needs_torch and args.torch_index_url:
            run(base + torch_pkgs + ["--index-url", args.torch_index_url], dry=args.dry_run)
            run(base + ["-e", spec], dry=args.dry_run)
        elif needs_torch and uv_supports_torch_backend(uv):
            backend = {"cpu": "cpu", "cuda": "auto", "rocm": "auto", "mps": None}[accel]
            if info["os"] == "Darwin":
                backend = None  # PyPI wheels (CPU + MPS)
            extra_flags = ["--torch-backend", backend] if backend else []
            run(base + ["-e", spec] + extra_flags, dry=args.dry_run)
        else:
            if needs_torch:
                idx = pip_torch_index(info, accel)
                run(base + torch_pkgs + (["--index-url", idx] if idx else []), dry=args.dry_run)
            run(base + ["-e", spec], dry=args.dry_run)
    else:
        pip = [vpy, "-m", "pip", "install"]
        run(pip + ["--upgrade", "pip"], dry=args.dry_run)
        if needs_torch:
            idx = args.torch_index_url or pip_torch_index(info, accel)
            run(pip + torch_pkgs + (["--index-url", idx] if idx else []), dry=args.dry_run)
        run(pip + ["-e", spec], dry=args.dry_run)

    if args.with_aasist2:
        step("Installing the original fairseq backend for AASIST2 (Linux)")
        inst = [uv, "pip", "install", "--python", vpy] if uv else [vpy, "-m", "pip", "install"]
        # The bundled fairseq's setup.py leaves hydra-core out of install_requires.
        run(inst + ["cython", "setuptools", "wheel", "hydra-core>=1.0.7,<1.1", "omegaconf<2.1"], dry=args.dry_run)
        run(inst + ["--no-build-isolation", "-e", ROOT / "fairseq"], dry=args.dry_run)

    # --- post-install data
    if "attack" in extras:
        step("Downloading NLTK data used by TextAttack")
        code = "import nltk\nfor r in %r:\n    nltk.download(r, quiet=True)\nprint('nltk data ok')" % NLTK_DATA
        run([vpy, "-c", code], dry=args.dry_run, check=False)

    if args.download_models and "attack" in extras:
        step("Pre-downloading detector checkpoints")
        names = ["rawnet2_path", "clad_path", "aasist2_path"] + (["wav2net2_path"] if args.with_aasist2 else [])
        code = "import vars as v\nfor n in %r:\n    print(v.ensure_checkpoint(getattr(v, n)))" % names
        run([vpy, "-c", code], dry=args.dry_run)

    env_file = ROOT / ".env"
    if not env_file.exists() and (ROOT / ".env_example").exists() and not args.dry_run:
        shutil.copy(ROOT / ".env_example", env_file)
        log("\nCreated .env from .env_example (fill in API keys as needed).")

    # --- verify
    if not args.skip_verify and not args.dry_run:
        step("Verifying installation")
        checks = {"core": "import api_detector, requests, numpy, soundfile"}
        if "attack" in extras:
            checks["attack"] = "import platform_utils, textattack, transformers, sentence_transformers, librosa"
        if "kokoro" in extras:
            checks["kokoro"] = "import kokoro"
        if "f5" in extras:
            checks["f5"] = "import f5_tts"
        if "coqui" in extras:
            checks["coqui"] = "import TTS"
        if "use" in extras:
            checks["use"] = "import tensorflow, tensorflow_hub"
        if "analysis" in extras:
            # xgboost / lightgbm load lazily in analysis.run (macOS libomp handling there)
            checks["analysis"] = "import pandas, statsmodels, sklearn, textstat, analysis.run"
        if "aesthetics" in extras:
            checks["aesthetics"] = "import audiobox_aesthetics"
        if "mcp" in extras:
            checks["mcp"] = "import ling_adv_mcp.server"
        if args.with_aasist2:
            checks["aasist2"] = "import fairseq"
        failed = []
        for name, code in checks.items():
            ok = run([vpy, "-c", code], check=False) == 0
            log("  %-8s %s" % (name, "OK" if ok else "FAILED"))
            if not ok:
                failed.append(name)
        if "attack" in extras:
            run([vpy, "-m", "platform_utils"], check=False)
        if failed:
            die("Some components failed to import: %s" % ", ".join(failed))

    if not args.dry_run:
        (venv_dir / "ling_adv_install.json").write_text(json.dumps(
            {"platform": info, "accelerator": accel, "extras": extras, "aasist2": args.with_aasist2,
             "python": py_ver, "used_uv": bool(uv)}, indent=2))

    activate = (r"%s\Scripts\activate" % venv_dir) if IS_WINDOWS else ("source %s/bin/activate" % venv_dir)
    step("Done")
    log("Activate the environment:\n    %s" % activate)
    if "attack" in extras:
        log("Then run, e.g.:\n    python attack.py -d RAWNET2 -t KokoroTTS --num-examples 5")
    log("Probe a detector API:\n    python probe_api.py --api-config configs/api_detector.example.json --audio voice_profiles/male.wav")


if __name__ == "__main__":
    main()
