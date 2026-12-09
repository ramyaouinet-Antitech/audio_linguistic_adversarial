#!/usr/bin/env python3
"""Install ling-adv-mcp into a local virtual environment (.venv).

Detects the OS and GPU, installs the matching PyTorch build, the package, and
the NLTK data the attacks need. Runs on any Python >= 3.8 using only the
standard library; fetches Python 3.12 via uv if no suitable one is present.

    python install.py                 # auto-detect GPU
    python install.py --accelerator cpu
    python install.py --with-use      # also the Universal Sentence Encoder extra
    python install.py --dry-run

For most users, `pipx install ling-adv-mcp` or Docker is easier (see README).
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WIN = platform.system() == "Windows"
PY_VERSION = "3.12"
CUDA_TAGS = ["cu124", "cu121", "cu118"]  # newest first
NLTK = ["averaged_perceptron_tagger_eng", "stopwords", "wordnet", "omw-1.4", "punkt", "punkt_tab"]


def run(cmd, dry=False, check=True):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    if dry:
        return 0
    code = subprocess.run([str(c) for c in cmd]).returncode
    if check and code:
        sys.exit(f"command failed (exit {code})")
    return code


def have(cmd):
    return shutil.which(cmd) is not None


def detect_accelerator():
    if platform.system() == "Darwin":
        return "mps" if platform.machine() == "arm64" else "cpu"
    if have("nvidia-smi") and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0:
        return "cuda"
    return "cpu"


def torch_index(accel):
    if accel in ("mps", "cuda-default"):
        return None
    if accel == "cpu":
        return None if platform.system() == "Darwin" else "https://download.pytorch.org/whl/cpu"
    if accel == "cuda":
        return "https://download.pytorch.org/whl/" + CUDA_TAGS[0]
    return None


def bootstrap_uv(dry):
    if have("uv"):
        return "uv"
    bdir = ROOT / ".uv-bootstrap"
    uv = bdir / ("Scripts/uv.exe" if IS_WIN else "bin/uv")
    if uv.exists():
        return str(uv)
    print("==> bootstrapping uv")
    if dry:
        return str(uv)
    venv.create(str(bdir), with_pip=True, clear=True)
    run([bdir / ("Scripts/python.exe" if IS_WIN else "bin/python"), "-m", "pip", "install", "-q", "-U", "uv"])
    return str(uv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accelerator", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    ap.add_argument("--venv", default=str(ROOT / ".venv"))
    ap.add_argument("--with-use", action="store_true", help="also install the USE similarity extra")
    ap.add_argument("--with-f5", action="store_true", help="also install F5-TTS (voice cloning)")
    ap.add_argument("--with-coqui", action="store_true", help="also install Coqui XTTS v2 (voice cloning, non-commercial)")
    ap.add_argument("--recreate", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    accel = detect_accelerator() if args.accelerator == "auto" else args.accelerator
    print(f"==> OS={platform.system()} machine={platform.machine()} accelerator={accel}")

    uv = bootstrap_uv(args.dry_run)
    venv_dir = Path(args.venv)
    vpy = venv_dir / ("Scripts/python.exe" if IS_WIN else "bin/python")
    if args.recreate and venv_dir.exists() and not args.dry_run:
        shutil.rmtree(venv_dir)
    if not venv_dir.exists() or args.dry_run:
        run([uv, "venv", venv_dir, "--python", PY_VERSION, "--seed"], dry=args.dry_run)

    base = [uv, "pip", "install", "--python", vpy]
    idx = torch_index(accel)
    if idx:
        run(base + ["torch", "--index-url", idx], dry=args.dry_run)
    extras = [e for e, on in [("use", args.with_use), ("f5", args.with_f5), ("coqui", args.with_coqui)] if on]
    run(base + ["-e", str(ROOT) + (f"[{','.join(extras)}]" if extras else "")], dry=args.dry_run)

    print("==> downloading NLTK data for the attacks")
    code = "import nltk\n" + "".join(f"nltk.download({r!r}, quiet=True)\n" for r in NLTK) + "print('nltk ok')"
    run([vpy, "-c", code], dry=args.dry_run, check=False)

    if not args.dry_run:
        print("==> verifying")
        run([vpy, "-c", "import ling_adv_mcp.server, ling_adv_mcp.engine; print('import ok')"], check=False)

    exe = venv_dir / ("Scripts/ling-adv-mcp.exe" if IS_WIN else "bin/ling-adv-mcp")
    print(f"\n==> Done.\nRegister a detector:\n    {exe} add-target --name mine --url URL "
          f"--score-path result.fake_probability --authorization 'internal test'\n"
          f"Connect to Claude Code:\n    claude mcp add ling-adv -- {exe}")


if __name__ == "__main__":
    main()
