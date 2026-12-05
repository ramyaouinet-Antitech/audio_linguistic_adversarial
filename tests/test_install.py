"""Installer logic tests (no network, no package installs)."""
import argparse
import platform
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import install  # noqa: E402


def test_detect_platform_matches_host():
    info = install.detect_platform()
    assert info["os"] == platform.system()
    assert info["machine"] in ("x86_64", "arm64") or info["machine"]


@pytest.mark.parametrize("info,expected", [
    ({"os": "Darwin", "apple_silicon": True, "nvidia_gpu": None, "rocm": False}, "mps"),
    ({"os": "Darwin", "apple_silicon": False, "nvidia_gpu": None, "rocm": False}, "cpu"),
    ({"os": "Windows", "apple_silicon": False, "nvidia_gpu": "RTX", "rocm": False}, "cuda"),
    ({"os": "Windows", "apple_silicon": False, "nvidia_gpu": None, "rocm": False}, "cpu"),
    ({"os": "Linux", "apple_silicon": False, "nvidia_gpu": None, "rocm": True}, "rocm"),
    ({"os": "Linux", "apple_silicon": False, "nvidia_gpu": "A100", "rocm": False}, "cuda"),
])
def test_choose_accelerator(info, expected):
    assert install.choose_accelerator(info, "auto") == expected
    assert install.choose_accelerator(info, "cpu") == "cpu"


def test_aasist2_skipped_off_linux():
    info = {"os": "Darwin", "machine": "arm64", "rosetta": False, "ffmpeg": True}
    args = argparse.Namespace(with_aasist2=True)
    install.validate(info, "mps", ["attack"], args)
    assert args.with_aasist2 is False


def test_dry_run_succeeds(tmp_path):
    out = subprocess.run([sys.executable, str(ROOT / "install.py"), "--dry-run", "--venv", str(tmp_path / "v")],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "Installing packages" in out.stdout
