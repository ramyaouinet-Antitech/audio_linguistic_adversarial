"""Cross-platform runtime helpers (macOS / Windows / Linux).

Import this module *before* torch is imported anywhere so the MPS fallback
setting takes effect.

Device selection order: $LING_ADV_DEVICE if set, else CUDA, else Apple MPS,
else CPU.
"""
import os
import sys
import platform
from pathlib import Path

# Let ops that are not implemented on Apple's MPS backend fall back to CPU
# instead of crashing. Must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# TensorFlow is only installed for the optional USE similarity check. Stop
# transformers from importing it (it would require tf-keras with Keras 3) and
# keep TF's C++ logging quiet.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import torch  # noqa: E402

_VALID_DEVICES = ("cpu", "cuda", "mps")


def get_device() -> str:
    override = os.environ.get("LING_ADV_DEVICE", "").strip().lower()
    if override:
        base = override.split(":")[0]
        if base not in _VALID_DEVICES:
            raise ValueError(f"LING_ADV_DEVICE must be one of {_VALID_DEVICES} (got {override!r})")
        if base == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("LING_ADV_DEVICE=cuda but CUDA is not available in this PyTorch build.")
        if base == "mps" and not _mps_available():
            raise RuntimeError("LING_ADV_DEVICE=mps but MPS is not available on this machine.")
        return override
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available():
        return "mps"
    return "cpu"


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps and mps.is_available())


def free_memory():
    """Release cached accelerator memory (no-op on CPU)."""
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif _mps_available() and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def load_checkpoint(path, map_location=None):
    """torch.load that works across PyTorch versions.

    PyTorch >= 2.6 defaults to weights_only=True. Plain state dicts load fine
    that way; older checkpoints that pickle extra objects (e.g. argparse
    Namespaces) need weights_only=False, which we only allow for files in our
    own model cache (downloaded from the fixed URLs in vars.py).
    """
    from vars import MODEL_DIR

    map_location = map_location or "cpu"
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as e:
        if Path(path).resolve().parent != Path(MODEL_DIR).resolve():
            raise
        print(f"[platform_utils] {Path(path).name}: weights_only load failed ({type(e).__name__}); "
              f"loading trusted cached checkpoint with weights_only=False", file=sys.stderr)
        return torch.load(path, map_location=map_location, weights_only=False)


def platform_summary() -> dict:
    return {
        "os": platform.system(),
        "os_version": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "mps_available": _mps_available(),
        "device": get_device(),
    }


if __name__ == "__main__":
    for k, v in platform_summary().items():
        print(f"{k:>15}: {v}")
