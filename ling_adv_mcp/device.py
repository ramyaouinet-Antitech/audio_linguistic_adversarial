"""Device selection for the TTS model (CUDA, then Apple MPS, then CPU).

Import before torch so the MPS fallback flag takes effect.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# TextAttack must not pull in TensorFlow (we use the SBERT similarity check).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import torch  # noqa: E402

_VALID = ("cpu", "cuda", "mps")


def _mps() -> bool:
    b = getattr(torch.backends, "mps", None)
    return bool(b and b.is_available())


def get_device() -> str:
    override = os.environ.get("LING_ADV_DEVICE", "").strip().lower()
    if override:
        if override.split(":")[0] not in _VALID:
            raise ValueError(f"LING_ADV_DEVICE must be one of {_VALID} (got {override!r})")
        return override
    if torch.cuda.is_available():
        return "cuda"
    if _mps():
        return "mps"
    return "cpu"
