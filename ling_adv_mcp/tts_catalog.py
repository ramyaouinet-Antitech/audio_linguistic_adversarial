"""TTS backend metadata — names, availability, and voices — with no torch.

The MCP server imports this to report and validate TTS choices; the actual
synthesis (torch, kokoro, f5_tts, Coqui TTS) lives in ling_adv_mcp.tts and
runs only in worker/engine subprocesses.
"""
import importlib.util
import os
from pathlib import Path

from ling_adv_mcp.config import KOKORO_VOICES

OPENAI_VOICES = ["alloy", "echo", "fable", "onyx", "nova", "shimmer", "coral"]

BACKENDS = {
    "KokoroTTS": {"package": "kokoro", "env": None, "cloning": False,
                  "preset_voices": list(KOKORO_VOICES),
                  "note": "local neural TTS, CPU-friendly, four preset English voices (default)"},
    "OpenAITTS": {"package": None, "env": "OPENAI_KEY", "cloning": False,
                  "preset_voices": OPENAI_VOICES,
                  "note": "OpenAI commercial TTS API; needs OPENAI_KEY"},
    "F5TTS": {"package": "f5_tts", "env": None, "cloning": True, "needs_transcript": True,
              "note": "zero-shot voice cloning; voices are reference clips you add (each needs a .txt transcript)"},
    "CoquiTTS": {"package": "TTS", "env": "COQUI_TOS_AGREED", "cloning": True, "needs_transcript": False,
                 "note": "XTTS v2 voice cloning; non-commercial model licence (set COQUI_TOS_AGREED=1); "
                         "voices are reference clips you add; slow without a GPU"},
}
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")


def names():
    return list(BACKENDS)


def availability(name):
    """(available, reason) — can this backend synthesize right now?"""
    if name not in BACKENDS:
        return False, f"unknown TTS {name!r}"
    b = BACKENDS[name]
    if b["package"] and importlib.util.find_spec(b["package"]) is None:
        extra = {"f5_tts": "f5", "TTS": "coqui", "kokoro": "kokoro"}.get(b["package"], b["package"])
        return False, f"not installed (python install.py --extras {extra}, or pip install the extra)"
    if name == "CoquiTTS" and os.environ.get("COQUI_TOS_AGREED") != "1":
        return False, "set COQUI_TOS_AGREED=1 after accepting the XTTS v2 non-commercial licence (https://coqui.ai/cpml)"
    if b["env"] and name != "CoquiTTS" and not os.environ.get(b["env"]):
        return False, f"needs {b['env']}"
    return True, "ready"


def reference_voices(voices_dir):
    """stem -> {audio, transcript|None} for reference clips in voices_dir."""
    d = Path(voices_dir)
    out = {}
    if not d.is_dir():
        return out
    for f in sorted(d.iterdir()):
        if f.suffix.lower() in AUDIO_EXTS:
            txt = f.with_suffix(".txt")
            out[f.stem] = {"audio": str(f), "transcript": str(txt) if txt.exists() else None}
    return out


def voices(name, voices_dir):
    """Usable voice names for a backend."""
    b = BACKENDS.get(name, {})
    if not b.get("cloning"):
        return b.get("preset_voices", [])
    refs = reference_voices(voices_dir)
    if b.get("needs_transcript"):
        return [v for v, r in refs.items() if r["transcript"]]
    return list(refs)
