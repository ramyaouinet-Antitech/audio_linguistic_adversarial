"""Text-to-speech for attacks. Kokoro (local, CPU-friendly, no API key, no GPU
required) with four preset English voices. Audio is cached per (voice, text)
so re-scoring the same transcript is free.

Kokoro produces 24 kHz WAV. The toolkit sends that file to the user's detector
as-is; the detector resamples to whatever rate it expects.
"""
import hashlib
import os
import struct
from pathlib import Path

import numpy as np
import soundfile as sf

from ling_adv_mcp import device as _device  # set torch env before kokoro imports torch  # noqa: F401
from ling_adv_mcp.config import KOKORO_VOICES, cache_dir

NATIVE_SR = 24000


def _hash(text: str) -> str:
    return str(struct.unpack("I", hashlib.sha256(text.encode()).digest()[:4])[0])


class KokoroTTS:
    name = "KokoroTTS"
    voices = list(KOKORO_VOICES)

    def __init__(self, voice: str = "af_heart"):
        if voice not in KOKORO_VOICES:
            raise ValueError(f"Unknown voice {voice!r}; choose from {self.voices}")
        from kokoro import KPipeline
        self.pipeline = KPipeline(lang_code="a")
        self.voice = voice
        self.sr = NATIVE_SR
        self._cache_root = Path(cache_dir()) / "tts" / f"{self.name}-24k"

    @property
    def output_dir(self) -> str:
        d = self._cache_root / self.voice
        d.mkdir(parents=True, exist_ok=True)
        return str(d)

    def update_voice(self, voice: str):
        if voice not in KOKORO_VOICES:
            raise ValueError(f"Unknown voice {voice!r}; choose from {self.voices}")
        self.voice = voice

    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        out_dir = self.output_dir
        paths, pending = [None] * len(texts), []
        for i, t in enumerate(texts):
            p = os.path.join(out_dir, f"{_hash(t)}.wav")
            paths[i] = p
            if not os.path.exists(p):
                pending.append((i, t, p))
        if pending:
            joined = "\n\n".join(t for _, t, _ in pending)
            gen = self.pipeline(joined, voice=self.voice, speed=1, split_pattern=r"\n+")
            for (idx_text, (_, _, out_path)), (_, _, audio) in zip(enumerate(pending), gen):
                audio = audio.cpu().numpy() if hasattr(audio, "cpu") else np.asarray(audio)
                sf.write(out_path, audio, self.sr)
        return paths


TTS_REGISTRY = {"KokoroTTS": KokoroTTS}


def make_tts(name: str, voice=None):
    if name not in TTS_REGISTRY:
        raise ValueError(f"Unknown TTS {name!r}; available: {list(TTS_REGISTRY)}")
    return TTS_REGISTRY[name](voice) if voice else TTS_REGISTRY[name]()
