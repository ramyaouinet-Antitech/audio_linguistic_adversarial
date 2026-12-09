"""Text-to-speech backends for attacks.

- KokoroTTS  (default): local neural TTS, CPU-friendly, four preset voices.
- OpenAITTS:  OpenAI's commercial TTS API (needs OPENAI_KEY).
- F5TTS:      zero-shot voice cloning from a reference clip (+ its transcript).
- CoquiTTS:   XTTS v2 voice cloning from a reference clip (non-commercial licence).

Cloning backends take reference clips from the voices directory. All audio is
cached per (backend, voice, text) and written as 24 kHz WAV; the toolkit sends
that file to the detector, which resamples as it needs.
"""
import hashlib
import os
import struct
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

from ling_adv_mcp import device as _device  # set torch env before heavy imports  # noqa: F401
from ling_adv_mcp import tts_catalog
from ling_adv_mcp.config import cache_dir, load_config

NATIVE_SR = 24000


def _hash(text: str) -> str:
    """Must match ling_adv_mcp.export.text_hash (the cache file name)."""
    return str(struct.unpack("I", hashlib.sha256(text.encode()).digest()[:4])[0])


def _patch_torchaudio_load():
    """Let F5/Coqui read reference clips without FFmpeg (soundfile fallback)."""
    try:
        import torch
        import torchaudio
    except ImportError:
        return
    if getattr(torchaudio.load, "_ling_adv", False):
        return
    original, state = torchaudio.load, {"soundfile": False}

    def load(uri, frame_offset=0, num_frames=-1, *a, **k):
        if not state["soundfile"]:
            try:
                return original(uri, frame_offset, num_frames, *a, **k)
            except Exception:
                if not isinstance(uri, (str, os.PathLike)):
                    raise
                state["soundfile"] = True
        stop = None if num_frames is None or num_frames < 0 else frame_offset + num_frames
        data, sr = sf.read(str(uri), start=frame_offset, stop=stop, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    load._ling_adv = True
    torchaudio.load = load


class _Base:
    name = "base"
    cache_version = 1

    def __init__(self, voice):
        self.voice = voice
        self.sr = NATIVE_SR
        self._root = Path(cache_dir()) / "tts" / f"{self.name}-v{self.cache_version}"

    @property
    def output_dir(self):
        d = self._root / self.voice
        d.mkdir(parents=True, exist_ok=True)
        return str(d)

    def update_voice(self, voice):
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
                pending.append((t, p))
        if pending:
            self.generate([t for t, _ in pending], [p for _, p in pending])
        return paths

    def generate(self, texts, out_paths):
        raise NotImplementedError

    def _write(self, audio, out_path, sr):
        audio = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
        if audio.ndim > 1:
            audio = audio.mean(axis=0) if audio.shape[0] < audio.shape[-1] else audio.mean(axis=1)
        if sr != self.sr:
            import librosa
            audio = librosa.resample(audio.astype("float32"), orig_sr=sr, target_sr=self.sr)
        sf.write(out_path, audio, self.sr)


class KokoroTTS(_Base):
    name = "KokoroTTS"

    def __init__(self, voice="af_heart"):
        super().__init__(voice)
        from kokoro import KPipeline
        self.pipeline = KPipeline(lang_code="a")

    def generate(self, texts, out_paths):
        joined = "\n\n".join(texts)
        gen = self.pipeline(joined, voice=self.voice, speed=1, split_pattern=r"\n+")
        for (_, _, audio), out in zip(gen, out_paths):
            self._write(audio, out, NATIVE_SR)


class OpenAITTS(_Base):
    name = "OpenAITTS"

    def __init__(self, voice="alloy", model="tts-1"):
        super().__init__(voice)
        self.model = model
        self.key = os.environ.get("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY")
        if not self.key:
            raise RuntimeError("OpenAITTS needs OPENAI_KEY in the environment.")

    def generate(self, texts, out_paths):
        import requests
        for text, out in zip(texts, out_paths):
            r = requests.post("https://api.openai.com/v1/audio/speech",
                              headers={"Authorization": f"Bearer {self.key}"},
                              json={"model": self.model, "voice": self.voice, "input": text,
                                    "response_format": "wav"}, timeout=120)
            r.raise_for_status()
            tmp = out + ".raw"
            with open(tmp, "wb") as f:
                f.write(r.content)
            data, sr = sf.read(tmp, dtype="float32")
            os.remove(tmp)
            self._write(data, out, sr)


class _CloningTTS(_Base):
    def __init__(self, voice):
        refs = tts_catalog.reference_voices(load_config().voices_dir)
        if voice not in refs:
            raise RuntimeError(f"No reference clip for voice {voice!r}. Add one to the voices directory "
                               f"(available: {list(refs) or 'none'}).")
        self.ref_audio = refs[voice]["audio"]
        self.ref_transcript_path = refs[voice]["transcript"]
        _patch_torchaudio_load()
        super().__init__(voice)


class F5TTS(_CloningTTS):
    name = "F5TTS"

    def __init__(self, voice):
        super().__init__(voice)
        if not self.ref_transcript_path:
            raise RuntimeError(f"F5TTS needs a transcript for {voice!r}: add {Path(self.ref_audio).stem}.txt "
                               "with the words spoken in the reference clip.")
        self.ref_text = Path(self.ref_transcript_path).read_text().strip()
        from importlib.resources import files
        from omegaconf import OmegaConf
        from cached_path import cached_path
        from f5_tts.model import DiT  # noqa: F401
        from f5_tts.infer.utils_infer import load_model, load_vocoder
        cfg_name = next(n for n in ("F5TTS_Base.yaml", "F5TTS_Base_train.yaml")
                        if files("f5_tts").joinpath(f"configs/{n}").is_file())
        model_cfg = OmegaConf.load(str(files("f5_tts").joinpath(f"configs/{cfg_name}"))).model.arch
        ckpt = str(cached_path("hf://SWivid/F5-TTS/F5TTS_Base/model_1200000.safetensors"))
        from f5_tts.model import DiT as _DiT
        self.model = load_model(_DiT, model_cfg, ckpt, mel_spec_type="vocos", vocab_file="")
        self.vocoder = load_vocoder(vocoder_name="vocos", is_local=False, local_path="")

    def generate(self, texts, out_paths):
        from f5_tts.infer.utils_infer import (infer_process, target_rms, cross_fade_duration, nfe_step,
                                              cfg_strength, sway_sampling_coef, speed, fix_duration)
        for text, out in zip(texts, out_paths):
            audio, sr, _ = infer_process(self.ref_audio, self.ref_text, text, self.model, self.vocoder,
                                         mel_spec_type="vocos", target_rms=target_rms,
                                         cross_fade_duration=cross_fade_duration, nfe_step=nfe_step,
                                         cfg_strength=cfg_strength, sway_sampling_coef=sway_sampling_coef,
                                         speed=speed, fix_duration=fix_duration, progress=None)
            self._write(audio, out, sr)


class CoquiTTS(_CloningTTS):
    name = "CoquiTTS"

    def __init__(self, voice):
        if os.environ.get("COQUI_TOS_AGREED") != "1":
            raise RuntimeError("CoquiTTS uses XTTS v2 under a non-commercial licence (https://coqui.ai/cpml); "
                               "set COQUI_TOS_AGREED=1 once you accept it.")
        super().__init__(voice)
        from TTS.api import TTS
        self.tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2", progress_bar=False).to(_device.get_device())

    def generate(self, texts, out_paths):
        for text, out in zip(texts, out_paths):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.tts.tts_to_file(text=text, speaker_wav=self.ref_audio, language="en",
                                     file_path=out, split_sentences=False)


TTS_REGISTRY = {"KokoroTTS": KokoroTTS, "OpenAITTS": OpenAITTS, "F5TTS": F5TTS, "CoquiTTS": CoquiTTS}


def make_tts(name, voice=None):
    if name not in TTS_REGISTRY:
        raise ValueError(f"Unknown TTS {name!r}; available: {list(TTS_REGISTRY)}")
    return TTS_REGISTRY[name](voice) if voice else TTS_REGISTRY[name]()
