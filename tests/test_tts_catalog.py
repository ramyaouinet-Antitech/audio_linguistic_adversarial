"""TTS catalog: availability and voice listing (torch-free)."""
import pytest

from ling_adv_mcp import tts_catalog as T


def test_backends_present():
    assert set(T.names()) == {"KokoroTTS", "OpenAITTS", "F5TTS", "CoquiTTS"}
    assert T.BACKENDS["F5TTS"]["cloning"] and not T.BACKENDS["KokoroTTS"]["cloning"]


def test_kokoro_preset_voices(tmp_path):
    assert T.voices("KokoroTTS", tmp_path) == ["af_heart", "am_adam", "bf_lily", "bm_george"]
    assert "alloy" in T.voices("OpenAITTS", tmp_path)


def test_openai_needs_key(monkeypatch):
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    ok, reason = T.availability("OpenAITTS")
    assert not ok and "OPENAI_KEY" in reason


def test_coqui_needs_licence(monkeypatch):
    monkeypatch.delenv("COQUI_TOS_AGREED", raising=False)
    ok, reason = T.availability("CoquiTTS")
    # unavailable either for missing package or missing licence acceptance
    assert not ok


def test_cloning_voices_from_dir(tmp_path):
    (tmp_path / "alice.wav").write_bytes(b"x")
    (tmp_path / "alice.txt").write_text("hello there")   # F5 needs the transcript
    (tmp_path / "bob.wav").write_bytes(b"x")              # no transcript
    refs = T.reference_voices(tmp_path)
    assert set(refs) == {"alice", "bob"} and refs["alice"]["transcript"] and refs["bob"]["transcript"] is None
    assert T.voices("CoquiTTS", tmp_path) == ["alice", "bob"]     # Coqui: audio only
    assert T.voices("F5TTS", tmp_path) == ["alice"]               # F5: needs transcript


def test_unknown_backend():
    ok, reason = T.availability("Nope")
    assert not ok and "unknown" in reason
