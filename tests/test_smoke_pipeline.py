"""End-to-end smoke test: Kokoro TTS -> RawNet2 detector on the local device.

Downloads the Kokoro model and the RawNet2 checkpoint on first run, so it is
opt-in: set LING_ADV_SMOKE=1.
"""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("LING_ADV_SMOKE") != "1", reason="set LING_ADV_SMOKE=1 to run")


def test_kokoro_to_rawnet2(tmp_path, monkeypatch):
    pytest.importorskip("kokoro")
    from tts_utils import KokoroTTS
    from asv_utils import RawNet2Detector

    tts = KokoroTTS()
    paths = tts(["The quick brown fox jumps over the lazy dog near the river bank."])
    assert len(paths) == 1 and os.path.getsize(paths[0]) > 1000
    import soundfile as sf
    assert sf.info(paths[0]).samplerate == KokoroTTS.NATIVE_SAMPLE_RATE  # header matches the audio

    det = RawNet2Detector(tts=tts, calibration_data=None)
    probs, labels = det(["The quick brown fox jumps over the lazy dog near the river bank."])
    assert probs.shape == (1,) and 0.0 <= float(probs[0]) <= 1.0
