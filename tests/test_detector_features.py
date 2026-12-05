"""Per-experiment analysis features computed by detectors: AES and clean F1."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
sf = pytest.importorskip("soundfile")

from asv_utils import DeepfakeDetector, detector_quality  # noqa: E402


def test_detector_quality():
    q = detector_quality(spoof_p_real=[0.1, 0.2, 0.9, 0.3], bonafide_p_real=[0.8, 0.4])
    # spoof: 3 of 4 caught; bona fide: 1 of 2 accepted; 1 spoof called real; 1 real called fake
    assert q["spoof"] == {"precision": 0.75, "recall": 0.75, "f1": 0.75}
    assert q["bonafide"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5}


class _Net(torch.nn.Module):
    """Embedding = (mean amplitude, 1); final 2-way linear layer like the real detectors."""

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(2, 2)

    def forward(self, x):
        emb = torch.stack([x.mean(dim=1), torch.ones(x.shape[0])], dim=1)
        return self.fc(emb)


def _det():
    det = DeepfakeDetector(tts=None)
    det.device = "cpu"
    det.model = _Net()
    return det


def _wav(tmp_path, name, amp):
    p = tmp_path / name
    sf.write(str(p), np.full(16000, amp, dtype=np.float32), 16000)
    return str(p)


def test_embeddings_come_from_classifier_input(tmp_path):
    e = _det().embed_audio_files([_wav(tmp_path, "a.wav", 0.5), _wav(tmp_path, "b.wav", 0.25)])
    assert e.shape == (2, 2)
    assert e[:, 0] == pytest.approx([0.5, 0.25], abs=1e-3) and e[:, 1] == pytest.approx([1, 1])


def test_audio_encoder_similarity(tmp_path):
    same = [_wav(tmp_path, f"s{i}.wav", 0.5) for i in range(3)]
    assert _det().audio_encoder_similarity(same) == pytest.approx(1.0)
    spread = [_wav(tmp_path, "x.wav", 0.9), _wav(tmp_path, "y.wav", -0.9)]
    # embeddings (0.9, 1) and (-0.9, 1): centroid (0, 1); cos = 1/sqrt(1.81)
    assert _det().audio_encoder_similarity(spread) == pytest.approx(1 / np.sqrt(1.81), abs=1e-3)
