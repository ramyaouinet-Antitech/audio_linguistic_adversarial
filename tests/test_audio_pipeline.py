"""Detector audio stage: resampling to 16 kHz and full-clip windowing."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
sf = pytest.importorskip("soundfile")

import asv_utils  # noqa: E402
from asv_utils import (DeepfakeDetector, LEGACY_AUDIO_OPTIONS, WINDOW_SAMPLES,  # noqa: E402
                       window_audio)

W = WINDOW_SAMPLES


def test_short_clip_is_tiled_to_one_window():
    x = np.arange(1000, dtype=np.float32)
    (w,) = window_audio(x, W, "full")
    assert w.shape == (W,) and w[1000] == x[0]


def test_full_mode_covers_whole_clip_without_padding():
    x = np.arange(160000, dtype=np.float32)
    ws = window_audio(x, W, "full")
    assert [len(w) for w in ws] == [W, W, W]
    assert ws[0][0] == 0 and ws[1][0] == W  # non-overlapping
    assert ws[-1][-1] == x[-1]  # last window ends at the clip's end
    covered = set()
    for w in ws:
        covered.update(w.astype(int).tolist())
    assert covered == set(range(160000))


def test_exact_multiple_has_no_extra_window():
    assert len(window_audio(np.zeros(2 * W, dtype=np.float32), W, "full")) == 2


def test_first_mode_is_legacy_truncation():
    x = np.arange(160000, dtype=np.float32)
    (w,) = window_audio(x, W, "first")
    assert np.array_equal(w, x[:W])


class _MeanAmplitudeModel(torch.nn.Module):
    """Fake detector: P(real) of a window == its mean amplitude."""

    def forward(self, x):
        p = x.mean(dim=1).clamp(1e-4, 1 - 1e-4)
        return torch.stack([torch.log(1 - p), torch.log(p)], dim=1)


class _FileTTS:
    def __init__(self, paths):
        self.paths = paths

    def __call__(self, texts):
        return [self.paths[t] for t in texts]


def _detector(paths, **audio_options):
    det = DeepfakeDetector(tts=_FileTTS(paths), audio_options=audio_options or None)
    det.device = "cpu"
    det.model = _MeanAmplitudeModel()
    return det


@pytest.fixture
def clip_24k(tmp_path):
    # 10 s at 24 kHz: first 4.5 s amplitude 0.2, rest 0.8.
    sr = 24000
    x = np.full(10 * sr, 0.8, dtype=np.float32)
    x[: int(4.5 * sr)] = 0.2
    path = tmp_path / "clip.wav"
    sf.write(str(path), x, sr)
    return {"clip": str(path)}


def test_resampled_to_16k(clip_24k):
    det = _detector(clip_24k)
    windows, owners = det.prepare_detector_data([clip_24k["clip"]])
    # 10 s at 16 kHz = 160000 samples -> 3 windows
    assert windows.shape == (3, W) and list(owners) == [0, 0, 0]


def test_full_mean_vs_min_vs_legacy(clip_24k):
    mean_p = _detector(clip_24k)(["clip"])[0][0]
    min_p = _detector(clip_24k, window_agg="min")(["clip"])[0][0]
    legacy_p = _detector(clip_24k, **LEGACY_AUDIO_OPTIONS)(["clip"])[0][0]
    # legacy: only the first 64,600 native-rate samples (2.7 s, all 0.2)
    assert legacy_p == pytest.approx(0.2, abs=1e-3)
    # windows at 16 kHz: [0-4.04 s]=0.2, [4.04-8.08 s] mostly 0.8, [5.96-10 s]=0.8
    assert min_p == pytest.approx(0.2, abs=1e-2)
    assert 0.55 < mean_p < 0.65


def test_invalid_options():
    with pytest.raises(ValueError):
        DeepfakeDetector(tts=None, audio_options={"window_mode": "middle"})
    with pytest.raises(ValueError):
        DeepfakeDetector(tts=None, audio_options={"window_agg": "max"})
