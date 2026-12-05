"""Batch-norm calibration loop: calibrate until held-out accuracy >= target."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
sf = pytest.importorskip("soundfile")

from asv_utils import DeepfakeDetector  # noqa: E402


class _CalibratingModel(torch.nn.Module):
    """Stand-in detector whose state lives in a BN-style buffer.

    `schedule(windows_seen)` gives P(real); by default it starts at 0.95 and
    drops 0.01 per window seen in train mode, i.e. the detector gets better at
    calling TTS audio fake as it calibrates."""

    def __init__(self, schedule=None):
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(()))  # windows seen
        self.schedule = schedule or (lambda seen: max(0.05, 0.95 - 0.01 * seen))

    @property
    def seen(self):
        return int(self.running_mean.item())

    @seen.setter
    def seen(self, v):
        self.running_mean.fill_(v)

    def forward(self, x):
        if self.training:
            self.running_mean += x.shape[0]
        p = torch.full((x.shape[0],), float(self.schedule(self.seen)))
        return torch.stack([torch.log(1 - p), torch.log(p)], dim=1)


class _TTS:
    voice = "v"

    def __init__(self, path):
        self.path = path
        self.requested = []

    def __call__(self, texts):
        self.requested.extend(texts)
        return [self.path] * len(texts)


@pytest.fixture
def wav(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(str(p), np.full(16000, 0.1, dtype=np.float32), 16000)
    return str(p)


def _detector(wav, texts, initial, schedule=None, **calib):
    det = DeepfakeDetector(tts=_TTS(wav), calibration_options=calib)
    det.device = "cpu"
    det.model = _CalibratingModel(schedule)
    det.set_calibration_data(texts, initial)
    return det


TEXTS = [f"sentence {i}" for i in range(300)]


def test_calibrates_until_target(wav):
    det = _detector(wav, TEXTS, initial=10, target_accuracy=0.9, step=10, max_sentences=200, val_size=20)
    det.calibrate_bn_stats()
    r = det.calibration_report
    # p_real <= 0.5 once 45 windows were seen -> after 50 sentences (10 + 4 x 10)
    assert r["reached_target"] and r["sentences"] == 50 and r["stop_reason"] == "target"
    assert [h["sentences"] for h in r["history"]] == [0, 10, 20, 30, 40, 50]
    assert r["final_val_accuracy"] == 1.0


def test_validation_set_is_held_out(wav):
    det = _detector(wav, TEXTS + TEXTS[:5], initial=10, target_accuracy=0.9, step=10, val_size=20)
    assert len(det.calibration_val) == 20
    assert not set(det.calibration_val) & set(det.calibration_pool)  # disjoint
    assert len(det.calibration_pool) == len(TEXTS) - 20  # duplicates removed


def test_stops_at_max(wav):
    det = _detector(wav, TEXTS, initial=10, target_accuracy=0.9, step=10, max_sentences=30, val_size=20)
    det.calibrate_bn_stats()
    r = det.calibration_report
    assert not r["reached_target"] and r["sentences"] == 30 and r["stop_reason"] == "max_sentences"


def test_stops_on_plateau(wav):
    det = _detector(wav, TEXTS, initial=10, schedule=lambda seen: 0.95,  # never improves
                    target_accuracy=0.9, step=10, max_sentences=200, val_size=20, patience=3)
    det.calibrate_bn_stats()
    r = det.calibration_report
    assert r["stop_reason"] == "plateau" and r["sentences"] == 30  # 3 rounds without improvement


def test_restores_best_round(wav):
    # Detects fake only while 15 <= windows seen < 25, then gets worse again.
    det = _detector(wav, TEXTS, initial=10, schedule=lambda seen: 0.2 if 15 <= seen < 25 else 0.8,
                    target_accuracy=1.01, step=10, max_sentences=200, val_size=20, patience=2)
    det.calibrate_bn_stats()
    r = det.calibration_report
    assert r["best_at_sentences"] == 20 and r["restored_best"] and r["final_val_accuracy"] == 1.0
    assert det.model.seen == 20  # BN-style buffer rolled back to the best round
    _, is_real = det(["x"])
    assert not is_real[0]


def test_already_accurate_skips_calibration(wav):
    det = _detector(wav, TEXTS, initial=10, target_accuracy=0.9, step=10, val_size=20)
    det.model.seen = 100  # already calls everything fake
    det.calibrate_bn_stats()
    assert det.calibration_report["sentences"] == 0 and det.calibration_report["reached_target"]


def test_fixed_mode_matches_original(wav):
    det = _detector(wav, TEXTS + TEXTS[:5], initial=40, target_accuracy=0)
    det.calibrate_bn_stats()
    assert det.calibration_report == {"mode": "fixed", "sentences": 40}
    assert det.tts.requested == TEXTS[:40]  # same first-N list, no validation queries


def test_bonafide_report(wav):
    det = _detector(wav, TEXTS, initial=10, target_accuracy=0.9, step=10, val_size=20,
                    bonafide_paths=[wav, wav])
    det.calibrate_bn_stats()
    b = det.calibration_report["bonafide"]
    assert b["files"] == 2 and b["accuracy"] == 0.0  # detector now calls everything fake


def test_no_data_is_skipped(wav):
    det = _detector(wav, None, initial=10)
    det.calibrate_bn_stats()
    assert "skipped" in det.calibration_report
