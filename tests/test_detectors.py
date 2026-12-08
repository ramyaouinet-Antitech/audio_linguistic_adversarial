"""Detector factory: HTTP vs Python plugin, and plugin loading/security."""
import json

import numpy as np
import pytest

from ling_adv_mcp.detectors import PluginDetector, load_target_config, make_detector

PLUGIN = '''
class Detector:
    threshold = 0.5
    def __init__(self, **opts):
        self.bias = float(opts.get("bias", 0.0))
    def score(self, audio_path):
        return min(1.0, len(audio_path) / 100 + self.bias)
'''
BATCH_PLUGIN = '''
class Detector:
    def score_batch(self, paths):
        return [0.9 for _ in paths]
'''


class _TTS:
    voice = "af_heart"
    def __call__(self, texts):
        return [f"/tmp/{t}.wav" for t in texts]


def _plugins(tmp_path, body=PLUGIN, name="mymodel"):
    (tmp_path / f"{name}.py").write_text(body)
    return tmp_path


def _cfg(tmp_path, **over):
    c = {"type": "plugin", "name": "m", "module": "mymodel", "class": "Detector", "authorization": "t"}
    c.update(over)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(c))
    return str(p)


def test_plugin_scores_and_labels(tmp_path):
    d = PluginDetector(load_target_config(_cfg(tmp_path)), _plugins(tmp_path), tts=_TTS())
    real, labels = d(["hello"])          # fake = len(path)/100 -> real = 1 - that
    expected = 1 - len("/tmp/hello.wav") / 100
    assert real[0] == pytest.approx(expected, abs=1e-6) and bool(labels[0]) is True
    assert d.detector_name == "m" and d.get_stats()["detector_calls"] == 1


def test_plugin_options_and_threshold(tmp_path):
    d = PluginDetector(load_target_config(_cfg(tmp_path, options={"bias": 0.9}, threshold=0.5)),
                       _plugins(tmp_path), tts=_TTS())
    real, labels = d([None], audio_paths=["/x.wav"])   # fake ~1.0 -> real ~0.0 -> fake
    assert real[0] < 0.2 and bool(labels[0]) is False


def test_plugin_score_batch(tmp_path):
    d = PluginDetector(load_target_config(_cfg(tmp_path)), _plugins(tmp_path, BATCH_PLUGIN), tts=_TTS())
    real, _ = d([None, None], audio_paths=["/a.wav", "/b.wav"])
    assert np.allclose(real, 0.1)   # score_batch returns 0.9 fake -> 0.1 real


def test_plugin_probe_surface(tmp_path):
    d = PluginDetector(load_target_config(_cfg(tmp_path)), _plugins(tmp_path), tts=_TTS())
    raw = d.query_raw("/tmp/x.wav")
    assert "p_fake" in raw and 0 <= d.parse_response(raw) <= 1


@pytest.mark.parametrize("module,err", [
    ("../evil", "bare module name"),
    ("os.system", "bare module name"),
    ("missing", "not found"),
])
def test_plugin_rejects_bad_module(tmp_path, module, err):
    with pytest.raises((ValueError, FileNotFoundError), match=err):
        PluginDetector(load_target_config(_cfg(tmp_path, module=module)), _plugins(tmp_path))


def test_make_detector_dispatches(tmp_path, monkeypatch):
    # plugin
    d = make_detector(_cfg(tmp_path), _plugins(tmp_path))
    assert isinstance(d, PluginDetector)
    # http -> APIDetector
    http = tmp_path / "h.json"
    http.write_text(json.dumps({"type": "http", "name": "h", "url": "https://x/y",
                                "response": {"score_path": "p"}, "authorization": "t"}))
    from ling_adv_mcp.api_detector import APIDetector
    assert isinstance(make_detector(str(http), str(tmp_path)), APIDetector)


# --- config adaptation (overrides) --------------------------------------------
from ling_adv_mcp.detectors import apply_overrides, mask_secrets, validate_overrides  # noqa: E402

HTTP = {"type": "http", "name": "h", "url": "https://host.example/v1/detect",
        "response": {"score_path": "a", "score_meaning": "fake"},
        "headers": {"Authorization": "Bearer ${KEY}", "X-Token": "literalsecret"}}


def test_overrides_allow_mapping_and_path():
    merged = apply_overrides(HTTP, {"response": {"score_path": "result.fake"},
                                    "url": "https://host.example/v2/detect", "threshold": 0.7})
    assert merged["response"]["score_path"] == "result.fake"       # deep-merged
    assert merged["response"]["score_meaning"] == "fake"           # kept
    assert merged["url"].endswith("/v2/detect") and merged["threshold"] == 0.7


@pytest.mark.parametrize("bad,msg", [
    ({"url": "https://evil.example/x"}, "same scheme and host"),
    ({"type": "plugin"}, "cannot change"),
    ({"authorization": "x"}, "cannot change"),
    ({"module": "m"}, "cannot change"),
    ({"name": "other"}, "cannot change"),
    ({"nonsense": 1}, "not tunable"),
])
def test_overrides_reject_boundary_crossing(bad, msg):
    with pytest.raises(ValueError, match=msg):
        validate_overrides(HTTP, bad)


def test_plugin_overrides_limited():
    plug = {"type": "plugin", "name": "p", "module": "m"}
    assert apply_overrides(plug, {"threshold": 0.3})["threshold"] == 0.3
    with pytest.raises(ValueError, match="not tunable"):
        validate_overrides(plug, {"response": {"score_path": "x"}})


def test_mask_secrets():
    masked = mask_secrets(HTTP)
    assert masked["headers"]["Authorization"] == "Bearer ${KEY}"   # placeholder shown
    assert masked["headers"]["X-Token"] == "***"                   # literal masked
