import os
import wave
from pathlib import Path

import pytest

from api_detector import APIDetector, APIDetectorError, load_api_config
from mock_detector_server import TOKEN, MockDetectorServer, fake_prob_for

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def server():
    with MockDetectorServer() as s:
        yield s


@pytest.fixture(scope="module")
def wavs(tmp_path_factory):
    d = tmp_path_factory.mktemp("audio")
    paths = []
    for i, n in enumerate([1610, 1675, 1630]):
        p = d / ("a%d.wav" % i)
        with wave.open(str(p), "w") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\0\0" * n)
        paths.append(str(p))
    return paths


@pytest.fixture(autouse=True)
def api_key(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", TOKEN)


def expected(paths):
    return [fake_prob_for(Path(p).read_bytes()) for p in paths]


def make(server, tmp_path, path="/detect", **over):
    over.setdefault("headers", {"Authorization": "Bearer ${TEST_API_KEY}"})
    over.setdefault("retry_backoff", 0.05)
    cfg = load_api_config(None, server.url + path, over)
    return APIDetector(config=cfg, cache_dir=str(tmp_path))


def fake_scores(det, paths):
    real, labels = det([None] * len(paths), audio_paths=paths)
    return [1 - r for r in real], list(labels)


@pytest.mark.parametrize("fmt", ["multipart", "json_base64", "raw"])
def test_request_formats(server, wavs, tmp_path, fmt):
    det = make(server, tmp_path, request={"format": fmt}, response={"score_path": "result.fake_probability"})
    scores, labels = fake_scores(det, wavs)
    assert scores == pytest.approx(expected(wavs))
    assert labels == [s < 0.5 for s in expected(wavs)]


def test_extra_fields_sent(server, wavs, tmp_path):
    det = make(server, tmp_path, request={"extra_fields": {"model": "v2"}})
    assert det.query_raw(wavs[0])["result"]["extra"] == "v2"


def test_selector_path(server, wavs, tmp_path):
    det = make(server, tmp_path, "/hive",
               response={"score_path": "status.0.response.output.0.classes[class=ai_generated].score"})
    assert fake_scores(det, wavs)[0] == pytest.approx(expected(wavs))


def test_percent_real_score(server, wavs, tmp_path):
    det = make(server, tmp_path, "/percent_real",
               response={"score_path": "real_pct", "score_meaning": "real", "score_max": 100})
    assert fake_scores(det, wavs)[0] == pytest.approx(expected(wavs))


def test_label_only(server, wavs, tmp_path):
    det = make(server, tmp_path, "/label", response={"score_path": None, "label_path": "verdict"})
    assert fake_scores(det, wavs)[0] == [1.0 if f >= 0.5 else 0.0 for f in expected(wavs)]


def test_retries_on_503(server, wavs, tmp_path):
    det = make(server, tmp_path, "/flaky", max_retries=3, response={"score_path": "result.fake_probability"})
    assert det.score_file(wavs[0]) == pytest.approx(expected(wavs)[0])
    assert det.stats["failed_calls"] >= 1


def test_401_not_retried(server, wavs, tmp_path):
    det = make(server, tmp_path, headers={"Authorization": "Bearer wrong"})
    with pytest.raises(APIDetectorError, match="HTTP 401"):
        det.score_file(wavs[0])
    assert det.stats["api_calls"] == 1


def test_missing_env_var(server, wavs, tmp_path, monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    det = make(server, tmp_path, headers={"Authorization": "Bearer ${NOPE}"})
    with pytest.raises(APIDetectorError, match="NOPE"):
        det.score_file(wavs[0])


def test_bad_score_path(server, wavs, tmp_path):
    det = make(server, tmp_path, response={"score_path": "result.nope"})
    with pytest.raises(APIDetectorError, match="result.nope"):
        det.score_file(wavs[0])


def test_cache_and_stats(server, wavs, tmp_path):
    det = make(server, tmp_path, response={"score_path": "result.fake_probability"})
    det([None] * 3, audio_paths=wavs)
    calls = det.stats["api_calls"]
    det([None] * 3, audio_paths=wavs)
    assert det.stats["api_calls"] == calls
    assert det.stats["cache_hits"] == 3
    expected_secs = sum((os.path.getsize(p) - 44) / 32000 for p in wavs)
    assert det.get_stats()["audio_seconds"] == pytest.approx(expected_secs, abs=1e-3)


def test_concurrency(server, wavs, tmp_path):
    det = make(server, tmp_path, concurrency=3, cache=False, response={"score_path": "result.fake_probability"})
    assert fake_scores(det, wavs)[0] == pytest.approx(expected(wavs))


def test_threshold(server, wavs, tmp_path):
    det = make(server, tmp_path, threshold=0.2, response={"score_path": "result.fake_probability"})
    assert fake_scores(det, wavs)[1] == [s < 0.2 for s in expected(wavs)]


def test_url_required():
    with pytest.raises(APIDetectorError):
        load_api_config(None, None)


@pytest.mark.parametrize("name", ["api_detector.example.json", "hive_ai.example.json"])
def test_example_configs_load(name):
    assert load_api_config(str(ROOT / "configs" / name))["url"]
