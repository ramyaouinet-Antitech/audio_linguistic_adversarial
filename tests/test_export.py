"""Audio export + report collection from an attack job."""
import csv
import json
from pathlib import Path

from ling_adv_mcp.export import collect, text_hash


def _make_job(tmp_path):
    job = tmp_path / "job"
    cache = job / "cache" / "af_heart"
    (job / "results").mkdir(parents=True)
    cache.mkdir(parents=True)
    # three attacked clips: one success (flips to real), one failed, one not-attacked
    rows = [("the whole process", "the entirely process", 0.01, 0.90),   # success
            ("second one here", "second swapped here", 0.02, 0.20),       # attacked, failed
            ("already real clip", "already real clip", 0.80, 0.80)]       # not attacked
    for o, p, *_ in rows:
        for t in {o, p}:
            (cache / f"{text_hash(t)}.wav").write_bytes(b"RIFFfakeWAVdata")
    (job / "results" / "pwws_af_heart_mock.json").write_text(json.dumps({
        "detector": "mock", "attacker": "pwws", "tts_voice": "af_heart", "tts_cache_dir": str(cache),
        "log_summary": [["Attack success rate:", "50.0%"]],
        "results": [{"original_text": o, "perturbed_text": p, "original_score": os_, "perturbed_score": ps}
                    for o, p, os_, ps in rows]}))
    (job / "job.json").write_text(json.dumps({"id": "j", "kind": "attack",
                                              "spec": {"target": "mock", "attacks": ["pwws"], "voices": ["af_heart"]}}))
    return job


def test_collect_all(tmp_path):
    job = _make_job(tmp_path)
    out = tmp_path / "export"
    s = collect(job, out)
    assert s["attacked_clips"] == 2 and s["successful_clips"] == 1   # the not-attacked clip is excluded
    orig = list((out / "audio" / "originals").glob("*.wav"))
    adv = list((out / "audio" / "adversarial").glob("*.wav"))
    succ = list((out / "audio" / "successful").glob("*.wav"))
    assert len(orig) == 2 and len(adv) == 2 and len(succ) == 1
    assert "REAL_0.9" in succ[0].name
    manifest = list(csv.DictReader(open(out / "manifest.csv")))
    assert len(manifest) == 2
    success_row = [r for r in manifest if r["success"] == "True"][0]
    assert success_row["changes"] == "whole->entirely" and success_row["successful_audio"]
    report = (out / "report.md").read_text()
    assert "succeeded (classified real after re-wording): 1" in report and "whole->entirely" in report


def test_only_successful(tmp_path):
    out = tmp_path / "exp2"
    s = collect(_make_job(tmp_path), out, only_successful=True)
    assert s["attacked_clips"] == 1 and s["successful_clips"] == 1
    assert len(list((out / "audio" / "adversarial").glob("*.wav"))) == 1


def test_missing_audio_counted(tmp_path):
    job = _make_job(tmp_path)
    # wipe the cache so audio can't be found
    for w in (job / "cache" / "af_heart").glob("*.wav"):
        w.unlink()
    s = collect(job, tmp_path / "e3")
    assert s["audio_missing_from_cache"] >= 2 and s["attacked_clips"] == 2


def test_html_report_written(tmp_path):
    out = tmp_path / "exp_html"
    collect(_make_job(tmp_path), out)
    assert (out / "report.html").exists() and (out / "report.css").exists() and (out / "report.js").exists()
    htmltext = (out / "report.html").read_text()
    assert 'id="data"' in htmltext and '<link rel="stylesheet" href="report.css">' in htmltext
    import json as _json, re
    data = _json.loads(re.search(r'id="data"[^>]*>(.*?)</script>', htmltext, re.S).group(1))
    assert data["summary"]["attacked"] == 2 and data["summary"]["conclusive"] == 1
    assert data["by_voice"][0]["name"] == "af_heart" and len(data["clips"]) == 2
    assert any(c["success"] for c in data["clips"])
    assert "--critical" in (out / "report.css").read_text()  # status color present
