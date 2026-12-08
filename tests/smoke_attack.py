"""End-to-end smoke test (run by CI's full-stack job).

Starts the in-repo mock detector, registers it as a target, runs a one-sentence
attack through the real engine (Kokoro TTS -> mock HTTP detector -> TextAttack),
and checks a well-formed result file is written. Exits non-zero on failure.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def main():
    from mock_detector_server import MockDetectorServer, TOKEN
    os.environ["SMOKE_API_KEY"] = TOKEN
    work = Path(tempfile.mkdtemp(prefix="ling_adv_smoke_"))
    os.environ["LING_ADV_CACHE_DIR"] = str(work)

    with MockDetectorServer() as srv:
        cfg = {"name": "mock", "url": srv.url + "/detect", "authorization": "ci smoke",
               "headers": {"Authorization": "Bearer ${SMOKE_API_KEY}"},
               "request": {"format": "multipart", "file_field": "file"},
               "response": {"score_path": "result.fake_probability", "score_meaning": "fake"}}
        cfg_path = work / "mock.json"
        cfg_path.write_text(json.dumps(cfg))
        out = work / "out"

        from ling_adv_mcp.engine import run
        run(str(cfg_path), ["pwws"], ["af_heart"], num_examples=1, output_dir=str(out),
            query_budget=40, tts_name="KokoroTTS")

    files = list(out.glob("*.json"))
    assert files, "no result file written"
    data = json.loads(files[0].read_text())
    summary = dict(data["log_summary"])
    assert "Attack success rate:" in summary, summary
    assert data["results"] and "original_score" in data["results"][0]
    assert data["detector_stats"]["api_calls"] >= 1
    print(f"SMOKE OK: {files[0].name} | {summary['Attack success rate:']} | "
          f"{data['detector_stats']['api_calls']} detector calls")


if __name__ == "__main__":
    main()
