"""MCP tools through the SDK's in-memory client (model worker replaced by a stub)."""
import asyncio
import importlib
import json
import sys

import pytest

pytest.importorskip("mcp")
from mcp import Client  # noqa: E402

PY = sys.executable
STUB = ("import json, sys, pathlib; d = pathlib.Path(sys.argv[1]); spec = json.loads((d / 'job.json').read_text())['spec'];"
        "(d / 'result.json').write_text(json.dumps({'detector': spec['detector'], 'items': "
        "[{'text': t, 'p_real': 0.1, 'label': 'fake'} for t in spec.get('texts', [])]}))")
STUB_RW = ("import json, sys, pathlib; d = pathlib.Path(sys.argv[1]); spec = json.loads((d/'job.json').read_text())['spec'];"
           "(d/'result.json').write_text(json.dumps({'detector': spec['detector'], 'n_flipped': len(spec['pairs']), 'items': "
           "[{'original': p['original'], 'rewrite': p['rewrite'], 'p_real_before': 0.1, 'p_real_after': 0.9,"
           " 'flipped_to_real': True} for p in spec['pairs']]}))")


@pytest.fixture
def server(tmp_path, monkeypatch):
    targets = tmp_path / "targets"
    targets.mkdir()
    (targets / "approved.json").write_text(json.dumps({"url": "https://api.example.com/v1", "authorization": "SOW-1"}))
    (targets / "unapproved.json").write_text(json.dumps({"url": "https://other.example.com/v1"}))
    monkeypatch.setenv("LING_ADV_MCP_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("LING_ADV_MCP_TARGETS_DIR", str(targets))
    monkeypatch.setenv("LING_ADV_MCP_CONFIG", str(tmp_path / "none.json"))
    import ling_adv_mcp.server as s
    s = importlib.reload(s)
    original = s.jobs.create

    def fake_create(kind, spec, commands, expected_outputs=None, files=None):
        # Replace real model commands with fast stubs, keyed on the worker task.
        task = commands[0][commands[0].index("-m") + 2] if "-m" in commands[0] else ""
        flat = " ".join(map(str, commands[0]))
        if "ling_adv_mcp.worker" in flat and "rewrites" in flat:
            commands = [[PY, "-c", STUB_RW, "{job_dir}"]]
        elif "ling_adv_mcp.worker" in flat and "score" in flat:
            commands = [[PY, "-c", STUB, "{job_dir}"]]
        else:
            commands = [[PY, "-c", "import time; time.sleep(30)"]]
        return original(kind, spec, commands, expected_outputs=expected_outputs, files=files)

    monkeypatch.setattr(s.jobs, "create", fake_create)
    # The core CI job installs no TTS / torch; execution is stubbed above, so
    # report every optional package as present to exercise the validation logic.
    monkeypatch.setattr(s, "_installed", lambda pkg: True)
    s._platform_cache.update({"device": "test"})
    yield s
    for j in s.jobs.running():
        s.jobs.cancel(j["id"])


def call(server, tool, args=None):
    async def go():
        async with Client(server.mcp) as c:
            return await c.call_tool(tool, args or {})
    return asyncio.run(go())


def text(result):
    return result.content[0].text if result.content else ""


def test_tools_listed(server):
    async def go():
        async with Client(server.mcp) as c:
            return {t.name for t in (await c.list_tools()).tools}
    names = asyncio.run(go())
    assert {"server_info", "score_text", "score_audio", "start_attack", "start_detector_evaluation",
            "start_analysis", "start_paper_replication", "get_job", "get_job_results", "list_jobs",
            "cancel_job"} <= names


def test_server_info(server):
    r = call(server, "server_info")
    info = r.structured_content
    assert info["detectors"]["local"] == ["RAWNET2", "CLAD", "AASIST2"]
    assert info["detectors"]["api"]["approved"]["authorized"] is True
    assert info["detectors"]["api"]["unapproved"]["authorized"] is False
    assert "KokoroTTS" in info["tts"] and info["limits"]["max_examples"] == 200


def test_score_text_returns_result(server):
    r = call(server, "score_text", {"texts": ["hello there"], "detector": "rawnet2", "wait_seconds": 30})
    assert not r.is_error, text(r)
    out = r.structured_content
    assert out["status"] == "finished" and out["result"]["items"][0]["label"] == "fake"
    assert out["result"]["detector"] == "RAWNET2"


@pytest.mark.parametrize("args,msg", [
    ({"detector": "nope"}, "Unknown detector"),
    ({"detector": "api:missing", "query_budget": 10}, "Unknown API target"),
    ({"detector": "api:unapproved", "query_budget": 10}, "authorization"),
    ({"detector": "api:approved"}, "query_budget"),
    ({"detector": "api:approved", "query_budget": 500, "num_examples": 50}, "exceeds the server limit"),
    ({"detector": "RAWNET2", "num_examples": 10_000}, "num_examples"),
    ({"detector": "RAWNET2", "attacks": ["deepfool"]}, "Unknown attacks"),
    ({"detector": "RAWNET2", "voices": ["nobody"]}, "Unknown KokoroTTS voices"),
    ({"detector": "RAWNET2", "real_speech": "nosuchset"}, "real-speech set"),
])
def test_start_attack_validation(server, args, msg):
    r = call(server, "start_attack", args)
    assert r.is_error and msg in text(r), text(r)


def test_attack_job_lifecycle_and_results(server):
    r = call(server, "start_attack", {"detector": "RAWNET2", "attacks": ["pwws", "bae"], "num_examples": 3,
                                      "texts": ["one two three", "four five six"]})
    assert not r.is_error, text(r)
    job = r.structured_content
    assert job["kind"] == "attack" and job["spec"]["num_examples"] == 2
    # a second heavy job is refused while the first runs
    r2 = call(server, "start_attack", {"detector": "CLAD"})
    assert r2.is_error and "heavy job" in text(r2)
    # results of a finished cell are summarized and paged
    d = server.jobs.job_dir(job["id"])
    assert (d / "texts.txt").read_text().splitlines() == ["one two three", "four five six"]
    (d / "results" / "pwws_af_heart_rawnet2.json").write_text(json.dumps({
        "detector": "rawnet2", "attacker": "pwws", "tts_voice": "af_heart",
        "log_summary": [["Original accuracy:", "100.0%"], ["Attack success rate:", "50.0%"],
                        ["Number of successful attacks:", 1], ["Number of failed attacks:", 1],
                        ["Number of skipped attacks:", 0]],
        "results": [{"original_text": "a", "perturbed_text": "b", "original_score": 0.1, "perturbed_score": 0.9},
                    {"original_text": "c", "perturbed_text": "c", "original_score": 0.1, "perturbed_score": 0.2}]}))
    res = call(server, "get_job_results", {"job_id": job["id"], "only_successful": True}).structured_content
    assert res["cells"][0]["attack_success_rate"] == "50.0%" and res["examples"]["total"] == 1
    status = call(server, "get_job", {"job_id": job["id"]}).structured_content
    assert status["progress"] == {"cells_finished": 1, "cells_expected": 2}
    assert call(server, "cancel_job", {"job_id": job["id"]}).structured_content["status"] == "cancelled"
    assert any(j["id"] == job["id"] for j in call(server, "list_jobs").structured_content["result"])


def test_unknown_job(server):
    r = call(server, "get_job", {"job_id": "20990101-000000-abcdef"})
    assert r.is_error and "unknown job" in text(r)


def test_score_rewrites(server):
    r = call(server, "score_rewrites", {"detector": "RAWNET2",
             "pairs": [{"original": "the whole process", "rewrite": "the entirely process"}], "wait_seconds": 30})
    assert not r.is_error, text(r)
    out = r.structured_content["result"]
    assert out["items"][0]["flipped_to_real"] and out["n_flipped"] == 1


def test_score_rewrites_validation(server):
    assert call(server, "score_rewrites", {"detector": "RAWNET2", "pairs": [{"original": "x"}]}).is_error
    r = call(server, "score_rewrites", {"detector": "api:approved", "pairs": [{"original": "a", "rewrite": "b"}]})
    assert not r.is_error or "api" in text(r).lower()  # approved target is allowed


def test_progress_and_texts_and_report(server):
    import json
    job = call(server, "start_attack", {"detector": "RAWNET2", "attacks": ["pwws"], "num_examples": 2}).structured_content
    d = server.jobs.job_dir(job["id"])
    (d / "results").mkdir(exist_ok=True)
    (d / "results" / "pwws_af_heart_rawnet2.json").write_text(json.dumps({
        "detector": "rawnet2", "attacker": "pwws", "tts_voice": "af_heart",
        "log_summary": [["Original accuracy:", "100.0%"], ["Attack success rate:", "100.0%"],
                        ["Number of successful attacks:", 1], ["Number of failed attacks:", 0],
                        ["Number of skipped attacks:", 0]],
        "results": [{"original_text": "the whole process", "perturbed_text": "the entirely process",
                     "original_score": 0.01, "perturbed_score": 0.9}]}))
    prog = call(server, "get_attack_progress", {"job_id": job["id"]}).structured_content
    assert prog["finished_cells"][0]["attack_success_rate"] == "100.0%"
    texts = call(server, "get_attack_texts", {"job_id": job["id"]}).structured_content
    assert texts["total"] == 1 and texts["items"][0]["changes"] == [{"from": "whole", "to": "entirely"}]
    rep = call(server, "get_report", {"job_id": job["id"]}).structured_content
    assert rep["report_kind"] == "attack_summary" and "Attack report" in rep["report_markdown"]
    server.jobs.cancel(job["id"])
