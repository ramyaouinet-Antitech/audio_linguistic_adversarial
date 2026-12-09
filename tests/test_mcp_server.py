"""MCP server tools, through the SDK's in-memory client, with model work stubbed."""
import asyncio
import importlib
import json
import sys

import pytest

pytest.importorskip("mcp")
from mcp import Client  # noqa: E402

PY = sys.executable
# Stubs that mimic the worker's result.json without any model stack.
STUB_SCORE = ("import json,sys,pathlib; d=pathlib.Path(sys.argv[1]); spec=json.loads((d/'job.json').read_text())['spec'];"
              "(d/'result.json').write_text(json.dumps({'detector':'mock','items':"
              "[{'text':t,'p_real':0.1,'label':'fake'} for t in spec.get('texts',[])]}))")
STUB_RW = ("import json,sys,pathlib; d=pathlib.Path(sys.argv[1]); spec=json.loads((d/'job.json').read_text())['spec'];"
           "(d/'result.json').write_text(json.dumps({'detector':'mock','n_flipped':len(spec['pairs']),'items':"
           "[{'original':p['original'],'rewrite':p['rewrite'],'p_real_before':0.1,'p_real_after':0.9,"
           "'flipped_to_real':True} for p in spec['pairs']]}))")
STUB_PROBE = ("import json,sys,pathlib; d=pathlib.Path(sys.argv[1]);"
              "(d/'result.json').write_text(json.dumps({'url':'http://mock','probes':[{'p_fake':0.4,'verdict':'real'}]}))")


@pytest.fixture
def server(tmp_path, monkeypatch):
    targets = tmp_path / "targets"
    targets.mkdir()
    (targets / "mock.json").write_text(json.dumps({"url": "https://mock.example/detect", "authorization": "test"}))
    (targets / "noauth.json").write_text(json.dumps({"url": "https://other.example/detect"}))
    (targets / "plug.json").write_text(json.dumps({"type": "plugin", "module": "m", "authorization": "test"}))
    monkeypatch.setenv("LING_ADV_MCP_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("LING_ADV_MCP_TARGETS_DIR", str(targets))
    monkeypatch.setenv("LING_ADV_MCP_PLUGINS_DIR", str(tmp_path / "plugins"))
    monkeypatch.setenv("LING_ADV_MCP_CONFIG", str(tmp_path / "none.json"))
    import ling_adv_mcp.server as s
    s = importlib.reload(s)
    original = s.jobs.create

    def fake_create(kind, spec, commands, expected_outputs=None, files=None):
        flat = " ".join(map(str, commands[0]))
        if "rewrites" in flat:
            cmd = [[PY, "-c", STUB_RW, "{job_dir}"]]
        elif "worker" in flat and "probe" in flat:
            cmd = [[PY, "-c", STUB_PROBE, "{job_dir}"]]
        elif "worker" in flat and "score" in flat:
            cmd = [[PY, "-c", STUB_SCORE, "{job_dir}"]]
        else:  # engine (attack)
            cmd = [[PY, "-c", "import time; time.sleep(30)"]]
        return original(kind, spec, cmd, expected_outputs=expected_outputs, files=files)

    monkeypatch.setattr(s.jobs, "create", fake_create)
    # the unit CI job installs no TTS; execution is stubbed, so report Kokoro as ready
    monkeypatch.setattr(s.tts_catalog, "availability", lambda n: (True, "ready"))
    s._device_cache.update({"device": "test"})
    yield s
    for j in s.jobs.running():
        s.jobs.cancel(j["id"])


def call(server, tool, args=None):
    async def go():
        async with Client(server.mcp) as c:
            return await c.call_tool(tool, args or {})
    return asyncio.run(go())


def text(r):
    return r.content[0].text if r.content else ""


def test_tools_listed(server):
    async def go():
        async with Client(server.mcp) as c:
            return {t.name for t in (await c.list_tools()).tools}
    names = asyncio.run(go())
    assert {"server_info", "probe_target", "get_target_config", "update_target", "score_text", "score_audio",
            "score_rewrites", "start_attack", "get_attack_progress", "get_attack_texts", "get_job",
            "get_job_results", "get_report", "export_attack", "list_jobs", "cancel_job"} == names


def test_server_info(server):
    info = call(server, "server_info").structured_content
    assert info["targets"]["mock"] == {"type": "http", "host": "mock.example", "authorized": True, "description": ""}
    assert info["targets"]["noauth"]["authorized"] is False
    assert info["targets"]["plug"]["type"] == "plugin"
    assert info["tts"]["KokoroTTS"]["voices"][0] == "af_heart"
    assert info["attacks"] == ["pwws", "text_fooler", "bae", "bert_attack"]
    assert info["limits"]["max_examples"] == 200


def test_score_text(server):
    r = call(server, "score_text", {"texts": ["hello there"], "target": "mock", "wait_seconds": 30})
    assert not r.is_error, text(r)
    assert r.structured_content["result"]["items"][0]["label"] == "fake"


def test_score_rewrites(server):
    r = call(server, "score_rewrites", {"target": "mock", "wait_seconds": 30,
             "pairs": [{"original": "the whole process", "rewrite": "the entirely process"}]})
    assert not r.is_error, text(r)
    assert r.structured_content["result"]["n_flipped"] == 1


def test_probe_target(server):
    r = call(server, "probe_target", {"target": "mock", "texts": ["hi"], "wait_seconds": 30})
    assert not r.is_error, text(r)
    assert r.structured_content["result"]["probes"][0]["verdict"] == "real"


@pytest.mark.parametrize("tool,args,msg", [
    ("score_text", {"texts": ["x"], "target": "missing"}, "Unknown target"),
    ("score_text", {"texts": ["x"], "target": "noauth"}, "authorization"),
    ("start_attack", {"target": "mock", "query_budget": 10, "attacks": ["deepfool"]}, "Unknown attacks"),
    ("start_attack", {"target": "mock", "query_budget": 10, "voices": ["nobody"]}, "Unknown KokoroTTS voice"),
    ("start_attack", {"target": "mock", "query_budget": 10, "num_examples": 10000}, "num_examples"),
    ("start_attack", {"target": "mock", "query_budget": 99999}, "query_budget"),
    ("start_attack", {"target": "mock", "query_budget": 500, "num_examples": 200}, "exceeds the server limit"),
])
def test_validation(server, tool, args, msg):
    r = call(server, tool, args)
    assert r.is_error and msg in text(r), text(r)


def test_attack_lifecycle(server):
    r = call(server, "start_attack", {"target": "mock", "attacks": ["pwws", "bae"], "num_examples": 3,
                                      "query_budget": 50, "texts": ["one two three", "four five six"]})
    assert not r.is_error, text(r)
    job = r.structured_content
    assert job["kind"] == "attack" and job["spec"]["num_examples"] == 2
    # one heavy job at a time
    assert "heavy job" in text(call(server, "start_attack", {"target": "mock", "query_budget": 50}))
    d = server.jobs.job_dir(job["id"])
    assert (d / "texts.txt").read_text().splitlines() == ["one two three", "four five six"]
    (d / "results" / "pwws_af_heart_mock.json").write_text(json.dumps({
        "detector": "mock", "attacker": "pwws", "tts_voice": "af_heart",
        "log_summary": [["Original accuracy:", "100.0%"], ["Attack success rate:", "50.0%"],
                        ["Number of successful attacks:", 1], ["Number of failed attacks:", 1],
                        ["Number of skipped attacks:", 0]],
        "results": [{"original_text": "the whole process", "perturbed_text": "the entirely process",
                     "original_score": 0.1, "perturbed_score": 0.9},
                    {"original_text": "no change", "perturbed_text": "no change",
                     "original_score": 0.1, "perturbed_score": 0.2}]}))
    prog = call(server, "get_attack_progress", {"job_id": job["id"]}).structured_content
    assert prog["finished_cells"][0]["attack_success_rate"] == "50.0%"
    texts = call(server, "get_attack_texts", {"job_id": job["id"]}).structured_content
    assert texts["total"] == 1 and texts["items"][0]["changes"] == [{"from": "whole", "to": "entirely"}]
    rep = call(server, "get_report", {"job_id": job["id"]}).structured_content
    assert rep["report_kind"] == "attack_summary" and "Attack report" in rep["report_markdown"]
    assert call(server, "cancel_job", {"job_id": job["id"]}).structured_content["status"] == "cancelled"


def test_attack_plugin_target(server):
    r = call(server, "start_attack", {"target": "plug", "query_budget": 20, "num_examples": 2})
    assert not r.is_error, text(r)
    assert r.structured_content["spec"]["target"] == "plug"


def test_unknown_job(server):
    r = call(server, "get_job", {"job_id": "20990101-000000-abcdef"})
    assert r.is_error and "unknown job" in text(r)


def test_get_and_update_target(server):
    gc = call(server, "get_target_config", {"target": "mock"}).structured_content
    assert gc["type"] == "http" and "config" in gc
    # persist a mapping fix (same host) -> succeeds
    up = call(server, "update_target", {"target": "mock",
              "changes": {"response": {"score_path": "result.fake", "score_meaning": "fake"}}})
    assert not up.is_error, text(up)
    assert up.structured_content["config"]["response"]["score_path"] == "result.fake"
    # reloads from disk on next call
    gc2 = call(server, "get_target_config", {"target": "mock"}).structured_content
    assert gc2["config"]["response"]["score_path"] == "result.fake"


@pytest.mark.parametrize("changes,msg", [
    ({"url": "https://evil.example/x"}, "same scheme and host"),
    ({"type": "plugin"}, "cannot change"),
    ({"authorization": "x"}, "cannot change"),
])
def test_update_target_rejects_boundary(server, changes, msg):
    r = call(server, "update_target", {"target": "mock", "changes": changes})
    assert r.is_error and msg in text(r), text(r)


def test_probe_overrides_validated(server):
    # illegal override rejected before any job starts
    r = call(server, "probe_target", {"target": "mock", "texts": ["x"],
                                      "overrides": {"url": "https://evil.example/x"}})
    assert r.is_error and "same scheme and host" in text(r)
