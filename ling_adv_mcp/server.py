"""ling-adv-mcp: an MCP server for testing your own deepfake speech detector
with transcript-level adversarial attacks.

You expose your detector over HTTP, register it as a target, and the server
re-words transcripts, synthesizes them, sends the audio to your detector, and
reports which re-wordings make it classify synthetic speech as real.

    ling-adv-mcp                       # run the MCP server (stdio)
    ling-adv-mcp add-target ...        # register a detector (writes a target config)
    ling-adv-mcp list-targets
    ling-adv-mcp probe --name mine     # verify a target responds as expected
    ling-adv-mcp --transport streamable-http --port 8765   # local HTTP transport

Model work (TTS, attacks) runs in detached worker processes, so library output
can't corrupt the stdio protocol and long jobs survive client disconnects and
server restarts.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal, Optional

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ling_adv_mcp import progress as progress_mod
from ling_adv_mcp.config import api_targets, load_config
from ling_adv_mcp.jobs import JobError, JobManager
from ling_adv_mcp import tts_catalog

VERSION = "0.4.0"
ATTACKS = ["pwws", "text_fooler", "bae", "bert_attack"]

INSTRUCTIONS = """\
Test a deepfake speech detector with transcript-level adversarial attacks.
The detector must be reachable over HTTP and registered as a target (the
operator does this with `ling-adv-mcp add-target`); clients cannot pass URLs.

Workflow: server_info lists targets, voices, attacks and limits. probe_target
verifies a target responds correctly. score_text / score_audio / score_rewrites
return quickly. start_attack runs a background attack: poll get_attack_progress
for live counts, then get_attack_texts / get_job_results for the reworded
transcripts, and get_report for the summary. Jobs keep running if you
disconnect; list_jobs finds them.

An attack "succeeds" when a clip the detector flagged as fake (P(real) <= 0.5)
is classified real (P(real) > 0.5) after re-wording. Attacks need a
query_budget (each query is one call to the detector) and are capped by the
server. To run your own attack loop, propose rewrites and score them with
score_rewrites.
"""

cfg = load_config()
jobs = JobManager(cfg.jobs_dir, python_exe=cfg.python_exe,
                  cwd=Path(__file__).resolve().parent.parent, max_jobs=cfg.max_jobs, max_heavy_jobs=cfg.max_heavy_jobs)
mcp = MCPServer("ling-adv", version=VERSION, instructions=INSTRUCTIONS)

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
START = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True)
_device_cache = {}


# --------------------------------------------------------------- helpers
def _device():
    if not _device_cache:
        try:
            out = subprocess.run([cfg.python_exe, "-c", "from ling_adv_mcp.device import get_device; print(get_device())"],
                                 capture_output=True, text=True, timeout=120).stdout.strip()
            _device_cache["device"] = out or "unknown"
        except (OSError, subprocess.TimeoutExpired):
            _device_cache["device"] = "unknown"
    return _device_cache["device"]


def _target(name):
    targets = api_targets(cfg)
    if name not in targets:
        raise ToolError(f"Unknown target {name!r}. Registered: {sorted(targets) or 'none'} "
                        f"(the operator adds one with `ling-adv-mcp add-target`).")
    t = targets[name]
    if not t["authorization"]:
        raise ToolError(f"Target {name!r} has no 'authorization' field; the server only tests detectors whose "
                        "testing the operator has authorized.")
    return t


def _validate_overrides(target, overrides):
    """Reject overrides that would cross the security boundary (host/type/code)."""
    from ling_adv_mcp.detectors import load_target_config, validate_overrides
    try:
        return validate_overrides(load_target_config(target["path"]), overrides)
    except ValueError as e:
        raise ToolError(str(e))


def _tts_voices(tts, voices):
    """Validate the TTS backend is available and the voice(s) exist for it."""
    ok, reason = tts_catalog.availability(tts)
    if not ok:
        raise ToolError(f"TTS {tts!r}: {reason}")
    available = tts_catalog.voices(tts, cfg.voices_dir)
    if not available:
        raise ToolError(f"TTS {tts!r} has no voices available"
                        + (f"; add reference clips to {cfg.voices_dir}" if tts_catalog.BACKENDS[tts]['cloning'] else ""))
    chosen = voices or [available[0]]
    bad = [v for v in chosen if v not in available]
    if bad:
        raise ToolError(f"Unknown {tts} voice(s) {bad}; available: {available}")
    return chosen


def _job_view(job, log_lines=0):
    view = {k: job.get(k) for k in ("id", "kind", "status", "error", "exit_code")}
    import time
    for k in ("created", "started", "ended"):
        if job.get(k):
            view[k] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(job[k]))
    if job.get("started"):
        view["elapsed_minutes"] = round(((job.get("ended") or time.time()) - job["started"]) / 60, 1)
    view["spec"] = job.get("spec")
    d = Path(job["dir"])
    if job["kind"] == "attack":
        progress = {"cells_finished": len(list((d / "results").rglob("*.json"))),
                    "cells_expected": job.get("expected_outputs")}
        if job["status"] == "running":
            counts = progress_mod.current_cell_counts(_raw_log(job["id"]))
            if counts:
                progress["current_cell"] = counts
        view["progress"] = progress
    if log_lines:
        view["log_tail"] = jobs.log_tail(job["id"], log_lines)
    return view


def _raw_log(job_id, max_bytes=200_000):
    p = Path(jobs.job_dir(job_id)) / "log.txt"
    if not p.exists():
        return ""
    with open(p, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - max_bytes))
        return f.read().decode(errors="replace")


def _start(kind, spec, commands, expected=None, files=None):
    try:
        return _job_view(jobs.create(kind, spec, commands, expected_outputs=expected, files=files))
    except JobError as e:
        raise ToolError(str(e))


def _result(job):
    p = Path(job["dir"]) / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def _wait(job_id, wait_seconds, running_hint):
    job = jobs.wait(job_id, min(max(wait_seconds, 0), 110))
    if job["status"] == "finished":
        return {"job_id": job_id, "status": "finished", "result": _result(job)}
    view = _job_view(job, log_lines=5 if job["status"] == "failed" else 0)
    view["hint"] = running_hint if job["status"] not in ("failed", "cancelled") else "see log_tail"
    return view


# ------------------------------------------------------------------ tools
@mcp.tool(annotations=READ)
def server_info() -> dict[str, Any]:
    """What the server can do: registered detector targets, TTS voices,
    attacks, device and limits."""
    targets = api_targets(cfg)
    return {
        "version": VERSION, "device": _device(),
        "targets": {n: {"type": t["type"], "host": t["host"], "authorized": bool(t["authorization"]),
                        "description": t["description"]} for n, t in targets.items()},
        "tts": {n: {"available": tts_catalog.availability(n)[0], "status": tts_catalog.availability(n)[1],
                    "cloning": tts_catalog.BACKENDS[n]["cloning"], "voices": tts_catalog.voices(n, cfg.voices_dir),
                    "note": tts_catalog.BACKENDS[n]["note"]} for n in tts_catalog.names()},
        "attacks": ATTACKS,
        "similarity_checks": ["sbert", "use"],
        "limits": {k: getattr(cfg, k) for k in ("max_examples", "max_query_budget", "max_api_calls",
                                                "max_heavy_jobs", "max_jobs", "max_texts_per_score")},
        "running_jobs": [j["id"] for j in jobs.running()],
        "add_target_hint": "ling-adv-mcp add-target --name NAME --url URL --score-path PATH --authorization WHO",
    }


@mcp.tool(annotations=READ)
def get_target_config(target: str) -> dict[str, Any]:
    """The current config for a target, with header secrets masked. Use it to
    see how the detector is called (request format, score_path, headers) when a
    probe or attack isn't parsing correctly, then fix it with update_target."""
    t = _target(target)
    from ling_adv_mcp.detectors import load_target_config, mask_secrets
    cfg_obj = mask_secrets(load_target_config(t["path"]))
    return {"target": target, "type": cfg_obj.get("type", "http"), "config": cfg_obj,
            "tunable_hint": "adjust request/response/headers/url-path/threshold via update_target or "
                            "probe_target(overrides=...); host, type and code are fixed by the operator"}


@mcp.tool(annotations=START)
def probe_target(target: str, texts: Optional[list[str]] = None, audio_paths: Optional[list[str]] = None,
                 overrides: Optional[dict[str, Any]] = None, voice: Optional[str] = None,
                 tts: str = "KokoroTTS", wait_seconds: float = 90) -> dict[str, Any]:
    """Send audio to a target once and show the raw response and the parsed
    P(fake), to verify the target config is right before an attack. Give texts
    (synthesized) and/or audio_paths. Pass `overrides` to try a different
    request/response mapping without saving it (e.g. a corrected score_path or
    request format) — iterate here, then persist the working one with
    update_target. Overrides can't change the host, type or code."""
    t = _target(target)
    overrides = _validate_overrides(t, overrides) if overrides else None
    texts = [x.strip() for x in (texts or []) if x and x.strip()]
    files = _audio_files(audio_paths or [])
    if not texts and not files:
        raise ToolError("Give at least one text or audio file to probe with.")
    spec = {"target_config": t["path"], "overrides": overrides, "texts": texts, "audio_paths": files,
            "tts": tts, "voice": _tts_voices(tts, [voice] if voice else None)[0]}
    job = _start("probe", spec, [[cfg.python_exe, "-m", "ling_adv_mcp.worker", "probe", "{job_dir}"]])
    return _wait(job["id"], wait_seconds, "still running: get_job_results with this id")


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                                      open_world_hint=False))
def update_target(target: str, changes: dict[str, Any]) -> dict[str, Any]:
    """Persist a fix to how a detector is called/parsed (e.g. after a probe
    showed the wrong score_path or request format). `changes` is merged into
    the target config. You can tune the request/response mapping, headers,
    query params, threshold, and the URL *path* — but not the host, the target
    type, or any code reference (the operator fixed those). Verify first with
    probe_target(overrides=...). Returns the updated config (secrets masked)."""
    t = _target(target)
    import json as _json
    from ling_adv_mcp.detectors import apply_overrides, load_target_config, mask_secrets
    base = load_target_config(t["path"])
    merged = apply_overrides(base, _validate_overrides(t, changes))
    if base.get("type", "http") != "plugin":  # keep it a valid HTTP detector config
        from ling_adv_mcp.api_detector import load_api_config, APIDetectorError
        try:
            load_api_config(overrides=merged)
        except APIDetectorError as e:
            raise ToolError(f"resulting config is invalid: {e}")
    Path(t["path"]).write_text(_json.dumps(merged, indent=2))
    return {"target": target, "updated": True, "config": mask_secrets(merged)}


@mcp.tool(annotations=START)
def score_text(texts: list[str], target: str, voice: Optional[str] = None, tts: str = "KokoroTTS",
               wait_seconds: float = 55) -> dict[str, Any]:
    """Synthesize each text with a TTS voice and score it with a target
    detector. Returns P(real) and label per text."""
    texts = [t.strip() for t in texts if t and t.strip()]
    if not texts or len(texts) > cfg.max_texts_per_score or any(len(t) > 500 for t in texts):
        raise ToolError(f"Give 1-{cfg.max_texts_per_score} texts of up to 500 characters.")
    t = _target(target)
    spec = {"texts": texts, "target_config": t["path"], "tts": tts, "voice": _tts_voices(tts, [voice] if voice else None)[0]}
    job = _start("score", spec, [[cfg.python_exe, "-m", "ling_adv_mcp.worker", "score", "{job_dir}"]])
    return _wait(job["id"], wait_seconds, "still running: get_job_results with this id")


@mcp.tool(annotations=START)
def score_audio(paths: list[str], target: str, wait_seconds: float = 55) -> dict[str, Any]:
    """Score existing audio files (absolute paths, wav/flac/mp3/ogg) with a
    target detector. Returns P(real) and label per file."""
    files = _audio_files(paths)
    if not files or len(files) > cfg.max_texts_per_score:
        raise ToolError(f"Give 1-{cfg.max_texts_per_score} audio files.")
    t = _target(target)
    spec = {"audio_paths": files, "target_config": t["path"], "tts": "KokoroTTS"}
    job = _start("score", spec, [[cfg.python_exe, "-m", "ling_adv_mcp.worker", "score", "{job_dir}"]])
    return _wait(job["id"], wait_seconds, "still running: get_job_results with this id")


@mcp.tool(annotations=START)
def score_rewrites(pairs: list[dict[str, str]], target: str, voice: Optional[str] = None,
                   tts: str = "KokoroTTS", wait_seconds: float = 90) -> dict[str, Any]:
    """Score your own reworded transcripts. pairs: [{original, rewrite}, ...].
    Synthesizes each original and rewrite, scores both, and returns P(real)
    before and after and whether the rewrite flips a detected-fake clip to
    real. Lets you run your own attack loop: propose rewrites, score, refine."""
    clean = []
    for p in pairs:
        o, r = (p.get("original") or "").strip(), (p.get("rewrite") or "").strip()
        if not o or not r or len(o) > 500 or len(r) > 500:
            raise ToolError("Each pair needs non-empty 'original' and 'rewrite' (<= 500 chars).")
        clean.append({"original": o, "rewrite": r})
    if not clean or len(clean) > cfg.max_texts_per_score:
        raise ToolError(f"Give 1-{cfg.max_texts_per_score} pairs.")
    t = _target(target)
    if 2 * len(clean) > cfg.max_api_calls:
        raise ToolError(f"{2 * len(clean)} detector calls exceeds the server limit of {cfg.max_api_calls}.")
    spec = {"pairs": clean, "target_config": t["path"], "tts": tts, "voice": _tts_voices(tts, [voice] if voice else None)[0]}
    job = _start("score", spec, [[cfg.python_exe, "-m", "ling_adv_mcp.worker", "rewrites", "{job_dir}"]])
    return _wait(job["id"], wait_seconds, "still running: get_job_results with this id")


@mcp.tool(annotations=START)
def start_attack(target: str, query_budget: int, attacks: list[str] = ["text_fooler"],
                 voices: Optional[list[str]] = None, num_examples: int = 10, texts: Optional[list[str]] = None,
                 similarity: Literal["sbert", "use"] = "sbert", tts: str = "KokoroTTS") -> dict[str, Any]:
    """Start a background adversarial attack against a target detector. For
    each voice x attack, re-words num_examples transcripts (the built-in set,
    or your own `texts`) and records which the detector ends up calling real.
    query_budget caps detector calls per transcript (each is one call to your
    detector). attacks: pwws | text_fooler | bae | bert_attack. Poll with
    get_attack_progress, read results with get_attack_texts / get_job_results."""
    t = _target(target)
    voices = _tts_voices(tts, voices)
    bad = [a for a in attacks if a not in ATTACKS]
    if not attacks or bad:
        raise ToolError(f"Unknown attacks {bad}; choose from {ATTACKS}")
    if texts:
        texts = [x.strip() for x in texts if x and x.strip()]
        if not texts or len(texts) > cfg.max_examples or any(len(x) > 500 for x in texts):
            raise ToolError(f"At most {cfg.max_examples} texts of up to 500 characters.")
        num_examples = len(texts)
    if not 1 <= num_examples <= cfg.max_examples:
        raise ToolError(f"num_examples must be 1-{cfg.max_examples}.")
    if not 1 <= query_budget <= cfg.max_query_budget:
        raise ToolError(f"query_budget must be 1-{cfg.max_query_budget}.")
    worst = num_examples * len(attacks) * len(voices) * query_budget
    if worst > cfg.max_api_calls:
        raise ToolError(f"Worst case {worst} detector calls exceeds the server limit of {cfg.max_api_calls}; "
                        "reduce num_examples, attacks, voices or query_budget.")
    argv = [cfg.python_exe, "-m", "ling_adv_mcp.engine", "--api-config", t["path"], "--tts", tts,
            "--voices", ",".join(voices), "--attacks", ",".join(attacks), "--num-examples", str(num_examples),
            "--query-budget", str(query_budget), "--similarity", similarity,
            "--output-dir", "{job_dir}/results", "--skip", "True"]
    if texts:
        argv += ["--data", "{job_dir}/texts.txt"]
    spec = {"target": target, "attacks": attacks, "voices": voices, "num_examples": num_examples,
            "query_budget": query_budget, "similarity": similarity, "tts": tts, "custom_texts": bool(texts)}
    return _start("attack", spec, [argv], expected=len(attacks) * len(voices),
                  files={"texts.txt": "\n".join(texts) + "\n"} if texts else None)


@mcp.tool(annotations=READ)
def get_attack_progress(job_id: str) -> dict[str, Any]:
    """Live state of an attack. Returns finished cells (authoritative) and, for
    the cell running now, live counts (succeeded/failed/skipped/completed/total).
    Reworded transcripts appear when each cell completes (get_attack_texts)."""
    job = _load(job_id, "attack")
    d = Path(job["dir"])
    out = {"job": _job_view(job), "finished_cells": progress_mod.finished_cells(d)}
    if job["status"] == "running":
        out["current_cell"] = {"counts": progress_mod.current_cell_counts(_raw_log(job_id))}
    return out


@mcp.tool(annotations=READ)
def get_attack_texts(job_id: str, only_successful: bool = True, offset: int = 0, limit: int = 50) -> dict[str, Any]:
    """The reworded transcripts an attack produced: original, perturbed,
    word-level changes, and P(real) before and after. Paged with offset/limit."""
    job = _load(job_id, "attack")
    items = progress_mod.cell_examples(Path(job["dir"]), only_successful=only_successful)
    start = max(0, offset)
    page = items[start:start + max(1, min(limit, 200))]
    return {"total": len(items), "offset": start, "returned": len(page), "only_successful": only_successful,
            "items": page}


@mcp.tool(annotations=READ)
def get_job(job_id: str, log_lines: int = 15) -> dict[str, Any]:
    """Status and progress of a job, with the last log lines."""
    return _job_view(_load(job_id), log_lines=max(0, min(log_lines, 200)))


@mcp.tool(annotations=READ)
def get_job_results(job_id: str, offset: int = 0, limit: int = 20, only_successful: bool = False) -> dict[str, Any]:
    """Results of a job. Attack jobs: per-cell summary plus reworded transcripts
    (paged). score/probe jobs: their result tables."""
    job = _load(job_id)
    d = Path(job["dir"])
    out = {"job": _job_view(job)}
    if job["kind"] in ("score", "probe"):
        out["result"] = _result(job)
    elif job["kind"] == "attack":
        out["cells"] = progress_mod.finished_cells(d)
        items = progress_mod.cell_examples(d, only_successful=only_successful)
        start = max(0, offset)
        page = items[start:start + max(1, min(limit, 100))]
        out["examples"] = {"total": len(items), "offset": start, "returned": len(page), "items": page}
    return out


@mcp.tool(annotations=READ)
def get_report(job_id: str, save_path: Optional[str] = None) -> dict[str, Any]:
    """The full markdown report for an attack job (per-cell summary and the
    best reworded transcripts). Pass an absolute save_path to also write it."""
    job = _load(job_id, "attack")
    report = progress_mod.attack_report(job, progress_mod.finished_cells(Path(job["dir"])))
    out = {"job_id": job_id, "report_kind": "attack_summary", "report_markdown": report}
    if save_path:
        p = Path(save_path).expanduser()
        if not p.is_absolute():
            raise ToolError("save_path must be absolute.")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(report)
        out["saved_to"] = str(p)
    return out


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                                      open_world_hint=False))
def export_attack(job_id: str, out_dir: Optional[str] = None, only_successful: bool = False) -> dict[str, Any]:
    """Produce a report and save the attack's audio. Collects, from a finished
    attack, the original clip and the reworded (adversarial) clip for every
    attacked transcript, plus a separate folder of the successful ones — the
    clips that made the detector classify synthetic speech as real. Writes
    audio/ (originals, adversarial, successful), manifest.csv and report.md.
    out_dir defaults to the job's export/ folder; pass an absolute path to put
    it somewhere you can browse. Returns the locations and counts."""
    job = _load(job_id, "attack")
    if out_dir:
        d = Path(out_dir).expanduser()
        if not d.is_absolute():
            raise ToolError("out_dir must be absolute.")
    else:
        d = Path(job["dir"]) / "export"
    from ling_adv_mcp import export as export_mod
    summary = export_mod.collect(Path(job["dir"]), d, only_successful=only_successful)
    summary["job"] = _job_view(job)
    summary["report_markdown"] = (d / "report.md").read_text()[:6000]
    return summary


@mcp.tool(annotations=READ)
def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    """Most recent jobs first."""
    return [_job_view(j) for j in jobs.list()[:max(1, min(limit, 200))]]


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True,
                                      open_world_hint=False))
def cancel_job(job_id: str) -> dict[str, Any]:
    """Stop a running job. Finished cells/results are kept."""
    return _job_view(jobs.cancel(_load(job_id)["id"]))


def _load(job_id, kind=None):
    try:
        job = jobs.load(job_id)
    except JobError as e:
        raise ToolError(str(e))
    if kind and job["kind"] != kind:
        raise ToolError(f"Job {job_id} is a {job['kind']} job, not {kind}.")
    return job


def _audio_files(paths):
    files = []
    for p in paths:
        f = Path(p).expanduser()
        if not f.is_absolute() or not f.is_file() or f.suffix.lower() not in (".wav", ".flac", ".mp3", ".ogg"):
            raise ToolError(f"Not an absolute path to an audio file: {p}")
        files.append(str(f.resolve()))
    return files


@mcp.resource("jobs://{job_id}/log")
def job_log(job_id: str) -> str:
    """The last 200 log lines of a job."""
    return "\n".join(jobs.log_tail(job_id, 200))


@mcp.resource("jobs://{job_id}/report")
def job_report(job_id: str) -> str:
    """The attack job's full markdown report."""
    return get_report(job_id)["report_markdown"]


# --------------------------------------------------------------- CLI
def _add_target(args):
    if not args.authorization:
        sys.exit("--authorization is required (record who approved testing this detector).")
    if args.type == "plugin":
        if not args.module:
            sys.exit("--module is required for a plugin target (a .py file in the plugins directory).")
        cfg_obj = {"type": "plugin", "name": args.name, "module": args.module, "class": args.cls,
                   "authorization": args.authorization, "threshold": args.threshold}
        if args.option:
            cfg_obj["options"] = dict(o.split("=", 1) for o in args.option)
        verify = f"ensure {Path(cfg.plugins_dir) / (args.module + '.py')} exists, then: ling-adv-mcp probe --name {args.name} --text 'hello'"
    else:
        if not args.url or not args.score_path:
            sys.exit("--url and --score-path are required for an HTTP target.")
        from copy import deepcopy
        from ling_adv_mcp.api_detector import DEFAULT_CONFIG
        cfg_obj = deepcopy(DEFAULT_CONFIG)
        cfg_obj.update({"type": "http", "name": args.name, "url": args.url, "authorization": args.authorization})
        cfg_obj["request"]["format"] = args.request_format
        if args.file_field:
            cfg_obj["request"]["file_field"] = args.file_field
        cfg_obj["response"]["score_path"] = args.score_path
        cfg_obj["response"]["score_meaning"] = args.score_meaning
        if args.header:
            cfg_obj["headers"] = dict(h.split(":", 1) for h in args.header)
        verify = f"ling-adv-mcp probe --name {args.name} --text 'hello'"
    if args.description:
        cfg_obj["description"] = args.description
    dest = Path(cfg.targets_dir) / f"{args.name}.json"
    dest.write_text(json.dumps(cfg_obj, indent=2))
    print(f"Wrote {args.type} target '{args.name}' -> {dest}\nVerify it with: {verify}")


def _new_plugin(args):
    from ling_adv_mcp.detectors import PLUGIN_TEMPLATE
    dest = Path(cfg.plugins_dir) / f"{args.name}.py"
    if dest.exists() and not args.force:
        sys.exit(f"{dest} exists (use --force to overwrite).")
    dest.write_text(PLUGIN_TEMPLATE.format(name=args.name))
    print(f"Wrote plugin template -> {dest}\nImplement Detector.score(), then register it:\n"
          f"    ling-adv-mcp add-target --type plugin --name {args.name} --module {args.name} "
          f"--authorization 'internal'")


def _list_targets(args):
    targets = api_targets(cfg)
    if not targets:
        print(f"No targets in {cfg.targets_dir}. Add one with: ling-adv-mcp add-target ...")
        return
    for n, t in targets.items():
        print(f"{n:20} {t['type']:7} {t['host']:34} authorized={bool(t['authorization'])}  {t['description']}")


def _probe(args):
    from ling_adv_mcp.detectors import make_detector
    targets = api_targets(cfg)
    if args.name not in targets:
        sys.exit(f"Unknown target {args.name!r}; registered: {sorted(targets)}")
    det = make_detector(targets[args.name]["path"], cfg.plugins_dir)
    paths = list(args.audio or [])
    if args.text:
        from ling_adv_mcp.tts import make_tts
        paths += make_tts("KokoroTTS", args.voice)([args.text])
    if not paths:
        sys.exit("Give --text or --audio to probe with.")
    for p in paths:
        raw = det.query_raw(p)
        fake = det.parse_response(raw)
        print(f"\n== {p}\n{json.dumps(raw, indent=2)[:1500]}\nP(fake) = {fake:.4f} -> "
              f"{'FAKE' if fake >= det.threshold else 'REAL'}")


def _list_voices(args):
    print(f"voices directory: {cfg.voices_dir}\n")
    for n in tts_catalog.names():
        ok, reason = tts_catalog.availability(n)
        vs = tts_catalog.voices(n, cfg.voices_dir)
        kind = "cloning" if tts_catalog.BACKENDS[n]["cloning"] else "preset"
        print(f"{n:11} [{kind:7}] {'ready' if ok else reason}")
        print(f"            voices: {', '.join(vs) if vs else '(none)'}")


def _add_voice(args):
    import shutil
    src = Path(args.audio).expanduser()
    if not src.is_file():
        sys.exit(f"audio file not found: {src}")
    dst = Path(cfg.voices_dir) / f"{args.name}{src.suffix.lower()}"
    shutil.copy(src, dst)
    msg = f"Added reference voice '{args.name}' -> {dst}"
    if args.transcript:
        Path(cfg.voices_dir).joinpath(f"{args.name}.txt").write_text(args.transcript.strip() + "\n")
        msg += " (+ transcript)"
    else:
        msg += "\n  F5TTS also needs the spoken words: write them to " + str(Path(cfg.voices_dir) / f"{args.name}.txt")
    print(msg + f"\n  Use it: start_attack(..., tts='CoquiTTS'|'F5TTS', voices=['{args.name}'])")


def main():
    try:
        from dotenv import load_dotenv; load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(prog="ling-adv-mcp", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)

    at = sub.add_parser("add-target", help="register a detector target (HTTP or Python plugin)")
    at.add_argument("--name", required=True)
    at.add_argument("--type", choices=["http", "plugin"], default="http")
    at.add_argument("--authorization", required=True, help="who approved testing this detector")
    at.add_argument("--description", default="")
    # HTTP
    at.add_argument("--url", help="HTTP target: detector endpoint")
    at.add_argument("--score-path", help="HTTP target: path to the score in the JSON response")
    at.add_argument("--score-meaning", choices=["fake", "real"], default="fake")
    at.add_argument("--request-format", choices=["multipart", "json_base64", "raw"], default="multipart")
    at.add_argument("--file-field", default=None)
    at.add_argument("--header", action="append", default=[], help="HTTP header 'Name: value' (repeatable; ${VAR} for secrets)")
    # plugin
    at.add_argument("--module", help="plugin target: <module>.py in the plugins directory")
    at.add_argument("--class", dest="cls", default="Detector", help="plugin target: class name")
    at.add_argument("--threshold", type=float, default=0.5, help="plugin target: P(fake) >= threshold => fake")
    at.add_argument("--option", action="append", default=[], help="plugin target: option key=value passed to the class (repeatable)")
    at.set_defaults(func=_add_target)

    np_ = sub.add_parser("new-plugin", help="scaffold a Python detector plugin in the plugins directory")
    np_.add_argument("name")
    np_.add_argument("--force", action="store_true")
    np_.set_defaults(func=_new_plugin)

    lt = sub.add_parser("list-targets", help="list registered targets")
    lt.set_defaults(func=_list_targets)

    lv = sub.add_parser("list-voices", help="list TTS backends and their voices")
    lv.set_defaults(func=_list_voices)

    av = sub.add_parser("add-voice", help="add a reference clip for voice-cloning TTS (F5 / Coqui)")
    av.add_argument("--name", required=True)
    av.add_argument("--audio", required=True, help="reference WAV/MP3/FLAC of the voice to clone")
    av.add_argument("--transcript", default=None, help="the words spoken in the clip (required for F5TTS)")
    av.set_defaults(func=_add_voice)

    pr = sub.add_parser("probe", help="send one clip to a target and show the response")
    pr.add_argument("--name", required=True)
    pr.add_argument("--text", default=None)
    pr.add_argument("--audio", nargs="*", default=[])
    pr.add_argument("--voice", default=None)
    pr.set_defaults(func=_probe)

    args = ap.parse_args()
    if getattr(args, "func", None):
        return args.func(args)
    if args.transport == "stdio":
        mcp.run("stdio")
    else:
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            print(f"[ling-adv-mcp] WARNING: serving on {args.host} without authentication", file=sys.stderr)
        mcp.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
