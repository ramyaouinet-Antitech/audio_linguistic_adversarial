"""MCP server: transcript-level adversarial attacks on deepfake speech detectors.

    ling-adv-mcp                                  # stdio (Claude Code / Desktop / any MCP client)
    ling-adv-mcp --transport streamable-http --port 8765    # local HTTP (no auth: keep on 127.0.0.1)

Model work (TTS, detectors, attacks) never runs in this process: every task
is a job executed by a detached runner, so library output can't corrupt the
stdio protocol, a crash can't kill the server, and long attacks survive
client disconnects and server restarts. Quick tools wait briefly for their
job and return the result directly.
"""
import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from ling_adv_mcp.config import REPO_ROOT, api_targets, load_config
from ling_adv_mcp.jobs import HEAVY_KINDS, JobError, JobManager
from ling_adv_mcp import progress as progress_mod

VERSION = "0.3.0"
DETECTORS = ["RAWNET2", "CLAD", "AASIST2"]
ATTACKS = ["pwws", "text_fooler", "bae", "bert_attack"]
TTS_CATALOG = {
    "KokoroTTS": {"voices": ["af_heart", "am_adam", "bf_lily", "bm_george"], "package": "kokoro",
                  "note": "default; American/British female/male"},
    "F5TTS": {"voices": ["f5tts_male", "BradPitt"], "package": "f5_tts", "note": "slow without a GPU"},
    "CoquiTTS": {"voices": ["DonaldTrump", "ElonMusk", "TaylorSwift", "OprahWinfrey"], "package": "TTS",
                 "note": "XTTS v2, non-commercial licence; needs COQUI_TOS_AGREED=1", "env": "COQUI_TOS_AGREED"},
    "OpenAITTS": {"voices": ["coral"], "package": None, "note": "commercial API; needs OPENAI_KEY", "env": "OPENAI_KEY"},
}
INSTRUCTIONS = """\
Tools for testing how deepfake speech detectors react to transcript-level
adversarial attacks (re-wording a sentence, synthesizing it, and checking
whether the detector now calls the synthetic speech real).

Workflow: call server_info first. score_text / score_audio return quickly.
start_attack, start_detector_evaluation, start_analysis and
start_paper_replication start background jobs: poll get_job, then read
get_job_results. Jobs keep running if you disconnect; list_jobs finds them.

While an attack runs, get_attack_progress shows live counts; a cell's reworded
transcripts appear when it completes. get_attack_texts returns the
original/perturbed pairs with word-level changes and scores. get_report gives
the full markdown report (and can save it to a file). To run your own attack,
propose re-worded transcripts and score them with score_rewrites, which reports
P(real) before/after and whether each rewrite flips the detector to "real".

Only use API targets (detector "api:<name>") that the server operator has
configured and authorized; the server refuses anything else. Attacks against
API targets need a query_budget and are capped by the server.
Interpretation: an attack "succeeds" when a clip the detector flagged as fake
is classified real after re-wording (P(real) > 0.5).
"""

cfg = load_config()
jobs = JobManager(cfg.jobs_dir, python_exe=cfg.python_exe, cwd=REPO_ROOT,
                  max_jobs=cfg.max_jobs, max_heavy_jobs=cfg.max_heavy_jobs)
mcp = MCPServer("ling-adv", version=VERSION, instructions=INSTRUCTIONS)

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
START = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True)
_platform_cache = {}


# --------------------------------------------------------------- helpers
def _installed(pkg):
    return pkg is None or importlib.util.find_spec(pkg) is not None


def _tts_status(name):
    t = TTS_CATALOG[name]
    if not _installed(t["package"]):
        extra = {"kokoro": "kokoro", "f5_tts": "f5", "TTS": "coqui"}[t["package"]]
        return f"not installed (python install.py --extras ...,{extra})"
    if t.get("env") and not os.environ.get(t["env"]):
        return f"needs {t['env']}"
    return "ready"


def _platform():
    if not _platform_cache:
        try:
            out = subprocess.run([cfg.python_exe, "-m", "platform_utils"], cwd=REPO_ROOT, capture_output=True,
                                 text=True, timeout=120).stdout
            _platform_cache.update(dict(l.strip().split(": ", 1) for l in out.splitlines() if ": " in l))
        except (OSError, subprocess.TimeoutExpired):
            _platform_cache["error"] = "could not query torch"
    return _platform_cache


def _real_speech_sets():
    root = Path(os.environ.get("LING_ADV_CACHE_DIR") or Path.home() / ".cache" / "audio_linguistic_adversarial") / "bonafide"
    return sorted(d.name for d in root.iterdir() if (d / "manifest.jsonl").exists()) if root.is_dir() else []


def _detector(name):
    """Validate a detector name -> (canonical name, api target info or None)."""
    if name.lower().startswith("api:"):
        targets = api_targets(cfg)
        t = name.split(":", 1)[1]
        if t not in targets:
            raise ToolError(f"Unknown API target {t!r}. Configured targets: {sorted(targets) or 'none'} "
                            f"(server config dir: {cfg.targets_dir}).")
        if not targets[t]["authorization"]:
            raise ToolError(f"API target {t!r} has no 'authorization' field in its config; the server only "
                            "calls targets whose testing has been authorized by the operator.")
        return f"api:{t}", targets[t]
    up = name.upper()
    if up not in DETECTORS:
        raise ToolError(f"Unknown detector {name!r}. Local: {DETECTORS}; API: 'api:<target>' (see server_info).")
    return up, None


def _tts(name, voices):
    if name not in TTS_CATALOG:
        raise ToolError(f"Unknown TTS {name!r}; choose from {list(TTS_CATALOG)}")
    status = _tts_status(name)
    if status != "ready":
        raise ToolError(f"{name} is {status}.")
    voices = voices or TTS_CATALOG[name]["voices"][:1]
    bad = [v for v in voices if v not in TTS_CATALOG[name]["voices"]]
    if bad:
        raise ToolError(f"Unknown {name} voices {bad}; available: {TTS_CATALOG[name]['voices']}")
    return voices


def _job_view(job, log_lines=0):
    view = {k: job.get(k) for k in ("id", "kind", "status", "error", "exit_code")}
    for k in ("created", "started", "ended"):
        if job.get(k):
            view[k] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(job[k]))
    if job.get("started"):
        view["elapsed_minutes"] = round(((job.get("ended") or time.time()) - job["started"]) / 60, 1)
    view["spec"] = job.get("spec")
    d = Path(job["dir"])
    if job["kind"] in ("attack", "grid"):
        done = len(list((d / "results").rglob("*.json")))
        progress = {"cells_finished": done, "cells_expected": job.get("expected_outputs")}
        if job["status"] == "running":
            counts = progress_mod.current_cell_counts(_raw_log(job["id"]))
            if counts:
                progress["current_cell"] = counts  # live counts of the cell being attacked now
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
        job = jobs.create(kind, spec, commands, expected_outputs=expected, files=files)
    except JobError as e:
        raise ToolError(str(e))
    return _job_view(job)


def _score_result(job):
    p = Path(job["dir"]) / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------ tools
@mcp.tool(annotations=READ)
def server_info() -> dict[str, Any]:
    """What this server can do: detectors (local + authorized API targets),
    TTS engines and voices, attacks, real-speech sets, device and limits."""
    targets = api_targets(cfg)
    return {
        "version": VERSION,
        "platform": _platform(),
        "detectors": {"local": DETECTORS,
                      "api": {n: {"host": t["host"], "authorized": bool(t["authorization"]),
                                  "description": t["description"]} for n, t in targets.items()}},
        "tts": {n: {"voices": t["voices"], "status": _tts_status(n), "note": t["note"]} for n, t in TTS_CATALOG.items()},
        "attacks": ATTACKS,
        "similarity_checks": {"sbert": "default", "use": "ready" if _installed("tensorflow_hub") else "needs extra 'use'"},
        "real_speech_sets": _real_speech_sets(),
        "analysis": "ready" if _installed("statsmodels") else "needs extra 'analysis'",
        "limits": {k: getattr(cfg, k) for k in ("max_examples", "max_query_budget", "max_api_calls",
                                                 "max_heavy_jobs", "max_jobs", "max_texts_per_score")},
        "running_jobs": [j["id"] for j in jobs.running()],
    }


@mcp.tool(annotations=START)
def score_text(texts: list[str], detector: str, tts: str = "KokoroTTS", voice: Optional[str] = None,
               audio: Literal["fixed", "legacy"] = "fixed", calibrate: bool = True,
               wait_seconds: float = 55) -> dict[str, Any]:
    """Synthesize each text with a TTS voice and score it with a detector.
    Returns P(real) and label per text. detector: RAWNET2 | CLAD | AASIST2 | api:<target>.
    audio: 'fixed' (16 kHz, whole clip) or 'legacy' (the paper's original code).
    calibrate: batch-norm calibration to the voice first (as attacks do; slower).
    If the job takes longer than wait_seconds, returns the job to poll with get_job."""
    texts = [t.strip() for t in texts if t and t.strip()]
    if not texts:
        raise ToolError("Give at least one non-empty text.")
    if len(texts) > cfg.max_texts_per_score or any(len(t) > 500 for t in texts):
        raise ToolError(f"At most {cfg.max_texts_per_score} texts of up to 500 characters.")
    det, target = _detector(detector)
    voices = _tts(tts, [voice] if voice else None)
    spec = {"texts": texts, "detector": det, "tts": tts, "voice": voices[0], "audio": audio,
            "calibrate": calibrate, "target_config": target["path"] if target else None}
    job = _start("score", spec, [[cfg.python_exe, "-m", "ling_adv_mcp.worker", "score", "{job_dir}"]])
    return _wait_for_score(job["id"], wait_seconds)


@mcp.tool(annotations=START)
def score_audio(paths: list[str], detector: str, audio: Literal["fixed", "legacy"] = "fixed",
                wait_seconds: float = 55) -> dict[str, Any]:
    """Score existing audio files (wav/flac/mp3/ogg, absolute paths) with a
    detector, without calibration. Returns P(real) and label per file."""
    files = []
    for p in paths:
        f = Path(p).expanduser()
        if not f.is_absolute() or not f.is_file() or f.suffix.lower() not in (".wav", ".flac", ".mp3", ".ogg"):
            raise ToolError(f"Not an absolute path to an audio file: {p}")
        files.append(str(f.resolve()))
    if not files or len(files) > cfg.max_texts_per_score:
        raise ToolError(f"Give 1-{cfg.max_texts_per_score} files.")
    det, target = _detector(detector)
    spec = {"audio_paths": files, "detector": det, "audio": audio, "calibrate": False,
            "target_config": target["path"] if target else None}
    job = _start("score", spec, [[cfg.python_exe, "-m", "ling_adv_mcp.worker", "score", "{job_dir}"]])
    return _wait_for_score(job["id"], wait_seconds)


def _wait_for_score(job_id, wait_seconds):
    job = jobs.wait(job_id, min(max(wait_seconds, 0), 110))
    if job["status"] == "finished":
        return {"job_id": job_id, "status": "finished", "result": _score_result(job)}
    view = _job_view(job, log_lines=5 if job["status"] == "failed" else 0)
    view["hint"] = "still running: call get_job / get_job_results with this job id" \
        if job["status"] not in ("failed", "cancelled") else "see log_tail"
    return view


@mcp.tool(annotations=START)
def start_attack(detector: str, attacks: list[str] = ["text_fooler"], tts: str = "KokoroTTS",
                 voices: Optional[list[str]] = None, num_examples: int = 10, texts: Optional[list[str]] = None,
                 query_budget: Optional[int] = None, similarity: Literal["sbert", "use"] = "sbert",
                 audio: Literal["fixed", "legacy"] = "fixed", calibration_target: float = 0.9,
                 real_speech: str = "auto") -> dict[str, Any]:
    """Start an adversarial attack job (background). For every voice x attack,
    attacks num_examples transcripts (the dataset's, or your own `texts`) and
    records which ones the detector ends up calling real.
    attacks: pwws | text_fooler | bae | bert_attack. query_budget: max detector
    queries per transcript (required for API targets). real_speech: real-speech
    set to measure the detector's false alarms after calibration ('auto' = vctk
    if fetched, 'none', or a set name). Returns the job; poll get_job."""
    det, target = _detector(detector)
    voices = _tts(tts, voices)
    bad = [a for a in attacks if a not in ATTACKS]
    if not attacks or bad:
        raise ToolError(f"Unknown attacks {bad}; choose from {ATTACKS}")
    if texts:
        texts = [t.strip() for t in texts if t and t.strip()]
        if len(texts) > cfg.max_examples or any(len(t) > 500 for t in texts):
            raise ToolError(f"At most {cfg.max_examples} texts of up to 500 characters.")
        num_examples = len(texts)
    if not 1 <= num_examples <= cfg.max_examples:
        raise ToolError(f"num_examples must be 1-{cfg.max_examples}.")
    if query_budget is not None and not 1 <= query_budget <= cfg.max_query_budget:
        raise ToolError(f"query_budget must be 1-{cfg.max_query_budget}.")
    if target:
        if query_budget is None:
            raise ToolError("Attacks on API targets need a query_budget (each query is a paid API call).")
        worst = num_examples * len(attacks) * len(voices) * query_budget
        if worst > cfg.max_api_calls:
            raise ToolError(f"Worst case {worst} API calls exceeds the server limit of {cfg.max_api_calls}; "
                            "reduce num_examples, attacks, voices or query_budget.")
    if similarity == "use" and not _installed("tensorflow_hub"):
        raise ToolError("similarity='use' needs the 'use' extra (python install.py --extras ...,use).")
    if real_speech not in ("auto", "none") and real_speech not in _real_speech_sets():
        raise ToolError(f"Unknown real-speech set {real_speech!r}; fetched: {_real_speech_sets()}")
    if not 0 <= calibration_target <= 1:
        raise ToolError("calibration_target must be between 0 and 1 (0 = original fixed-size calibration).")

    argv = [cfg.python_exe, str(REPO_ROOT / "attack.py"), "-t", tts, "--voices", ",".join(voices),
            "--attacks", ",".join(attacks), "--num-examples", str(num_examples), "--output-dir", "{job_dir}/results",
            "--similarity", similarity, "--calib-target", str(calibration_target),
            "--calib-bonafide", real_speech, "-s", "False"]
    argv += ["-d", "API", "--api-config", target["path"]] if target else ["-d", det]
    if query_budget is not None:
        argv += ["--query-budget", str(query_budget)]
    if audio == "legacy":
        argv += ["--legacy-audio"]
    if texts:
        argv += ["--data", "{job_dir}/texts.txt"]
    spec = {"detector": det, "attacks": attacks, "tts": tts, "voices": voices, "num_examples": num_examples,
            "custom_texts": bool(texts), "query_budget": query_budget, "similarity": similarity, "audio": audio,
            "calibration_target": calibration_target, "real_speech": real_speech}
    return _start("attack", spec, [argv], expected=len(attacks) * len(voices),
                  files={"texts.txt": "\n".join(texts) + "\n"} if texts else None)


@mcp.tool(annotations=START)
def start_detector_evaluation(detectors: list[str] = DETECTORS, tts: str = "KokoroTTS",
                              voices: Optional[list[str]] = None, real_sets: Optional[list[str]] = None,
                              n_spoof: int = 100) -> dict[str, Any]:
    """Clean (no attack) evaluation: per detector x voice, how many held-out
    synthetic clips are caught and how many real recordings are accepted,
    with F1, AUC and EER. real_sets default: all fetched real-speech sets."""
    dets = [_detector(d)[0] for d in detectors]
    if any(d.startswith("api:") for d in dets):
        raise ToolError("Clean evaluation is for local detectors; use score_text / score_audio for API targets.")
    voices = _tts(tts, voices)
    sets = real_sets or _real_speech_sets()
    if not sets or any(s not in _real_speech_sets() for s in sets):
        raise ToolError(f"Real-speech sets {sets} not available; fetched: {_real_speech_sets()} "
                        "(python real_speech.py vctk).")
    if not 10 <= n_spoof <= 1000:
        raise ToolError("n_spoof must be 10-1000.")
    argv = [cfg.python_exe, str(REPO_ROOT / "scripts" / "evaluate_detectors.py"), "--detectors", ",".join(dets),
            "--tts", tts, "--voices", ",".join(voices), "--real", ",".join(sets), "--n-spoof", str(n_spoof),
            "--out", "{job_dir}/results"]
    return _start("evaluate", {"detectors": dets, "tts": tts, "voices": voices, "real_sets": sets,
                               "n_spoof": n_spoof}, [argv])


@mcp.tool(annotations=START)
def start_analysis(job_ids: list[str], ppl_model: str = "gpt2", similarity: Literal["sbert", "use"] = "sbert",
                   skip: list[str] = []) -> dict[str, Any]:
    """Paper Section 6 analysis over finished attack/replication jobs: per-sample
    linguistic and acoustic features, logistic regression (Table 5) and detector
    approximators (Table 7). skip: feature groups to leave out
    (readability, tree_depth, ppl, similarity, dtw, duration, phoneme_ppl, aesthetics)."""
    if not _installed("statsmodels"):
        raise ToolError("Analysis needs the 'analysis' extra (python install.py --extras ...,analysis).")
    dirs = []
    for jid in job_ids:
        try:
            job = jobs.load(jid)
        except JobError as e:
            raise ToolError(str(e))
        if job["kind"] not in ("attack", "grid") or job["status"] != "finished":
            raise ToolError(f"Job {jid} is not a finished attack/replication job.")
        dirs += sorted({str(Path(p).parent) for p in glob.glob(f"{job['dir']}/results/**/*.json", recursive=True)})
    if not dirs:
        raise ToolError("No attack results in those jobs.")
    argv = [cfg.python_exe, "-m", "analysis.run", *dirs, "--out", "{job_dir}/results", "--ppl-model", ppl_model,
            "--similarity", similarity]
    if skip:
        argv += ["--skip", ",".join(skip)]
    return _start("analysis", {"job_ids": job_ids, "ppl_model": ppl_model, "similarity": similarity, "skip": skip},
                  [argv])


@mcp.tool(annotations=START)
def start_paper_replication(detectors: list[str] = DETECTORS, tts: list[str] = ["KokoroTTS"],
                            attacks: list[str] = ATTACKS, examples: int = 10,
                            configs: list[Literal["paper", "fixed"]] = ["paper", "fixed"]) -> dict[str, Any]:
    """Replicate the paper's open-source grid (detectors x voices x attacks)
    under the original code ('paper') and/or the corrected pipeline ('fixed'),
    then compare with the paper's Tables A4-A6 (get_job_results). Long-running:
    about 30-60 min per detector x voice on a laptop."""
    dets = [_detector(d)[0] for d in detectors]
    if any(d.startswith("api:") for d in dets):
        raise ToolError("Replication covers the paper's local detectors only.")
    for t in tts:
        _tts(t, None)
    bad = [a for a in attacks if a not in ATTACKS]
    if bad:
        raise ToolError(f"Unknown attacks {bad}")
    if not 1 <= examples <= cfg.max_examples:
        raise ToolError(f"examples must be 1-{cfg.max_examples}")
    grid = [cfg.python_exe, str(REPO_ROOT / "scripts" / "run_paper_grid.py"), "--detectors", ",".join(dets),
            "--tts", ",".join(tts), "--attacks", ",".join(attacks), "--examples", str(examples),
            "--examples-f5", str(max(1, examples // 2)), "--configs", ",".join(configs), "--out", "{job_dir}/results"]
    compare = [cfg.python_exe, str(REPO_ROOT / "scripts" / "compare_with_paper.py"),
               "--results", "{job_dir}/results", "--out", "{job_dir}/comparison"]
    expected = len(dets) * len(attacks) * len(configs) * sum(len(TTS_CATALOG[t]["voices"]) if t != "F5TTS" else 1
                                                            for t in tts)
    return _start("grid", {"detectors": dets, "tts": tts, "attacks": attacks, "examples": examples,
                           "configs": configs}, [grid, compare], expected=expected)


@mcp.tool(annotations=READ)
def get_job(job_id: str, log_lines: int = 15) -> dict[str, Any]:
    """Status and progress of a job (and the last log lines)."""
    try:
        return _job_view(jobs.load(job_id), log_lines=max(0, min(log_lines, 200)))
    except JobError as e:
        raise ToolError(str(e))


@mcp.tool(annotations=READ)
def get_job_results(job_id: str, offset: int = 0, limit: int = 20, only_successful: bool = False) -> dict[str, Any]:
    """Results of a job. Attack / replication jobs: per-cell summary (detected
    before attack, attack success rate, similarity, detector's real-speech
    scores) plus attacked transcripts paged with offset/limit. Other jobs:
    their result tables."""
    try:
        job = jobs.load(job_id)
    except JobError as e:
        raise ToolError(str(e))
    d = Path(job["dir"])
    out = {"job": _job_view(job)}
    if job["kind"] == "score":
        out["result"] = _score_result(job)
    elif job["kind"] in ("attack", "grid"):
        examples = progress_mod.cell_examples(d, only_successful=only_successful)
        out["cells"] = progress_mod.finished_cells(d)
        start = max(0, offset)
        out["examples"] = {"total": len(examples), "offset": start, "returned": 0, "items": []}
        out["examples"]["items"] = examples[start:start + max(1, min(limit, 100))]
        out["examples"]["returned"] = len(out["examples"]["items"])
        report = d / "comparison" / "report.md"
        if report.exists():
            out["paper_comparison"] = report.read_text()[:6000] + "\n...(use get_report for the full text)"
    elif job["kind"] == "evaluate":
        p = d / "results" / "detector_eval.json"
        out["evaluation"] = json.loads(p.read_text()) if p.exists() else None
    elif job["kind"] == "analysis":
        p = d / "results" / "report.md"
        out["report"] = p.read_text()[:8000] if p.exists() else None
        out["files"] = sorted(str(x) for x in (d / "results").glob("*.csv"))
    return out


@mcp.tool(annotations=READ)
def get_attack_progress(job_id: str, include_live: bool = True) -> dict[str, Any]:
    """Live state of an attack while it runs. Returns finished cells
    (authoritative) and, for the cell being attacked now, live running counts
    (succeeded / failed / skipped / completed / total). The per-transcript
    re-wordings become available when each cell completes (read them with
    get_attack_texts / get_job_results); the counts update continuously."""
    try:
        job = jobs.load(job_id)
    except JobError as e:
        raise ToolError(str(e))
    if job["kind"] not in ("attack", "grid"):
        raise ToolError(f"Job {job_id} is a {job['kind']} job, not an attack.")
    d = Path(job["dir"])
    out = {"job": _job_view(job), "finished_cells": progress_mod.finished_cells(d)}
    if include_live and job["status"] == "running":
        log = _raw_log(job_id)
        out["current_cell"] = {"counts": progress_mod.current_cell_counts(log),
                               "results_so_far": progress_mod.parse_live_results(log)}
    return out


@mcp.tool(annotations=READ)
def get_attack_texts(job_id: str, only_successful: bool = True, offset: int = 0, limit: int = 50) -> dict[str, Any]:
    """The re-worded transcripts an attack produced: for each one the original
    text, the perturbed text, the word-level changes, and P(real) before and
    after. Finished cells only; paged with offset/limit."""
    try:
        job = jobs.load(job_id)
    except JobError as e:
        raise ToolError(str(e))
    if job["kind"] not in ("attack", "grid"):
        raise ToolError(f"Job {job_id} is a {job['kind']} job, not an attack.")
    items = progress_mod.cell_examples(Path(job["dir"]), only_successful=only_successful)
    start = max(0, offset)
    page = items[start:start + max(1, min(limit, 200))]
    return {"total": len(items), "offset": start, "returned": len(page), "only_successful": only_successful,
            "items": page}


@mcp.tool(annotations=START)
def score_rewrites(pairs: list[dict[str, str]], detector: str, tts: str = "KokoroTTS",
                   voice: Optional[str] = None, audio: Literal["fixed", "legacy"] = "fixed",
                   calibrate: bool = True, wait_seconds: float = 90) -> dict[str, Any]:
    """Score your own re-worded transcripts. pairs: [{original, rewrite}, ...].
    Synthesizes each original and rewrite with the TTS voice, scores both with
    the detector, and returns P(real) before and after and whether the rewrite
    flips a detected-fake clip to real. This lets the client run its own
    adversarial loop: propose rewrites, score, refine. detector: RAWNET2 | CLAD
    | AASIST2 | api:<target>."""
    clean = []
    for p in pairs:
        o, r = (p.get("original") or "").strip(), (p.get("rewrite") or "").strip()
        if not o or not r:
            raise ToolError("Each pair needs non-empty 'original' and 'rewrite'.")
        if len(o) > 500 or len(r) > 500:
            raise ToolError("Transcripts must be at most 500 characters.")
        clean.append({"original": o, "rewrite": r})
    if not clean or len(clean) > cfg.max_texts_per_score:
        raise ToolError(f"Give 1-{cfg.max_texts_per_score} pairs.")
    det, target = _detector(detector)
    voices = _tts(tts, [voice] if voice else None)
    if target and 2 * len(clean) > cfg.max_api_calls:
        raise ToolError(f"{2 * len(clean)} API calls exceeds the server limit of {cfg.max_api_calls}.")
    spec = {"pairs": clean, "detector": det, "tts": tts, "voice": voices[0], "audio": audio,
            "calibrate": calibrate and not target, "target_config": target["path"] if target else None}
    job = _start("score", spec, [[cfg.python_exe, "-m", "ling_adv_mcp.worker", "rewrites", "{job_dir}"]])
    return _wait_for_score(job["id"], wait_seconds)


@mcp.tool(annotations=READ)
def get_report(job_id: str, save_path: Optional[str] = None) -> dict[str, Any]:
    """The full markdown report for a job: the paper comparison for a
    replication, the Section 6 report for an analysis, the detector-evaluation
    table for an evaluation, or a generated summary for an attack. Pass an
    absolute save_path to also write it to a file you can open."""
    try:
        job = jobs.load(job_id)
    except JobError as e:
        raise ToolError(str(e))
    d = Path(job["dir"])
    candidates = {
        "grid": [d / "comparison" / "report.md"],
        "analysis": [d / "results" / "report.md"],
        "evaluate": [d / "results" / "detector_eval.md"],
    }
    report, kind = None, None
    for path in candidates.get(job["kind"], []):
        if path.exists():
            report, kind = path.read_text(), path.name
            break
    if report is None and job["kind"] in ("attack", "grid"):
        report, kind = progress_mod.attack_report(job, progress_mod.finished_cells(d)), "attack_summary"
    if report is None:
        raise ToolError(f"No report available yet for {job['kind']} job {job_id} "
                        f"(status {job['status']}).")
    out = {"job_id": job_id, "report_kind": kind, "report_markdown": report}
    if save_path:
        p = Path(save_path).expanduser()
        if not p.is_absolute():
            raise ToolError("save_path must be absolute.")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(report)
        out["saved_to"] = str(p)
    return out


@mcp.tool(annotations=READ)
def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    """Most recent jobs first."""
    return [_job_view(j) for j in jobs.list()[:max(1, min(limit, 200))]]


@mcp.tool(annotations=ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True,
                                      open_world_hint=False))
def cancel_job(job_id: str) -> dict[str, Any]:
    """Stop a running job. Finished cells/results are kept."""
    try:
        return _job_view(jobs.cancel(job_id))
    except JobError as e:
        raise ToolError(str(e))


@mcp.resource("jobs://{job_id}/log")
def job_log(job_id: str) -> str:
    """The last 200 log lines of a job."""
    return "\n".join(jobs.log_tail(job_id, 200))


@mcp.resource("jobs://{job_id}/report")
def job_report(job_id: str) -> str:
    """The job's full markdown report (same as get_report)."""
    return get_report(job_id)["report_markdown"]


def main():
    ap = argparse.ArgumentParser(description="ling-adv MCP server")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if args.transport == "stdio":
        mcp.run("stdio")
    else:
        if args.host not in ("127.0.0.1", "localhost", "::1"):
            print(f"[ling-adv-mcp] WARNING: serving on {args.host} without authentication", file=sys.stderr)
        mcp.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
