"""Read an attack job's live state and reports from its files.

attack.py / TextAttack print each result to the job log as it finishes, so the
current (not-yet-saved) cell can be read from the log tail; finished cells come
from their result JSON. Reports are built from the finished cells plus any
comparison/analysis markdown the job produced.
"""
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

_RESULT = re.compile(r"-{5,}\s*Result\s+(\d+)\s*-{5,}")
# e.g. "[[0 (100%)]] --> [[1 (85%)]]" or "[[0 (100%)]] --> [[[FAILED]]]"
_VERDICT = re.compile(r"\[\[(\d+)\s*\((\d+)%\)\]\]\s*-->\s*(\[\[\[(FAILED|SKIPPED)\]\]\]|\[\[(\d+)\s*\((\d+)%\)\]\])")
# "[Succeeded / Failed / Skipped / Total] 1 / 1 / 1 / 3:  75%|###| 3/4"
# the bracket's 4th number is the running count; the tqdm "3/4" is progress / cell size.
_BAR = re.compile(r"\[Succeeded / Failed / Skipped / Total\]\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)\s*/\s*\d+.*?\|\s*(\d+)/(\d+)")
_MARK = re.compile(r"\[\[(.+?)\]\]")


def _p_real(label, conf_pct):
    """TextAttack prints the predicted class (0=fake, 1=real) and its
    confidence; convert to P(real)."""
    c = conf_pct / 100.0
    return round(c if label == 1 else 1 - c, 4)


def _changes(original, perturbed):
    o = _MARK.findall(original or "")
    p = _MARK.findall(perturbed or "")
    pairs = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(a=o, b=p, autojunk=False).get_opcodes():
        if tag != "equal":
            pairs.append({"from": " ".join(o[i1:i2]), "to": " ".join(p[j1:j2])})
    return pairs


def parse_live_results(log_text):
    """Per-result modifications parsed from the (current cell's) log output.
    Returns list of dicts with index, outcome, texts, scores and word changes."""
    lines = log_text.replace("\r", "\n").splitlines()
    starts = [(m, i) for i, l in enumerate(lines) for m in [_RESULT.match(l.strip())] if m]
    out = []
    for n, (m, i) in enumerate(starts):
        block = lines[i + 1: starts[n + 1][1] if n + 1 < len(starts) else len(lines)]
        v = next((_VERDICT.search(l) for l in block if _VERDICT.search(l)), None)
        if not v:
            continue
        outcome = "success" if v.group(5) else (v.group(4) or "").lower()
        rec = {"index": int(m.group(1)), "outcome": outcome,
               "p_real_before": _p_real(int(v.group(1)), int(v.group(2)))}
        if outcome == "success":
            texts = [l for l in block if "[[" in l and "-->" not in l and "/ Total]" not in l]
            if len(texts) >= 2:
                orig, pert = texts[0], texts[1]
                rec["original"] = _MARK.sub(r"\1", orig)
                rec["perturbed"] = _MARK.sub(r"\1", pert)
                rec["changes"] = _changes(orig, pert)
            rec["p_real_after"] = _p_real(int(v.group(5)), int(v.group(6)))
        out.append(rec)
    return out


def current_cell_counts(log_text):
    """Succeeded / failed / skipped / total of the cell currently running."""
    bars = _BAR.findall(log_text.replace("\r", "\n"))
    if not bars:
        return None
    s, f, k, done, total = (int(x) for x in bars[-1])
    return {"succeeded": s, "failed": f, "skipped": k, "completed": done, "total_in_cell": total}


def finished_cells(job_dir):
    """Authoritative per-cell summaries from the saved result JSON files."""
    cells = []
    for f in sorted(Path(job_dir).joinpath("results").rglob("*.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if "log_summary" not in r:
            continue
        s = dict(r["log_summary"])
        ev = (r.get("calibration") or {}).get("detector_eval") or {}
        cells.append({
            "cell": f.stem, "config": f.parent.name, "file": str(f),
            "detector": r.get("detector"), "attack": r.get("attacker"), "voice": r.get("tts_voice"),
            "detected_before_attack": s.get("Original accuracy:"),
            "attack_success_rate": s.get("Attack success rate:"),
            "successes": s.get("Number of successful attacks:"),
            "failures": s.get("Number of failed attacks:"),
            "skipped": s.get("Number of skipped attacks:"),
            "avg_queries": s.get("Avg num queries:"),
            "similarity_of_successes": (r.get("similarity") or {}).get("avg_cos_successful"),
            "real_speech_auc": ev.get("auc"), "real_speech_eer": ev.get("eer"),
            "real_speech_accepted": (ev.get("bonafide") or {}).get("recall"),
            "api_stats": r.get("detector_stats"),
        })
    return cells


def cell_examples(job_dir, only_successful=False):
    """Every attacked transcript with its original/perturbed text, scores and
    word-level changes, across all finished cells."""
    items = []
    for f in sorted(Path(job_dir).joinpath("results").rglob("*.json")):
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if "results" not in r:
            continue
        for x in r["results"]:
            ok = x["original_score"] <= 0.5 < x["perturbed_score"]
            if only_successful and not ok:
                continue
            changed = x["perturbed_text"] != x["original_text"]
            items.append({
                "cell": f.stem, "detector": r.get("detector"), "attack": r.get("attacker"),
                "voice": r.get("tts_voice"), "success": ok,
                "original": x["original_text"], "perturbed": x["perturbed_text"],
                "changes": _word_changes(x["original_text"], x["perturbed_text"]) if changed else [],
                "p_real_before": round(x["original_score"], 4), "p_real_after": round(x["perturbed_score"], 4),
            })
    return items


def _word_changes(original, perturbed):
    o, p = original.split(), perturbed.split()
    return [{"from": " ".join(o[i1:i2]), "to": " ".join(p[j1:j2])}
            for tag, i1, i2, j1, j2 in SequenceMatcher(a=o, b=p, autojunk=False).get_opcodes() if tag != "equal"]


def _pct(v):
    try:
        return float(str(v).rstrip("%"))
    except (TypeError, ValueError):
        return None


def attack_report(job, cells):
    """A standalone markdown report for an attack/replication job."""
    spec = job.get("spec", {})
    lines = [f"# Attack report — job {job['id']}", "",
             f"- Status: {job['status']}" + (f" ({job['error']})" if job.get('error') else ""),
             f"- Detector(s): {spec.get('detector') or spec.get('detectors')}  |  TTS: {spec.get('tts')}  "
             f"|  attacks: {spec.get('attacks')}",
             f"- Audio pipeline: {spec.get('audio', 'fixed')}  |  similarity: {spec.get('similarity', 'sbert')}"
             f"  |  transcripts/cell: {spec.get('num_examples') or spec.get('examples')}",
             f"- Cells finished: {len(cells)}", ""]
    if cells:
        asr = [_pct(c["attack_success_rate"]) for c in cells if _pct(c["attack_success_rate"]) is not None]
        if asr:
            lines.append(f"- Mean attack success rate: {sum(asr) / len(asr):.1f}%  "
                         f"(an attack succeeds when a detected-fake clip is classified real after re-wording)")
        lines += ["", "| cell | detector | attack | voice | detected before | attack success | real-speech AUC |",
                  "|---|---|---|---|---|---|---|"]
        for c in cells:
            lines.append(f"| {c['cell']} | {c['detector']} | {c['attack']} | {c['voice']} | "
                         f"{c['detected_before_attack']} | {c['attack_success_rate']} | {c['real_speech_auc']} |")
    return "\n".join(lines) + "\n"
