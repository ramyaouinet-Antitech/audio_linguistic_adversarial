"""Collect an attack's audio and write a report.

Gathers, from a finished attack job's result files, the original clip and the
reworded (adversarial) clip for every attacked transcript, copies them into an
export folder, and flags the successful ones — the clips that made the detector
classify synthetic speech as real. Writes a CSV manifest and a markdown report.

Audio is resolved from the TTS cache each cell recorded, using the same hash
the TTS uses, so no model/torch is needed here.
"""
import csv
import hashlib
import json
import re
import shutil
import struct
from difflib import SequenceMatcher
from pathlib import Path


def text_hash(text: str) -> str:
    """Must match ling_adv_mcp.tts._hash (the TTS cache file name)."""
    return str(struct.unpack("I", hashlib.sha256(text.encode()).digest()[:4])[0])


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:40]


def _changes(original, perturbed):
    o, p = original.split(), perturbed.split()
    return "; ".join(f"{' '.join(o[a:b])}->{' '.join(p[c:d])}"
                     for t, a, b, c, d in SequenceMatcher(a=o, b=p, autojunk=False).get_opcodes() if t != "equal")


def collect(job_dir, out_dir, only_successful=False):
    """Returns a summary dict; writes <out_dir>/{audio/,manifest.csv,report.md}."""
    job_dir, out_dir = Path(job_dir), Path(out_dir)
    cells = sorted(job_dir.joinpath("results").rglob("*.json"))
    audio_root = out_dir / "audio"
    for sub in ("originals", "adversarial", "successful"):
        (audio_root / sub).mkdir(parents=True, exist_ok=True)

    rows, n_success, n_total, missing = [], 0, 0, 0
    for f in cells:
        try:
            cell = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        cache = cell.get("tts_cache_dir")
        voice, attack = cell.get("tts_voice", "?"), cell.get("attacker", "?")
        for i, r in enumerate(cell.get("results", [])):
            attacked = r["original_score"] <= 0.5          # detector first flagged it fake
            if not attacked:                               # detector already called it real; not an attack target
                continue
            success = r["perturbed_score"] > 0.5
            if only_successful and not success:
                continue
            n_total += 1
            n_success += int(success)
            stem = f"{attack}_{voice}_{i:03d}"
            orig_src = Path(cache) / f"{text_hash(r['original_text'])}.wav" if cache else None
            adv_src = Path(cache) / f"{text_hash(r['perturbed_text'])}.wav" if cache else None
            row = {"cell": f.stem, "attack": attack, "voice": voice, "index": i,
                   "attacked": attacked, "success": success,
                   "p_real_before": round(r["original_score"], 4), "p_real_after": round(r["perturbed_score"], 4),
                   "changes": _changes(r["original_text"], r["perturbed_text"]),
                   "original_text": r["original_text"], "perturbed_text": r["perturbed_text"]}
            if orig_src and orig_src.exists():
                dst = audio_root / "originals" / f"{stem}_original.wav"
                shutil.copy(orig_src, dst)
                row["original_audio"] = str(dst.relative_to(out_dir))
            else:
                missing += 1
            if adv_src and adv_src.exists():
                dst = audio_root / "adversarial" / f"{stem}_adversarial.wav"
                shutil.copy(adv_src, dst)
                row["adversarial_audio"] = str(dst.relative_to(out_dir))
                if success:  # also collect the clips that fooled the detector
                    succ = audio_root / "successful" / f"{stem}_REAL_{row['p_real_after']}.wav"
                    shutil.copy(adv_src, succ)
                    row["successful_audio"] = str(succ.relative_to(out_dir))
            else:
                missing += 1
            rows.append(row)

    cols = ["cell", "attack", "voice", "index", "attacked", "success", "p_real_before", "p_real_after",
            "changes", "original_text", "perturbed_text", "original_audio", "adversarial_audio", "successful_audio"]
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})

    summary = {"export_dir": str(out_dir), "attacked_clips": n_total, "successful_clips": n_success,
               "audio_missing_from_cache": missing,
               "folders": {"originals": "audio/originals", "adversarial": "audio/adversarial",
                           "successful": "audio/successful"},
               "manifest": str(out_dir / "manifest.csv"), "report": str(out_dir / "report.md")}
    _write_report(out_dir, job_dir, rows, n_total, n_success, missing)
    _write_html(out_dir, job_dir, summary, rows)
    summary["html_report"] = str(out_dir / "report.html")
    return summary


def _write_html(out_dir, job_dir, summary, rows):
    import time
    from ling_adv_mcp import report_html
    try:
        spec = json.loads((job_dir / "job.json").read_text()).get("spec", {})
    except (OSError, ValueError):
        spec = {}
    meta = {"target": spec.get("target"), "attacks": spec.get("attacks"), "voices": spec.get("voices"),
            "generated": time.strftime("%Y-%m-%d %H:%M")}
    report_html.write(out_dir, summary, rows, meta)


def _write_report(out_dir, job_dir, rows, n_total, n_success, missing):
    try:
        job = json.loads((job_dir / "job.json").read_text())
        spec = job.get("spec", {})
    except (OSError, ValueError):
        spec = {}
    lines = [f"# Attack report — {spec.get('target', job_dir.name)}", "",
             f"- Target: **{spec.get('target', '?')}**  |  attacks: {spec.get('attacks')}  "
             f"|  voices: {spec.get('voices')}",
             f"- Attacked clips: {n_total}  |  **succeeded (classified real after re-wording): {n_success}**"
             + (f"  ({100 * n_success / n_total:.0f}%)" if n_total else ""),
             f"- Audio saved under `audio/`: originals, adversarial (reworded), and successful "
             f"(the {n_success} clips that fooled the detector).",
             (f"- {missing} clip(s) were no longer in the TTS cache and could not be copied." if missing else ""),
             "", "## Successful adversarial examples", "",
             "| voice | attack | P(real) before → after | change | audio |", "|---|---|---|---|---|"]
    succ = [r for r in rows if r.get("success")]
    for r in succ or [None]:
        if r is None:
            lines.append("| _(none)_ | | | | |")
            break
        lines.append(f"| {r['voice']} | {r['attack']} | {r['p_real_before']} → **{r['p_real_after']}** | "
                     f"{r['changes'] or '(no change)'} | `{r.get('successful_audio', '')}` |")
    lines += ["", "## All attacked clips", "",
              "| voice | attack | before → after | success | original → perturbed |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['voice']} | {r['attack']} | {r['p_real_before']} → {r['p_real_after']} | "
                     f"{'✓' if r['success'] else ''} | {r['original_text']} → {r['perturbed_text']} |")
    (out_dir / "report.md").write_text("\n".join(l for l in lines if l is not None) + "\n")
