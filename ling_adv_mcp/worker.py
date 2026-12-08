"""Model work for quick jobs, run as a subprocess by the job runner:

    python -m ling_adv_mcp.worker score    <job_dir>
    python -m ling_adv_mcp.worker rewrites <job_dir>

Synthesizes speech and sends it to the user's HTTP detector, then writes
result.json. Keeping TTS/torch out of the MCP server process means their
console output can't corrupt the stdio protocol and a crash can't take the
server down.
"""
import json
import sys
from pathlib import Path


def _label(p_real):
    return "real" if p_real > 0.5 else "fake"


def _detector_and_tts(spec):
    from ling_adv_mcp.config import load_config
    from ling_adv_mcp.detectors import make_detector
    from ling_adv_mcp.tts import make_tts
    tts = make_tts(spec["tts"], spec.get("voice"))
    det = make_detector(spec["target_config"], load_config().plugins_dir, tts=tts)
    return det, tts


def score(job_dir):
    spec = json.loads((job_dir / "job.json").read_text())["spec"]
    det, tts = _detector_and_tts(spec)
    items = []
    texts, paths = spec.get("texts") or [], spec.get("audio_paths") or []
    if texts:
        audio = tts(texts)
        probs = det(texts, audio_paths=audio)[0]
        items += [{"text": t, "audio_path": a, "p_real": float(p), "label": _label(p)}
                  for t, a, p in zip(texts, audio, probs)]
    if paths:
        probs = det([None] * len(paths), audio_paths=paths)[0]
        items += [{"audio_path": a, "p_real": float(p), "label": _label(p)} for a, p in zip(paths, probs)]
    result = {"detector": det.detector_name, "tts": spec.get("tts") if texts else None,
              "voice": getattr(tts, "voice", None), "items": items, "api_stats": det.get_stats()}
    (job_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(f"[worker] scored {len(items)} item(s)")


def rewrites(job_dir):
    """Score original/rewrite pairs: P(real) before and after, and whether the
    re-wording flips a detected-fake clip to real. The building block of a
    client-driven attack (the MCP agent proposes the rewrites)."""
    spec = json.loads((job_dir / "job.json").read_text())["spec"]
    det, tts = _detector_and_tts(spec)
    pairs = spec["pairs"]
    all_texts = [p["original"] for p in pairs] + [p["rewrite"] for p in pairs]
    probs = det(all_texts, audio_paths=tts(all_texts))[0]
    n = len(pairs)
    items = []
    for i, pr in enumerate(pairs):
        before, after = float(probs[i]), float(probs[n + i])
        items.append({"original": pr["original"], "rewrite": pr["rewrite"],
                      "p_real_before": round(before, 4), "p_real_after": round(after, 4),
                      "delta_p_real": round(after - before, 4), "flipped_to_real": before <= 0.5 < after,
                      "label_before": _label(before), "label_after": _label(after)})
    result = {"detector": det.detector_name, "tts": spec["tts"], "voice": getattr(tts, "voice", None),
              "items": items, "n_flipped": sum(x["flipped_to_real"] for x in items), "api_stats": det.get_stats()}
    (job_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(f"[worker] scored {n} rewrite pair(s); {result['n_flipped']} flipped to real")


def probe(job_dir):
    """Send audio to the target once and report the raw response and parsed
    P(fake), so a config can be verified before a full attack."""
    from ling_adv_mcp.config import load_config
    from ling_adv_mcp.detectors import make_detector
    from ling_adv_mcp.tts import make_tts
    spec = json.loads((job_dir / "job.json").read_text())["spec"]
    det = make_detector(spec["target_config"], load_config().plugins_dir, overrides=spec.get("overrides"))
    paths = list(spec.get("audio_paths") or [])
    if spec.get("texts"):
        tts = make_tts(spec["tts"], spec.get("voice"))
        paths += tts(spec["texts"])
    probes = []
    for p in paths:
        entry = {"audio_path": p}
        try:
            raw = det.query_raw(p)      # bypasses the cache on purpose
            entry["raw_response"] = raw
        except Exception as e:          # the request itself failed
            entry["error"] = f"request failed: {type(e).__name__}: {e}"
            probes.append(entry)
            continue
        try:                            # parsing may fail if score_path is wrong -> keep the raw response
            fake = det.parse_response(raw)
            entry.update(p_fake=round(fake, 4), verdict="fake" if fake >= det.threshold else "real")
        except Exception as e:
            entry["parse_error"] = (f"{type(e).__name__}: {e}. Inspect raw_response and fix the mapping "
                                    "(score_path / score_meaning) with update_target.")
        probes.append(entry)
    (job_dir / "result.json").write_text(json.dumps(
        {"url": det.config["url"], "overrides_applied": spec.get("overrides"), "probes": probes}, indent=2))
    print(f"[worker] probed {len(probes)} clip(s)")


def main():
    try:
        from dotenv import load_dotenv; load_dotenv()
    except ImportError:
        pass
    task, job_dir = sys.argv[1], Path(sys.argv[2])
    {"score": score, "rewrites": rewrites, "probe": probe}.get(task, lambda d: sys.exit(f"unknown task {task}"))(job_dir)


if __name__ == "__main__":
    main()
