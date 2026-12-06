"""Model work for quick jobs, run in a subprocess by the job runner:

    python -m ling_adv_mcp.worker score <job_dir>

Reads the job spec, synthesizes and/or scores audio, writes result.json.
Keeping torch / TTS / detectors out of the MCP server process means their
console output can never corrupt the protocol stream, and a crash in model
code can't take the server down.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _label(p_real):
    return "real" if p_real > 0.5 else "fake"


def score(job_dir):
    import platform_utils  # noqa: F401  (device env before torch)
    from asv_utils import ASV_MODELS_REGISTER, DEFAULT_AUDIO_OPTIONS, LEGACY_AUDIO_OPTIONS
    from api_detector import APIDetector, load_api_config
    from tts_utils import TTS_MODELS_REGISTER
    from utils import load_dataset

    job = json.loads((job_dir / "job.json").read_text())
    spec = job["spec"]
    texts, paths = spec.get("texts") or [], spec.get("audio_paths") or []
    tts = None
    if texts:
        tts = TTS_MODELS_REGISTER[spec["tts"]]()
        if spec.get("voice"):
            tts.update_voice(spec["voice"])

    if spec["detector"].startswith("api:"):
        det = APIDetector(tts=tts, config=load_api_config(spec["target_config"]))
        calibration = None
    else:
        calib = None
        if spec.get("calibrate", True) and tts is not None:
            calib = [d["text"] for d in load_dataset() if len(d["text"].split()) < 10]
        audio = dict(LEGACY_AUDIO_OPTIONS if spec.get("audio") == "legacy" else DEFAULT_AUDIO_OPTIONS)
        det = ASV_MODELS_REGISTER[spec["detector"]](tts=tts, calibration_data=calib, audio_options=audio,
                                                   calibration_options={"target_accuracy": 0.9})
        calibration = {k: v for k, v in (det.calibration_report or {}).items() if k != "history"}

    items = []
    if texts:
        audio_paths = tts(texts)
        probs = det(texts)[0] if not spec["detector"].startswith("api:") else det(texts, audio_paths=audio_paths)[0]
        items += [{"text": t, "audio_path": a, "p_real": float(p), "label": _label(p)}
                  for t, a, p in zip(texts, audio_paths, probs)]
    if paths:
        if spec["detector"].startswith("api:"):
            probs = det([None] * len(paths), audio_paths=paths)[0]
        else:
            probs = det.score_audio_files(paths)
        items += [{"audio_path": a, "p_real": float(p), "label": _label(p)} for a, p in zip(paths, probs)]

    result = {"detector": spec["detector"], "tts": spec.get("tts") if texts else None,
              "voice": getattr(tts, "voice", None), "audio": spec.get("audio", "fixed"),
              "calibration": calibration, "items": items}
    if spec["detector"].startswith("api:"):
        result["api_stats"] = det.get_stats()
    (job_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(f"[worker] scored {len(items)} item(s)")


def rewrites(job_dir):
    """Score original/rewrite transcript pairs: P(real) before and after, and
    whether the re-wording flips a detected-fake clip to real. This is the
    building block of a client-driven attack (the MCP agent proposes rewrites)."""
    import platform_utils  # noqa: F401
    from asv_utils import ASV_MODELS_REGISTER, DEFAULT_AUDIO_OPTIONS, LEGACY_AUDIO_OPTIONS
    from api_detector import APIDetector, load_api_config
    from tts_utils import TTS_MODELS_REGISTER
    from utils import load_dataset

    spec = json.loads((job_dir / "job.json").read_text())["spec"]
    pairs = spec["pairs"]
    tts = TTS_MODELS_REGISTER[spec["tts"]]()
    if spec.get("voice"):
        tts.update_voice(spec["voice"])

    if spec["detector"].startswith("api:"):
        det = APIDetector(tts=tts, config=load_api_config(spec["target_config"]))
        api = True
    else:
        calib = None
        if spec.get("calibrate", True):
            calib = [d["text"] for d in load_dataset() if len(d["text"].split()) < 10]
        audio = dict(LEGACY_AUDIO_OPTIONS if spec.get("audio") == "legacy" else DEFAULT_AUDIO_OPTIONS)
        det = ASV_MODELS_REGISTER[spec["detector"]](tts=tts, calibration_data=calib, audio_options=audio,
                                                   calibration_options={"target_accuracy": 0.9})
        api = False

    originals = [p["original"] for p in pairs]
    rewrites_ = [p["rewrite"] for p in pairs]
    all_texts = originals + rewrites_
    paths = tts(all_texts)
    probs = (det(all_texts, audio_paths=paths)[0] if api else det(all_texts)[0])
    n = len(pairs)
    items = []
    for i, pr in enumerate(pairs):
        before, after = float(probs[i]), float(probs[n + i])
        items.append({"original": pr["original"], "rewrite": pr["rewrite"],
                      "p_real_before": round(before, 4), "p_real_after": round(after, 4),
                      "delta_p_real": round(after - before, 4),
                      "flipped_to_real": before <= 0.5 < after,
                      "label_before": _label(before), "label_after": _label(after)})
    result = {"detector": spec["detector"], "tts": spec["tts"], "voice": getattr(tts, "voice", None),
              "audio": spec.get("audio", "fixed"), "items": items,
              "n_flipped": sum(x["flipped_to_real"] for x in items)}
    if api:
        result["api_stats"] = det.get_stats()
    (job_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(f"[worker] scored {n} rewrite pair(s); {result['n_flipped']} flipped to real")


def main():
    task, job_dir = sys.argv[1], Path(sys.argv[2])
    if task == "score":
        score(job_dir)
    elif task == "rewrites":
        rewrites(job_dir)
    else:
        sys.exit(f"unknown task {task}")


if __name__ == "__main__":
    main()
