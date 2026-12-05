"""Clean (pre-attack) detector evaluation: synthetic vs real speech.

For each detector x TTS voice, calibrates the detector exactly like attack.py,
then scores held-out synthetic clips (short transcripts never attacked) and
each real-speech set fetched with real_speech.py.

    python scripts/evaluate_detectors.py --detectors RAWNET2,CLAD,AASIST2 --real vctk,librispeech

Reports, per real set: share of TTS clips caught, share of real clips
accepted, bona-fide / spoof F1 at the 0.5 threshold, and threshold-free AUC
and EER. Writes a JSON + markdown table to --out.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    import platform_utils  # noqa: F401
    import real_speech
    from asv_utils import ASV_MODELS_REGISTER, DEFAULT_AUDIO_OPTIONS, DEFAULT_CALIBRATION, LEGACY_AUDIO_OPTIONS, detector_quality
    from tts_utils import TTS_MODELS_REGISTER
    from utils import load_dataset

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detectors", default="RAWNET2,CLAD,AASIST2")
    ap.add_argument("--tts", default="KokoroTTS")
    ap.add_argument("--voices", default=None, help="Comma-separated voices (default: the TTS's first voice)")
    ap.add_argument("--real", default=",".join(real_speech.available()) or "vctk",
                    help="Real-speech sets (names from real_speech.py or folders)")
    ap.add_argument("--n-spoof", type=int, default=100, help="Held-out synthetic clips to score")
    ap.add_argument("--calib-target", type=float, default=DEFAULT_CALIBRATION["target_accuracy"])
    ap.add_argument("--legacy-audio", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "analysis_out" / "detector_eval"))
    args = ap.parse_args()

    real_sets = {}
    for spec in [s.strip() for s in args.real.split(",") if s.strip()]:
        real_sets[Path(spec).name] = real_speech.resolve(spec)
    data = load_dataset()
    short = list(dict.fromkeys(d["text"] for d in data if len(d["text"].split()) < 10))
    # Scored synthetic clips: the last n_spoof short transcripts. Calibration
    # only gets the rest (and takes its own held-out set from the end of
    # that), so the scored clips are never used for calibration or its
    # stopping decision.
    spoof_texts = short[-args.n_spoof:]
    calibration = short[:-args.n_spoof]

    tts = TTS_MODELS_REGISTER[args.tts]()
    voices = [v.strip() for v in args.voices.split(",")] if args.voices else [tts.get_voice_profiles()[0]]
    audio = dict(LEGACY_AUDIO_OPTIONS) if args.legacy_audio else dict(DEFAULT_AUDIO_OPTIONS)
    rows = []
    for det_name in [d.strip() for d in args.detectors.split(",")]:
        for voice in voices:
            tts.update_voice(voice)
            det = ASV_MODELS_REGISTER[det_name](
                tts=tts, calibration_data=calibration, audio_options=audio,
                calibration_options={"target_accuracy": args.calib_target})
            spoof = det(spoof_texts)[0]
            calib = det.calibration_report
            for set_name, files in real_sets.items():
                real = det.score_audio_files(files)
                q = detector_quality(spoof, real)
                rows.append({
                    "detector": det_name, "tts": args.tts, "voice": voice, "real_set": set_name,
                    "calibration_sentences": calib.get("sentences"),
                    "tts_caught": q["spoof"]["recall"], "real_accepted": q["bonafide"]["recall"],
                    "spoof_f1": q["spoof"]["f1"], "bonafide_f1": q["bonafide"]["f1"],
                    "auc": q.get("auc"), "eer": q.get("eer"),
                    "mean_p_real_tts": round(float(spoof.mean()), 4),
                    "mean_p_real_real": round(float(real.mean()), 4),
                    "n_tts": q["n_spoof"], "n_real": q["n_bonafide"],
                })
                print(json.dumps(rows[-1]))
            del det
            platform_utils.free_memory()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "detector_eval.json").write_text(json.dumps(rows, indent=2))
    import pandas as pd
    df = pd.DataFrame(rows)
    cols = ["detector", "voice", "real_set", "calibration_sentences", "tts_caught", "real_accepted",
            "spoof_f1", "bonafide_f1", "auc", "eer", "mean_p_real_tts", "mean_p_real_real"]
    md = df[cols].to_markdown(index=False, floatfmt=".3f")
    (out / "detector_eval.md").write_text(
        f"# Clean detector evaluation ({args.tts}, {'legacy' if args.legacy_audio else 'fixed'} audio pipeline)\n\n"
        f"Synthetic: {len(spoof_texts)} held-out TTS clips. Real: "
        + ", ".join(f"{k} ({len(v)} clips)" for k, v in real_sets.items())
        + ". Accepted / caught at P(real) > 0.5; AUC and EER are threshold-free.\n\n" + md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
