"""Run the paper's open-source grid (detectors x TTS voices x attacks) under
two configurations, then compare with the paper (scripts/compare_with_paper.py).

    python scripts/run_paper_grid.py                       # defaults below
    python scripts/run_paper_grid.py --examples 50 --tts KokoroTTS

Configurations (each a separate output folder):
  paper  - the released code's behaviour: original audio input (no resampling,
           first ~4 s window), fixed-size batch-norm calibration, SBERT 0.84
  fixed  - 16 kHz full-clip audio, calibration until 90% held-out accuracy

Resumable: finished cells are skipped (attack.py -s True), so stop and rerun
at will. Failures are logged and the grid continues.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = {
    "paper": ["--legacy-audio", "--calib-target", "0"],
    "fixed": [],
}
TTS_VOICES = {
    "KokoroTTS": ["bm_george", "bf_lily", "am_adam", "af_heart"],  # British M/F, American M/F
    "F5TTS": ["f5tts_male"],
    "CoquiTTS": ["DonaldTrump", "ElonMusk", "TaylorSwift", "OprahWinfrey"],  # needs COQUI_TOS_AGREED=1
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detectors", default="RAWNET2,CLAD,AASIST2")
    ap.add_argument("--tts", default="KokoroTTS,F5TTS", help="Comma-separated, run in this order")
    ap.add_argument("--attacks", default="pwws,text_fooler,bae,bert_attack")
    ap.add_argument("--configs", default="paper,fixed")
    ap.add_argument("--examples", type=int, default=10, help="Transcripts per cell (paper: all 1,439)")
    ap.add_argument("--examples-f5", type=int, default=5, help="Transcripts per F5 cell (F5 is slow without a GPU)")
    ap.add_argument("--out", default=str(ROOT / "experiment_results" / "paper_grid"))
    ap.add_argument("--calib-bonafide", default="auto")
    args = ap.parse_args()

    log = Path(args.out) / "grid.log"
    log.parent.mkdir(parents=True, exist_ok=True)

    def note(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log, "a") as f:
            f.write(line + "\n")

    jobs = []
    for tts in args.tts.split(","):
        for config in args.configs.split(","):
            for det in args.detectors.split(","):
                jobs.append((tts, config, det))
    note(f"grid: {len(jobs)} runs x {len(args.attacks.split(','))} attacks x voices; out={args.out}")
    for i, (tts, config, det) in enumerate(jobs, 1):
        n = args.examples_f5 if tts == "F5TTS" else args.examples
        cmd = [sys.executable, str(ROOT / "attack.py"), "-d", det, "-t", tts,
               "--voices", ",".join(TTS_VOICES[tts]), "--attacks", args.attacks,
               "--num-examples", str(n), "--output-dir", str(Path(args.out) / config),
               "--calib-bonafide", args.calib_bonafide, "-s", "True"] + CONFIGS[config]
        note(f"({i}/{len(jobs)}) start {config} {det} {tts} n={n}")
        t0 = time.time()
        with open(Path(args.out) / f"{config}_{det}_{tts}.log", "a") as out:
            code = subprocess.call(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT)
        note(f"({i}/{len(jobs)}) {'done' if code == 0 else f'FAILED (exit {code})'} {config} {det} {tts} "
             f"in {(time.time() - t0) / 60:.1f} min")
    note("grid finished")


if __name__ == "__main__":
    main()
