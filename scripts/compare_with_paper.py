"""Compare a run of scripts/run_paper_grid.py with the paper's Tables A4-A6.

    python scripts/compare_with_paper.py [--results experiment_results/paper_grid] [--cos use]

Per cell (config x detector x voice x attack): OC (detected before attack),
ASR (attacked clips flipped to real), COS (similarity of successful attacks,
0-100) next to the paper's values; then means by detector and by attack,
and how well the cell ranking agrees with the paper (Spearman).
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VOICE_NAMES = {"bm_george": "British Male", "bf_lily": "British Female", "am_adam": "American Male",
               "af_heart": "American Female", "f5tts_male": "F5 Male", "DonaldTrump": "Donald Trump",
               "ElonMusk": "Elon Musk", "TaylorSwift": "Taylor Swift", "OprahWinfrey": "Oprah Winfrey"}
ATTACK_NAMES = {"pwws": "PWWS", "text_fooler": "TextFooler", "bae": "BAE", "bert_attack": "BertAttack"}


def pct(v):
    return float(str(v).rstrip("%")) if v not in (None, "") else float("nan")


def use_cosine(pairs, enc):
    import numpy as np
    if not pairs:
        return float("nan")
    a = np.asarray(enc.encode([p[0] for p in pairs]))
    b = np.asarray(enc.encode([p[1] for p in pairs]))
    return float(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))).mean() * 100)


def load_ours(results_dir, cos_mode):
    enc = None
    if cos_mode == "use":
        import platform_utils  # noqa: F401
        from textattack.constraints.semantics.sentence_encoders.universal_sentence_encoder import (
            UniversalSentenceEncoder)
        enc = UniversalSentenceEncoder()
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*", "*.json"))):
        d = json.load(open(f))
        if "log_summary" not in d:
            continue
        s = dict(d["log_summary"])
        succ, fail, skip = (s["Number of successful attacks:"], s["Number of failed attacks:"],
                            s["Number of skipped attacks:"])
        successful = [(r["original_text"], r["perturbed_text"]) for r in d["results"]
                      if r["original_score"] <= 0.5 < r["perturbed_score"]]
        cos = use_cosine(successful, enc) if enc else (d.get("similarity") or {}).get("avg_cos_successful")
        rows.append({
            "config": Path(f).parent.name,
            "detector": d["detector"].upper(),
            "voice": VOICE_NAMES.get(d["tts_voice"], d["tts_voice"]),
            "attack": ATTACK_NAMES.get(d["attacker"], d["attacker"]),
            "n": succ + fail + skip, "successes": succ, "attacked": succ + fail,
            "OC": pct(s["Original accuracy:"]), "AUA": pct(s["Accuracy under attack:"]),
            "ASR": pct(s["Attack success rate:"]) if succ + fail else float("nan"),
            "COS": cos if cos is not None else float("nan"),
        })
    return rows


def main():
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "experiment_results" / "paper_grid"))
    ap.add_argument("--paper", default=str(ROOT / "data" / "paper_results.json"))
    ap.add_argument("--cos", choices=["recorded", "use"], default="recorded",
                    help="COS from the results files (encoder used by the attack) or recomputed with USE (paper)")
    ap.add_argument("--out", default=str(ROOT / "analysis_out" / "paper_comparison"))
    args = ap.parse_args()

    ours = pd.DataFrame(load_ours(args.results, args.cos))
    if ours.empty:
        sys.exit(f"No results under {args.results}/<config>/")
    paper = pd.DataFrame(json.load(open(args.paper))["rows"]).rename(
        columns={"OC": "paper_OC", "AUA": "paper_AUA", "ASR": "paper_ASR", "COS": "paper_COS"})
    df = ours.merge(paper, on=["detector", "voice", "attack"], how="left")
    df["dASR"] = df["ASR"] - df["paper_ASR"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "cells.csv", index=False)

    lines = ["# Replication vs paper (Tables A4-A6)", "",
             f"- Cells run: {len(df)} (per configuration: {', '.join(f'{c} {k}' for c, k in df.groupby('config').size().items())}); "
             f"transcripts per cell: {sorted(df['n'].unique().tolist())} (paper: up to 1,439)",
             f"- COS: {'recomputed with USE (as in the paper)' if args.cos == 'use' else 'encoder used during the attack (SBERT unless --similarity use)'}",
             "- Paper means below are over the same detector/voice/attack cells that were run.",
             "- With ~10 transcripts per cell a single cell's ASR is very noisy (95% CI about ±30 points); "
             "the per-detector and per-attack means pool 16-20 cells.", ""]

    def summary(by):
        g = df.groupby(["config"] + by)
        t = g.agg(cells=("ASR", "size"), OC=("OC", "mean"), paper_OC=("paper_OC", "mean"),
                  ASR=("ASR", "mean"), paper_ASR=("paper_ASR", "mean"),
                  pooled_ASR=("successes", "sum"), attacked=("attacked", "sum"),
                  COS=("COS", "mean"), paper_COS=("paper_COS", "mean")).reset_index()
        t["pooled_ASR"] = 100 * t["pooled_ASR"] / t["attacked"].where(t["attacked"] > 0)
        return t.drop(columns="attacked")

    for title, by in [("By detector", ["detector"]), ("By attack", ["attack"]), ("By voice", ["voice"])]:
        t = summary(by)
        t.to_csv(out / f"by_{by[0]}.csv", index=False)
        lines += [f"## {title}", "", t.to_markdown(index=False, floatfmt=".1f"), ""]

    lines += ["## Agreement with the paper's cell ranking", ""]
    for config, g in df.dropna(subset=["ASR", "paper_ASR"]).groupby("config"):
        rho = g["ASR"].rank().corr(g["paper_ASR"].rank()) if len(g) > 2 else float("nan")
        lines.append(f"- {config}: {len(g)} cells, Spearman ρ(ASR, paper ASR) = {rho:.2f}, "
                     f"mean |ASR − paper| = {g['dASR'].abs().mean():.1f} points, "
                     f"mean ASR − paper = {g['dASR'].mean():+.1f} points")
    lines += ["", "## All cells", "",
              df[["config", "detector", "voice", "attack", "n", "OC", "paper_OC", "ASR", "paper_ASR", "dASR",
                  "COS", "paper_COS"]].sort_values(["config", "detector", "voice", "attack"])
              .to_markdown(index=False, floatfmt=".1f")]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
