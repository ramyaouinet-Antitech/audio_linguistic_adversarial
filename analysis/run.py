"""Section 6 analysis: features -> logistic regression (Table 5) -> approximators (Table 7).

    python -m analysis.run experiment_results/analysis_demo --out analysis_out/demo

Inputs are results JSON files written by attack.py (files or folders). One
observation = one attacked transcript (attacks skipped because the clip was
already classified as real are excluded); target = the detector classifies
the final adversarial audio as bona fide (P(real) > 0.5).
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path


def _ensure_macos_openmp():
    """XGBoost / LightGBM wheels for macOS expect Homebrew's libomp. If it is
    missing, re-run this command with PyTorch's bundled libomp on the dyld
    search path (it must be set before the process starts)."""
    if sys.platform != "darwin" or os.environ.get("LING_ADV_OMP_REEXEC"):
        return
    try:
        import xgboost  # noqa: F401
        import lightgbm  # noqa: F401
        return
    except Exception as e:
        if "libomp" not in str(e):
            return
    import importlib.util
    spec = importlib.util.find_spec("torch")
    if spec is None:
        return
    torch_lib = os.path.join(os.path.dirname(spec.origin), "lib")
    if not os.path.exists(os.path.join(torch_lib, "libomp.dylib")):
        return
    env = dict(os.environ, LING_ADV_OMP_REEXEC="1",
               DYLD_LIBRARY_PATH=os.pathsep.join(filter(None, [torch_lib, os.environ.get("DYLD_LIBRARY_PATH")])))
    os.execve(sys.executable, [sys.executable, "-m", "analysis.run"] + sys.argv[1:], env)


FEATURE_GROUPS = ("readability", "tree_depth", "ppl", "similarity", "dtw", "duration", "phoneme_ppl", "aesthetics")


def load_results(inputs):
    files = []
    for p in inputs:
        files += sorted(glob.glob(os.path.join(p, "*.json"))) if os.path.isdir(p) else [p]
    out = []
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        if "results" in d and "detector" in d:
            out.append((f, d))
    return out


def experiment_meta(path, d):
    ev = (d.get("calibration") or {}).get("detector_eval") or {}
    return {
        "experiment": Path(path).stem,
        "attacker": d.get("attacker"),
        "detector": d.get("detector"),
        "tts": d.get("tts"),
        "voice": d.get("tts_voice"),
        "tts_cache_dir": d.get("tts_cache_dir"),
        "audio_encoder_similarity": d.get("audio_encoder_similarity"),
        "spoof_f1": (ev.get("spoof") or {}).get("f1"),
        "bonafide_f1": (ev.get("bonafide") or {}).get("f1"),
        "similarity_encoder": (d.get("similarity") or {}).get("encoder"),
    }


class AudioLocator:
    """Finds the TTS clip attack.py generated for a text; re-synthesizes it
    if it is no longer in the cache (unless synthesis is disabled)."""

    def __init__(self, fallback_tts=None, synthesize=True):
        self.fallback_tts = fallback_tts
        self.synthesize = synthesize
        self.engines = {}

    def __call__(self, meta, text):
        from utils import hash_to_int32
        cache_dir = meta.get("tts_cache_dir")
        tts_name = meta.get("tts") or self.fallback_tts
        if not cache_dir and tts_name:
            from tts_utils import TTS_MODELS_REGISTER
            from vars import tts_cache_dir
            cls = TTS_MODELS_REGISTER[tts_name]
            cache_dir = os.path.join(tts_cache_dir, f"{cls.__name__}-v{cls.cache_version}", meta["voice"])
        if cache_dir:
            path = os.path.join(cache_dir, f"{hash_to_int32(text)}.wav")
            if os.path.exists(path):
                return path
        if not (self.synthesize and tts_name):
            return None
        key = (tts_name, meta["voice"])
        if key not in self.engines:
            from tts_utils import TTS_MODELS_REGISTER
            eng = TTS_MODELS_REGISTER[tts_name]()
            eng.update_voice(meta["voice"])
            self.engines[key] = eng
        return self.engines[key]([text])[0]


def load_detector_eval(path, real_set):
    """Clean F1 per (detector, tts, voice) from scripts/evaluate_detectors.py."""
    with open(path) as f:
        rows = json.load(f)
    table = {}
    for r in rows:
        if r["real_set"] == real_set:
            table[(r["detector"].lower(), r["tts"], r["voice"])] = (r["spoof_f1"], r["bonafide_f1"])
    if not table:
        raise SystemExit(f"No rows for real set '{real_set}' in {path}")
    return table


def apply_detector_eval(rows, table):
    missing = set()
    for row in rows:
        key = ((row["detector"] or "").lower(), row["tts"], row["voice"])
        if key in table:
            row["spoof_f1"], row["bonafide_f1"] = table[key]
        else:
            row["spoof_f1"] = row["bonafide_f1"] = None
            missing.add(key)
    return missing


def build_rows(results, locator):
    rows, skipped = [], 0
    for path, d in results:
        meta = experiment_meta(path, d)
        for r in d["results"]:
            if r["original_score"] > 0.5:  # already classified real: never attacked
                skipped += 1
                continue
            row = dict(meta)
            row.update({
                "original_text": r["original_text"],
                "perturbed_text": r["perturbed_text"],
                "original_p_real": r["original_score"],
                "perturbed_p_real": r["perturbed_score"],
                "bonafide": int(r["perturbed_score"] > 0.5),
            })
            row["original_audio"] = locator(meta, r["original_text"])
            row["perturbed_audio"] = locator(meta, r["perturbed_text"])
            rows.append(row)
    return rows, skipped


def compute_features(rows, args, settings):
    from tqdm import tqdm
    from analysis import features as F

    skip = set(args.skip)
    ppl = F.CausalLMPerplexity(args.ppl_model) if "ppl" not in skip else None
    g2p = F.PhonemePerplexity(args.g2p_model) if "phoneme_ppl" not in skip else None
    sim = F.SentenceSimilarity(args.similarity) if "similarity" not in skip else None
    aes = None
    if "aesthetics" not in skip:
        try:
            aes = F.Aesthetics()
        except Exception as e:
            print(f"[analysis] Audiobox Aesthetics unavailable ({type(e).__name__}: {e}); "
                  "install with: python install.py --extras ...,aesthetics", file=sys.stderr)
    settings.update({
        "ppl_model": ppl.name if ppl else "skipped",
        "g2p_model": g2p.name if g2p else "skipped",
        "similarity_model": sim.name if sim else "skipped",
        "aesthetics_model": aes.name if aes else "skipped",
        "tree_depth_parser": F.SPACY_MODEL + " (dependency tree)" if "tree_depth" not in skip else "skipped",
        "mel": F.MEL,
    })

    aes_cache = {}
    for row in tqdm(rows, desc="features"):
        o, p = row["original_text"], row["perturbed_text"]
        row["perturbed_pct"] = F.perturbed_percentage(o, p)
        if "readability" not in skip:
            row["d_readability"] = F.dale_chall(p) - F.dale_chall(o)
        if "tree_depth" not in skip:
            row["d_tree_depth"] = F.tree_depth(p) - F.tree_depth(o)
        if ppl:
            row["d_ppl"] = ppl(p) - ppl(o)
        if sim:
            row["semantic_similarity"] = sim(o, p)
        if g2p:
            row["d_phoneme_ppl"] = g2p(p) - g2p(o)
        ao, ap = row["original_audio"], row["perturbed_audio"]
        if ao and ap:
            if "duration" not in skip:
                row["d_duration"] = F.duration(ap) - F.duration(ao)
            if "dtw" not in skip:
                row["dtw_distance"] = 0.0 if ao == ap else F.dtw_distance(ao, ap)
            if aes:
                todo = [x for x in (ao, ap) if x not in aes_cache]
                if todo:
                    aes_cache.update(zip(todo, aes(todo)))
                for ax in F.AESTHETIC_AXES:
                    row[f"d_{ax}"] = aes_cache[ap][ax] - aes_cache[ao][ax]
    return rows


def write_report(out, settings, df, skipped, dropped, vif, reg, reg_info, apx, apx_info):
    from analysis.modeling import LABELS
    lines = ["# Linguistic sensitivity: feature analysis (paper Sec. 6)", "",
             f"- Results files: {settings['n_files']} ({df['experiment'].nunique()} experiments, "
             f"detectors: {', '.join(sorted(df['detector'].dropna().unique()))})",
             f"- Observations: {len(df)} attacked transcripts ({int(df['bonafide'].sum())} classified bona fide "
             f"after the attack); {skipped} skipped (already classified real before the attack)",
             "- Target: detector classifies the adversarial audio as bona fide (P(real) > 0.5)",
             "- Features standardized (z-scores) before the regression; Semantic Similarity excluded as in the paper",
             ""]
    lines += ["## Settings the paper does not specify", ""]
    lines += [f"- {k}: `{v}`" for k, v in settings.items() if k not in ("n_files",)]
    if dropped:
        lines += ["", "## Features left out", ""]
        lines += [f"- {LABELS.get(f, f)}: {why}" for f, why in dropped.items()]
    lines += ["", "## Variance inflation factors", "", vif.to_markdown(index=False, floatfmt=".2f"),
              "", f"## Logistic regression (Table 5): {reg_info.get('method')}", "",
              f"n = {reg_info['n']}, bona fide = {reg_info['positives']}"
              + (f", pseudo R² = {reg_info['pseudo_r2']:.3f}" if "pseudo_r2" in reg_info else ""), "",
              reg.to_markdown(index=False, floatfmt=".4f")]
    if reg_info.get("warnings"):
        lines += ["", "Warnings: " + "; ".join(reg_info["warnings"])]
    lines += ["", "## Detector approximators (Table 7)", ""]
    if apx.empty:
        lines += [f"Skipped: {apx_info.get('skipped')}"]
    else:
        lines += [f"{apx_info['folds']}-fold stratified cross-validation, n = {apx_info['n']}, "
                  f"bona fide = {apx_info['positives']}; precision / recall / F1 for the bona-fide class (%).", "",
                  apx.to_markdown(index=False, floatfmt=".2f")]
    if len(df) < 200:
        lines += ["", f"> Only {len(df)} observations: coefficients and scores are not reliable at this size. "
                      "The paper pools 108 experiments."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def main():
    _ensure_macos_openmp()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import platform_utils  # noqa: F401  (env setup before torch)
    from analysis import features as F
    from analysis import modeling as M

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", help="attack.py results JSON files or folders")
    ap.add_argument("--out", default="analysis_out", help="Output folder")
    ap.add_argument("--tts", default=None, help="TTS name for results files that don't record it (older runs)")
    ap.add_argument("--ppl-model", default=F.DEFAULT_PPL_MODEL,
                    help="Causal LM for perplexity (paper: Llama 3, e.g. meta-llama/Llama-3.2-1B; gated)")
    ap.add_argument("--g2p-model", default=F.DEFAULT_G2P_MODEL, help="CharsiuG2P checkpoint for phoneme perplexity")
    ap.add_argument("--similarity", choices=["sbert", "use"], default="sbert",
                    help="Encoder for Semantic Similarity (paper: USE)")
    ap.add_argument("--skip", default="", help="Comma-separated feature groups to skip: " + ",".join(FEATURE_GROUPS))
    ap.add_argument("--no-synthesize", action="store_true",
                    help="Don't re-synthesize audio missing from the TTS cache (rows without audio lose acoustic features)")
    ap.add_argument("--folds", type=int, default=5, help="Cross-validation folds for the approximators")
    ap.add_argument("--detector-eval", default=None,
                    help="detector_eval.json from scripts/evaluate_detectors.py: take Spoof / Bona-fide F1 "
                         "(MF2 / MF3) from this clean evaluation instead of the results files")
    ap.add_argument("--real-set", default="vctk", help="Real-speech set to use from --detector-eval")
    args = ap.parse_args()
    args.skip = [s.strip() for s in args.skip.split(",") if s.strip()]
    bad = [s for s in args.skip if s not in FEATURE_GROUPS]
    if bad:
        ap.error(f"unknown --skip groups {bad}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = load_results(args.results)
    if not results:
        ap.error("no attack.py results files found")
    t0 = time.time()
    rows, skipped = build_rows(results, AudioLocator(args.tts, synthesize=not args.no_synthesize))
    if not rows:
        ap.error("no attacked transcripts in these results")
    settings = {"n_files": len(results)}
    if args.detector_eval:
        missing = apply_detector_eval(rows, load_detector_eval(args.detector_eval, args.real_set))
        settings["detector_f1_source"] = f"{args.detector_eval} (real set: {args.real_set})"
        if missing:
            print(f"[analysis] no clean evaluation for {sorted(missing)}; their F1 features are left empty",
                  file=sys.stderr)
    else:
        settings["detector_f1_source"] = "results files (calibration real-speech check)"
    rows = compute_features(rows, args, settings)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.drop(columns=["original_audio", "perturbed_audio"]).to_csv(out / "features.csv", index=False)

    feats, dropped = M.usable_features(df, [f for f, _ in M.REGRESSION_FEATURES])
    if not feats:
        ap.error(f"no usable features: {dropped}")
    feats, redundant = M.drop_redundant(df, feats)
    dropped.update({f: f"redundant with other features (VIF {v:.3g})" for f, v in redundant.items()})
    vif = M.vif_table(df, feats + (["semantic_similarity"] if "semantic_similarity" in df else []))
    if df["bonafide"].nunique() < 2:
        reg, reg_info = pd.DataFrame(), {"n": len(df), "positives": int(df["bonafide"].sum()),
                                         "method": "skipped (only one outcome class)"}
    else:
        reg, reg_info = M.logistic_regression(df, feats)
    apx, apx_info = M.approximators(df, feats, folds=args.folds)
    vif.to_csv(out / "vif.csv", index=False)
    reg.to_csv(out / "regression.csv", index=False)
    apx.to_csv(out / "approximators.csv", index=False)
    write_report(out, settings, df, skipped, dropped, vif, reg, reg_info, apx, apx_info)
    print((out / "report.md").read_text())
    print(f"[analysis] wrote {out}/ in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
