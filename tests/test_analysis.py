"""Sec. 6 analysis: features, regression / approximators, and the CLI end to end."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("statsmodels")
pytest.importorskip("sklearn")
sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

from analysis import features as F  # noqa: E402
from analysis import modeling as M  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def test_perturbed_percentage():
    assert F.perturbed_percentage("a b c d", "a b c d") == 0
    assert F.perturbed_percentage("The whole process is bad.", "The entirely process is bad.") == pytest.approx(0.2)
    assert F.perturbed_percentage("I have resigned", "me has resigned") == pytest.approx(2 / 3)


@pytest.mark.timeout(60) if hasattr(pytest.mark, "timeout") else (lambda f: f)
def test_tree_depth_terminates():
    pytest.importorskip("spacy")
    try:
        d = F.tree_depth("I think that he said that she knew that it rained.")
    except OSError:
        pytest.skip("spaCy model not available")
    assert 3 <= d <= 10


def _tone(path, freq, secs=1.0, sr=16000):
    t = np.arange(int(secs * sr)) / sr
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32), sr)
    return str(path)


def test_dtw_and_duration(tmp_path):
    a = _tone(tmp_path / "a.wav", 220)
    b = _tone(tmp_path / "b.wav", 880, secs=1.5)
    assert F.dtw_distance(a, a) == pytest.approx(0, abs=1e-6)
    assert F.dtw_distance(a, b) > 1
    assert F.duration(b) - F.duration(a) == pytest.approx(0.5, abs=1e-3)


def _synthetic_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(size=n) for f, _ in M.REGRESSION_FEATURES})
    logit = 2.0 * df["perturbed_pct"] - 1.5 * df["audio_encoder_similarity"]
    df["bonafide"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["spoof_f1"] = 0.9  # constant -> must be dropped
    return df


def test_regression_recovers_signs():
    df = _synthetic_df()
    feats, dropped = M.usable_features(df, [f for f, _ in M.REGRESSION_FEATURES])
    assert dropped == {"spoof_f1": "constant"}
    table, info = M.logistic_regression(df, feats)
    coef = dict(zip(table["feature"], table["coef"]))
    assert coef["Perturbed Percentage"] > 1 and coef["Audio Encoder Similarity"] < -1
    assert info["method"] == "MLE"


def test_approximators_run():
    df = _synthetic_df()
    feats, _ = M.usable_features(df, [f for f, _ in M.REGRESSION_FEATURES])
    table, info = M.approximators(df, feats, folds=3)
    assert info["folds"] == 3
    ok = table[table["f1"].notna()]
    assert {"Logistic Regression", "Random Forest", "SVM (poly kernel)", "AdaBoost"} <= set(ok["model"])
    assert (ok.loc[ok["model"] == "Logistic Regression", "f1"] > 60).all()


def test_cli_end_to_end(tmp_path):
    """Fake results file + cached audio; heavy model features skipped."""
    from utils import hash_to_int32
    cache = tmp_path / "cache"
    cache.mkdir()
    rng = np.random.default_rng(1)
    results = []
    for i in range(30):
        o, p = f"original sentence number {i} is here.", f"original phrase number {i} is here."
        succ = i % 2 == 0
        _tone(cache / f"{hash_to_int32(o)}.wav", 200 + i)
        _tone(cache / f"{hash_to_int32(p)}.wav", 300 + 10 * i if succ else 201 + i, secs=1.0 + 0.02 * i)
        results.append({"original_text": o, "original_score": 0.01, "perturbed_text": p,
                        "perturbed_score": 0.8 if succ else 0.2})
    results.append({"original_text": "skipped", "original_score": 0.9, "perturbed_text": "skipped",
                    "perturbed_score": 0.9})
    rf = tmp_path / "res.json"
    rf.write_text(json.dumps({"attacker": "pwws", "detector": "rawnet2", "tts": "KokoroTTS", "tts_voice": "v",
                              "tts_cache_dir": str(cache), "audio_encoder_similarity": 0.9,
                              "calibration": {"detector_eval": {"spoof": {"f1": 0.9}, "bonafide": {"f1": 0.5}}},
                              "results": results}))
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    r = subprocess.run([sys.executable, "-m", "analysis.run", str(rf), "--out", str(out), "--no-synthesize",
                        "--skip", "ppl,phoneme_ppl,similarity,aesthetics,tree_depth", "--folds", "3"],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    feats = pd.read_csv(out / "features.csv")
    assert len(feats) == 30 and feats["bonafide"].sum() == 15  # skipped row excluded
    assert {"perturbed_pct", "d_readability", "dtw_distance", "d_duration"} <= set(feats.columns)
    report = (out / "report.md").read_text()
    assert "Logistic regression" in report and "1 skipped" in report
    assert "Audio Encoder Similarity: constant" in report  # single experiment


def test_redundant_per_experiment_features_dropped():
    df = _synthetic_df()
    # two "experiments": AES and spoof F1 both just encode the group -> collinear
    group = (np.arange(len(df)) % 2).astype(float)
    df["audio_encoder_similarity"] = 0.9 + 0.05 * group
    df["spoof_f1"] = 0.8 + 0.1 * group
    feats, _ = M.usable_features(df, [f for f, _ in M.REGRESSION_FEATURES])
    kept, dropped = M.drop_redundant(df, feats)
    assert len(dropped) == 1 and set(dropped) <= {"audio_encoder_similarity", "spoof_f1"}
    assert M.logistic_regression(df, kept)[1]["method"] == "MLE"


def test_detector_eval_override(tmp_path):
    from analysis.run import apply_detector_eval, load_detector_eval
    p = tmp_path / "eval.json"
    p.write_text(json.dumps([
        {"detector": "RAWNET2", "tts": "KokoroTTS", "voice": "af_heart", "real_set": "vctk",
         "spoof_f1": 0.8, "bonafide_f1": 0.86},
        {"detector": "RAWNET2", "tts": "KokoroTTS", "voice": "af_heart", "real_set": "librispeech",
         "spoof_f1": 0.5, "bonafide_f1": 0.37}]))
    rows = [{"detector": "rawnet2", "tts": "KokoroTTS", "voice": "af_heart", "spoof_f1": 0.9, "bonafide_f1": 0.0},
            {"detector": "clad", "tts": "KokoroTTS", "voice": "af_heart", "spoof_f1": 0.9, "bonafide_f1": 0.0}]
    missing = apply_detector_eval(rows, load_detector_eval(p, "vctk"))
    assert (rows[0]["spoof_f1"], rows[0]["bonafide_f1"]) == (0.8, 0.86)
    assert rows[1]["bonafide_f1"] is None and missing == {("clad", "KokoroTTS", "af_heart")}
