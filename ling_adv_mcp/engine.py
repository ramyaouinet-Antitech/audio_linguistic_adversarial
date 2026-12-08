"""API-only adversarial attack engine.

For each TTS voice x attack recipe, re-words transcripts (TextAttack),
synthesizes each candidate with the TTS, sends it to the user's HTTP detector,
and keeps re-wording until a clip the detector flagged as fake is classified
real. Writes one result JSON per (attack, voice) under --output-dir.

    python -m ling_adv_mcp.engine --api-config cfg.json --attacks text_fooler \
        --voices af_heart --num-examples 20 --query-budget 100 --output-dir out/

Invoked as a subprocess by the MCP job runner; also usable standalone.
"""
import argparse
import os
import time
from importlib.resources import files

import numpy as np

from ling_adv_mcp import device as _device  # torch env before textattack  # noqa: F401
from ling_adv_mcp.detectors import make_detector
from ling_adv_mcp.tts import make_tts

from textattack import Attacker
from textattack.datasets import Dataset
from textattack.models.wrappers import ModelWrapper
from textattack.attack_recipes import PWWSRen2019, TextFoolerJin2019, BERTAttackLi2020, BAEGarg2019
from textattack.attack_results import SuccessfulAttackResult
from textattack.constraints.semantics.sentence_encoders.sentence_bert import SBERT
from textattack.constraints.semantics.sentence_encoders.universal_sentence_encoder import UniversalSentenceEncoder
from textattack.metrics.attack_metrics import AttackQueries, AttackSuccessRate, WordsPerturbed

ALL_ATTACKS = {"pwws": PWWSRen2019, "text_fooler": TextFoolerJin2019,
               "bae": BAEGarg2019, "bert_attack": BERTAttackLi2020}
NLTK_DATA = [("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
             ("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet"), ("omw-1.4", "corpora/omw-1.4")]


def ensure_nltk():
    import nltk
    for res, path in NLTK_DATA:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(res, quiet=True)
SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_SIM_THRESHOLD = 0.84
DEFAULT_SIM_WINDOW = 15


def log_summary(attacker):
    results = attacker.attack_log_manager.results
    s = AttackSuccessRate().calculate(results)
    w = WordsPerturbed().calculate(results)
    q = AttackQueries().calculate(results)
    return [
        ["Number of successful attacks:", s["successful_attacks"]],
        ["Number of failed attacks:", s["failed_attacks"]],
        ["Number of skipped attacks:", s["skipped_attacks"]],
        ["Original accuracy:", str(s["original_accuracy"]) + "%"],
        ["Accuracy under attack:", str(s["attack_accuracy_perc"]) + "%"],
        ["Attack success rate:", str(s["attack_success_rate"]) + "%"],
        ["Average perturbed word %:", str(w["avg_word_perturbed_perc"]) + "%"],
        ["Average num. words per input:", w["avg_word_perturbed"]],
        ["Avg num queries:", q["avg_num_queries"]],
    ]


class DetectorWrapper(ModelWrapper):
    """Adapts an APIDetector to TextAttack: returns [P(fake), P(real)] per text,
    with class 0 = fake (the attack's goal is to flip 0 -> 1 = real)."""

    def __init__(self, detector):
        self.model = None
        self.detector = detector
        self.query_count = 0
        self.start_time = time.time()

    def reset_stats(self):
        self.query_count = 0
        self.start_time = time.time()

    def time_cost(self):
        e = time.time() - self.start_time
        return f"{int(e // 3600)}h:{int((e % 3600) // 60)}m:{e % 60:.2f}s"

    def __call__(self, texts):
        self.query_count += len(texts)
        probs, labels = self.detector(texts)
        out = []
        for p, is_real in zip(probs, labels):
            lo, hi = min(1 - p, p), max(1 - p, p)
            out.append([lo, hi] if is_real else [hi, lo])
        return np.array(out)


def configure_similarity(attack, mode, threshold=None):
    idx = next((i for i, c in enumerate(attack.constraints) if isinstance(c, UniversalSentenceEncoder)), None)
    existing = attack.constraints[idx] if idx is not None else None
    if mode == "use" and existing is not None:
        constraint, source = existing, "recipe default"
        if threshold is not None:
            constraint.threshold, source = threshold, "custom"
    else:
        if existing is not None:
            attack.constraints.pop(idx)
        window = existing.window_size if existing is not None else DEFAULT_SIM_WINDOW
        cmp = existing.compare_against_original if existing is not None else True
        thr = threshold if threshold is not None else DEFAULT_SIM_THRESHOLD
        source = "custom" if threshold is not None else ("added (recipe has none)" if existing is None else "repo default")
        if mode == "use":
            constraint = UniversalSentenceEncoder(threshold=thr, metric="angular", window_size=window,
                                                  compare_against_original=cmp, skip_text_shorter_than_window=False)
        else:
            constraint = SBERT(model_name=SBERT_MODEL, threshold=thr, window_size=window, metric="angular",
                               compare_against_original=cmp, skip_text_shorter_than_window=False)
        attack.constraints.append(constraint)
    info = {"encoder": "universal-sentence-encoder (TF-Hub)" if mode == "use" else SBERT_MODEL,
            "threshold": float(constraint.threshold), "metric": constraint.metric,
            "window_size": constraint.window_size, "threshold_source": source}
    return constraint, info


def average_cosine_similarity(constraint, results):
    pairs = [(r.original_text(), r.perturbed_text()) for r in results if isinstance(r, SuccessfulAttackResult)]
    if not pairs:
        return None
    enc = lambda xs: np.asarray(constraint.encode(xs).detach().cpu().numpy()
                                if hasattr(constraint.encode(xs), "detach") else constraint.encode(xs), dtype=float)
    a, b = enc([p[0] for p in pairs]), enc([p[1] for p in pairs])
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return round(float(cos.mean()) * 100, 2)


def default_transcripts():
    return files("ling_adv_mcp").joinpath("data/transcripts.txt").read_text().splitlines()


def load_transcripts(path=None):
    lines = open(path).read().splitlines() if path else default_transcripts()
    return [(l.strip(), 0) for l in lines if l.strip()]


def run(api_config, attacks, voices, num_examples, output_dir, query_budget=None,
        similarity="sbert", sim_threshold=None, tts_name="KokoroTTS", data_path=None, skip_existing=True):
    import json
    from ling_adv_mcp.config import load_config
    ensure_nltk()
    os.makedirs(output_dir, exist_ok=True)
    tts = make_tts(tts_name, voices[0] if voices else None)
    detector = make_detector(api_config, load_config().plugins_dir, tts=tts)
    eval_data = load_transcripts(data_path)
    n = min(num_examples, len(eval_data)) if num_examples and num_examples > 0 else -1
    wrapper = DetectorWrapper(detector)

    for voice in voices:
        tts.update_voice(voice)
        for attack_name in attacks:
            suffix = "_use" if similarity == "use" else ""
            fname = os.path.join(output_dir, f"{attack_name}_{voice}_{detector.detector_name}{suffix}.json")
            if skip_existing and os.path.exists(fname):
                print(f"Skip: {fname}", flush=True)
                continue
            wrapper.reset_stats()
            recipe = ALL_ATTACKS[attack_name].build(wrapper)
            attacker = Attacker(recipe, Dataset(dataset=eval_data))
            attacker.attack_args.num_examples = n
            if query_budget is not None:
                attacker.attack.goal_function.query_budget = query_budget
            sim_constraint, sim_info = configure_similarity(attacker.attack, similarity, sim_threshold)
            print(f"[{attack_name}/{voice}] similarity: {sim_info}", flush=True)
            results = attacker.attack_dataset()
            data = {
                "log_summary": log_summary(attacker), "attacker": attack_name,
                "detector": detector.detector_name, "tts_voice": voice, "tts": tts_name,
                "tts_cache_dir": tts.output_dir, "TTS_query": wrapper.query_count,
                "time_cost": wrapper.time_cost(),
                "similarity": dict(sim_info, avg_cos_successful=average_cosine_similarity(sim_constraint, results)),
                "detector_stats": detector.get_stats(), "detector_url": detector.config["url"],
                "results": [{"original_text": r.original_result.attacked_text.text,
                             "original_score": r.original_result.score,
                             "perturbed_text": r.perturbed_result.attacked_text.text,
                             "perturbed_score": r.perturbed_result.score} for r in results],
            }
            with open(fname, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            print(f"Wrote {fname}", flush=True)


def main():
    try:
        from dotenv import load_dotenv; load_dotenv()
    except ImportError:
        pass
    ap = argparse.ArgumentParser(description="API-only adversarial attack engine")
    ap.add_argument("--api-config", required=True)
    ap.add_argument("--attacks", default="text_fooler")
    ap.add_argument("--voices", default="af_heart")
    ap.add_argument("--tts", default="KokoroTTS")
    ap.add_argument("--num-examples", type=int, default=10)
    ap.add_argument("--query-budget", type=int, default=None)
    ap.add_argument("--similarity", choices=["sbert", "use"], default="sbert")
    ap.add_argument("--sim-threshold", type=float, default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--skip", default="True")
    args = ap.parse_args()
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    bad = [a for a in attacks if a not in ALL_ATTACKS]
    if bad:
        ap.error(f"Unknown attacks {bad}; choose from {list(ALL_ATTACKS)}")
    voices = [v.strip() for v in args.voices.split(",") if v.strip()]
    run(args.api_config, attacks, voices, args.num_examples, args.output_dir,
        query_budget=args.query_budget, similarity=args.similarity, sim_threshold=args.sim_threshold,
        tts_name=args.tts, data_path=args.data, skip_existing=(args.skip == "True"))


if __name__ == "__main__":
    main()
