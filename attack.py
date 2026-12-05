import os
import gc
from platform_utils import get_device  # before torch
import json
import math
import time
import torch
import argparse
import numpy as np
from evaluate import load
from utils import load_dataset, get_attack_log_summary
from asv_utils import (ASV_MODELS_REGISTER, STTPipeline, LEGACY_AUDIO_OPTIONS, DEFAULT_AUDIO_OPTIONS,
                       DEFAULT_CALIBRATION)
from api_detector import APIDetector, load_api_config
from tts_utils import TTS_MODELS_REGISTER, TTSGenerator, CoquiTTS

from textattack import Attacker
from textattack.datasets import Dataset
from textattack.models.wrappers import ModelWrapper
from textattack.constraints.semantics.sentence_encoders.sentence_bert import SBERT
from textattack.attack_recipes import PWWSRen2019, TextFoolerJin2019, BERTAttackLi2020, BAEGarg2019
from textattack.constraints.semantics.sentence_encoders.universal_sentence_encoder import UniversalSentenceEncoder
from textattack.attack_results import SuccessfulAttackResult

SBERT_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
DEFAULT_SIM_THRESHOLD = 0.84
DEFAULT_SIM_WINDOW = 15


def configure_similarity(attack, mode, threshold=None):
    """Set the sentence-similarity constraint of a TextAttack recipe.

    use:   keep the recipe's own Universal Sentence Encoder constraint, i.e. the
           published recipe as used in the paper (TextFooler 0.8408, BAE 0.9363,
           BERT-Attack 0.2, all angular). PWWS has none in its recipe; it gets a
           USE constraint at `threshold` (default 0.84) so every attack is
           similarity-constrained, as in the paper's Algorithm 1.
    sbert: replace it with SBERT (all-MiniLM-L6-v2, no TensorFlow needed) at
           `threshold` (default 0.84) for every recipe.
    `threshold` overrides the recipe default in both modes.
    """
    idx = next((i for i, c in enumerate(attack.constraints) if isinstance(c, UniversalSentenceEncoder)), None)
    existing = attack.constraints[idx] if idx is not None else None

    if mode == "use" and existing is not None:
        constraint = existing
        source = "recipe default"
        if threshold is not None:
            constraint.threshold = threshold
            source = "custom"
    else:
        if existing is not None:
            attack.constraints.pop(idx)
        window_size = existing.window_size if existing is not None else DEFAULT_SIM_WINDOW
        compare_against_original = existing.compare_against_original if existing is not None else True
        thr = threshold if threshold is not None else DEFAULT_SIM_THRESHOLD
        source = "custom" if threshold is not None else ("added (recipe has none)" if existing is None else "repo default")
        if mode == "use":
            constraint = UniversalSentenceEncoder(threshold=thr, metric="angular", window_size=window_size,
                                                  compare_against_original=compare_against_original,
                                                  skip_text_shorter_than_window=False)
        else:
            constraint = SBERT(model_name=SBERT_MODEL, threshold=thr, window_size=window_size, metric='angular',
                               compare_against_original=compare_against_original,
                               skip_text_shorter_than_window=False)
        attack.constraints.append(constraint)

    info = {
        "encoder": "universal-sentence-encoder (TF-Hub)" if mode == "use" else SBERT_MODEL,
        "threshold": float(constraint.threshold),
        "metric": constraint.metric,
        "window_size": constraint.window_size,
        "threshold_source": source,
    }
    return constraint, info


def _to_numpy(emb):
    if hasattr(emb, "detach"):
        emb = emb.detach().cpu().numpy()
    return np.asarray(emb, dtype=np.float64)


def average_cosine_similarity(constraint, results):
    """Paper's COS metric: mean cosine similarity (0-100) between original and
    perturbed transcripts of successful attacks, using the attack's encoder."""
    pairs = [(r.original_text(), r.perturbed_text()) for r in results if isinstance(r, SuccessfulAttackResult)]
    if not pairs:
        return None
    a = _to_numpy(constraint.encode([p[0] for p in pairs]))
    b = _to_numpy(constraint.encode([p[1] for p in pairs]))
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return round(float(cos.mean()) * 100, 2)


def disable_tensorflow_gpu():
    """Keep TensorFlow (USE) on CPU so it doesn't grab GPU memory from PyTorch."""
    try:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
    except ImportError:
        raise SystemExit("--similarity use needs TensorFlow: python install.py --extras attack,kokoro,use")
    except RuntimeError:
        pass  # already initialised



class DeepfakeDetectorPipelineWrapper(ModelWrapper):
    """Transformers sentiment analysis pipeline returns a list of responses,
    like
        [{'label': 'POSITIVE', 'score': 0.7817379832267761}]
    We need to convert that to a format TextAttack understands, like
        [[0.218262017, 0.7817379832267761]
    """

    def __init__(self, detector, device,
                 batch_size = 4):
           
        self.model = None
        self.detector = detector
        self.device = device
        self.batch_size = batch_size
        self.tts_cnt = 0

        self.start_time  = time.time()
        self.WER = load("wer")
        self.rest_cnt = 0
        # self.stt_pipeline = STTPipeline()

    def compute_wer(self, texts):
        transcripts = []
        batch_size = 4
        step = math.ceil(len(texts)/ batch_size)
        try:
            for idx in range(step):
                _texts = texts[idx * batch_size:(idx+1) * batch_size]
                audio_files = self.detector.tts(_texts)
                results = self.stt_pipeline(audio_files)
                transcripts += results

            wer = self.WER.compute(predictions=transcripts, references=texts)
            wer = f"{100 * wer:.2f}%"
        except:
            wer = "N/A"
        return wer
        
    def reset_stats(self):
        self.start_time  = time.time()
        self.tts_cnt = 0

    def get_time_cost(self):
        end_time = time.time()  # Record the end time

        # Calculate the time difference
        elapsed_time = end_time - self.start_time

        # Convert the elapsed time to hours, minutes, and seconds
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        seconds = elapsed_time % 60

        r = f"{hours}h:{minutes}m:{seconds:.2f}s"

        return r

    def __call__(self, text_inputs):
        self.tts_cnt += len(text_inputs)
        probs, labels = self.detector(text_inputs)
        
        outputs = []
        for prob, label in zip(probs, labels):
            if label == True: # Detected as real
                outputs.append([min(1-prob, prob), max(1-prob, prob)])
            else: # Detected as fake
                outputs.append([max(1-prob, prob), min(1-prob, prob)])
        
        return np.array(outputs)

def save_experiment_results(model_wrapper, attacker, attacker_name, detector, file_name,
                            similarity_info=None, sim_constraint=None, analysis_info=None):
    results = attacker.attack_log_manager.results
    log_summary = get_attack_log_summary(attacker)

    items = []
    original_texts = []
    perturbed_texts = []
    eer_threshold = detector.eer_threshold

    for result in results:
        original_score = result.original_result.score
        perturbed_score = result.perturbed_result.score

        if ((original_score > eer_threshold) is False) and ((perturbed_score > eer_threshold) is True):
            original_texts.append(result.original_text())
            perturbed_texts.append(result.perturbed_text())

        items.append({
            "original_text": result.original_text(),
            "original_score": result.original_result.score,
            "perturbed_text": result.perturbed_text(),
            "perturbed_score": result.perturbed_result.score,
        })

    time_cost = model_wrapper.get_time_cost()

    # perturbed_wer = model_wrapper.compute_wer(perturbed_texts)
    # original_wer = model_wrapper.compute_wer(original_texts)

    data = {
        "log_summary": log_summary,
        "attacker": attacker_name,
        "detector": detector.detector_name,
        "tts_voice": detector.tts.voice,
        "TTS_query": model_wrapper.tts_cnt,
        "time_cost": time_cost,
        "original_wer": None,
        "perturbed_wer": None,
        "results": items,
    }
    if similarity_info is not None:
        data["similarity"] = dict(similarity_info)
        data["similarity"]["avg_cos_successful"] = (
            average_cosine_similarity(sim_constraint, results) if sim_constraint is not None else None)
    if hasattr(detector, "audio_pipeline_info"):
        data["audio_pipeline"] = detector.audio_pipeline_info()
    if getattr(detector, "calibration_report", None) is not None:
        data["calibration"] = detector.calibration_report
    data["tts"] = type(detector.tts).__name__
    data["tts_cache_dir"] = str(detector.tts.output_dir)
    if analysis_info:
        data.update(analysis_info)
    if hasattr(detector, "get_stats"):
        data["detector_stats"] = detector.get_stats()
        data["detector_url"] = detector.config["url"]

    with open(file_name, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)

    return


def format_data(data):
    _data = [(d['text'], 0) for d in data]
    return _data

ALL_ATTACKS = {
    "pwws": PWWSRen2019,
    "text_fooler": TextFoolerJin2019,
    "bae": BAEGarg2019,
    "bert_attack": BERTAttackLi2020,
}
attacker_map = dict(ALL_ATTACKS)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Attack script example')
    parser.add_argument('-d', '--detector', type=str, default = "AASIST2", help='Choose Detector')
    parser.add_argument('-t', '--tts', type=str, default = "KokoroTTS", help='Choose TTS')
    parser.add_argument('-s', '--skip', type=str, default = "True", help='Skip exists attack results')
    # Target any HTTP detector: -d API --api-config <json> [--api-url <url>]
    parser.add_argument('--api-config', type=str, default=None, help='JSON config for -d API (see configs/api_detector.example.json)')
    parser.add_argument('--api-url', type=str, default=None, help='Detector API URL for -d API (overrides the config url)')
    parser.add_argument('--attacks', type=str, default=None,
                        help='Comma-separated attacks to run: ' + ','.join(ALL_ATTACKS) + ' (default: all; text_fooler only for commercial/API detectors)')
    parser.add_argument('--num-examples', type=int, default=-1, help='Number of texts to attack (-1 = all)')
    parser.add_argument('--query-budget', type=int, default=None, help='Max detector queries per example')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Where to write results (default: experiment_results/ or commercial_results/)')
    parser.add_argument('--data', type=str, default=None, help='Text file with one transcript per line to attack (overrides default data)')
    parser.add_argument('--voices', type=str, default=None, help='Comma-separated TTS voice profiles (default: depends on TTS/detector)')
    # Audio fed to local detectors (AASIST2 / RawNet2 / CLAD)
    parser.add_argument('--window-mode', choices=['full', 'first'], default='full',
                        help='full: score the whole clip in ~4 s windows (default); first: only the first window')
    parser.add_argument('--window-agg', choices=['mean', 'min'], default='mean',
                        help='Combine window scores by mean P(real) (default) or min P(real) (most suspicious window)')
    parser.add_argument('--similarity', choices=['sbert', 'use'], default='sbert',
                        help='Sentence-similarity check: sbert (default, no TensorFlow) or use '
                             '(Universal Sentence Encoder with each recipe\'s own threshold, as in the paper)')
    parser.add_argument('--sim-threshold', type=float, default=None,
                        help='Override the similarity threshold (default: recipe value for use, 0.84 for sbert)')
    # Batch-norm calibration of local detectors (per voice)
    parser.add_argument('--calib-target', type=float, default=DEFAULT_CALIBRATION["target_accuracy"],
                        help='Calibrate until held-out detection accuracy reaches this (default 0.9, as in the paper). '
                             '0 = original fixed-size calibration')
    parser.add_argument('--calib-step', type=int, default=DEFAULT_CALIBRATION["step"],
                        help='Sentences added per extra calibration round (default 40)')
    parser.add_argument('--calib-max', type=int, default=DEFAULT_CALIBRATION["max_sentences"],
                        help='Maximum calibration sentences (default 400)')
    parser.add_argument('--calib-patience', type=int, default=DEFAULT_CALIBRATION["patience"],
                        help='Stop after this many rounds without improvement (default 3); the best round is kept')
    parser.add_argument('--calib-val', type=int, default=DEFAULT_CALIBRATION["val_size"],
                        help='Held-out sentences used to measure detection accuracy (default 50)')
    parser.add_argument('--calib-bonafide', type=str, default='auto',
                        help='Real speech scored after calibration (detector F1 / AUC / EER; catches a detector '
                             'that calls everything fake): a set fetched with real_speech.py (vctk, librispeech, '
                             'voicewukong), a folder, "auto" (vctk if fetched, default) or "none"')
    parser.add_argument('--legacy-audio', action='store_true',
                        help='Reproduce the original paper pipeline: no resampling to 16 kHz, first window only')
    args = parser.parse_args()

    do_skip = args.skip == "True"
    if args.similarity == "use":
        disable_tensorflow_gpu()
    detector_name = args.detector
    detector_cls = ASV_MODELS_REGISTER[detector_name]
    tts_name = args.tts
    tts_cls = TTS_MODELS_REGISTER[tts_name]
    tts = tts_cls()
    
    voicewukong_data = load_dataset()
    eval_data = [d for d in voicewukong_data if len(d['text'].split()) >= 10]
    calibration_data = [d['text'] for d in voicewukong_data if len(d['text'].split()) < 10]
    eval_data = format_data(eval_data)

    device = get_device()
    print(f"Using device: {device}")
    if detector_cls is APIDetector:
        api_config = load_api_config(args.api_config, args.api_url)
        detector = APIDetector(tts = tts, config = api_config)
    else:
        if args.legacy_audio:
            audio_options = dict(LEGACY_AUDIO_OPTIONS)
        else:
            audio_options = dict(DEFAULT_AUDIO_OPTIONS, window_mode = args.window_mode, window_agg = args.window_agg)
        import real_speech
        bonafide, spec = None, args.calib_bonafide
        if spec == 'auto':
            spec = 'vctk' if 'vctk' in real_speech.available() else 'none'
            if spec == 'none':
                print("[info] No real-speech set fetched; detector F1 on real speech won't be measured. "
                      "Run: python real_speech.py vctk")
        if spec and spec != 'none':
            try:
                bonafide = real_speech.resolve(spec)
            except FileNotFoundError as e:
                parser.error(str(e))
            if not bonafide:
                parser.error(f"No audio files in real-speech set {spec}")
            print(f"Real-speech check: {spec} ({len(bonafide)} clips)")
        calibration_options = {"target_accuracy": args.calib_target, "step": args.calib_step,
                               "max_sentences": args.calib_max, "val_size": args.calib_val,
                               "patience": args.calib_patience,
                               "bonafide_paths": bonafide}
        detector = detector_cls(tts = tts, calibration_data = calibration_data, audio_options = audio_options,
                                calibration_options = calibration_options)
        print("Detector audio pipeline:", detector.audio_pipeline_info())

    is_commercial_result = False
    if tts.is_commercial or detector.is_commercial:
        is_commercial_result = True
        attacker_map = {
            "text_fooler": TextFoolerJin2019
        }
        with open("data/commercial_data.txt") as f:
            eval_data = f.readlines()
            eval_data = [(line.strip(), 0) for line in eval_data if line.strip() != ""]

    if args.data:
        with open(args.data) as f:
            eval_data = [(line.strip(), 0) for line in f if line.strip() != ""]
    if args.attacks:
        selected = [a.strip() for a in args.attacks.split(",") if a.strip()]
        unknown = [a for a in selected if a not in ALL_ATTACKS]
        if unknown:
            parser.error(f"Unknown attack(s): {unknown}. Choose from {list(ALL_ATTACKS)}")
        attacker_map = {a: ALL_ATTACKS[a] for a in selected}

    if is_commercial_result is False:
        output_dir = f'experiment_results/'
    else:
        output_dir = f'commercial_results/'
    if args.output_dir:
        output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    model_wrapper = DeepfakeDetectorPipelineWrapper(detector = detector, 
                                                device = device)

    voice_profiles = tts.get_voice_profiles()

    if is_commercial_result: # one only
        voice_profiles = voice_profiles[:1]
    if args.voices:
        voice_profiles = [v.strip() for v in args.voices.split(",") if v.strip()]

    # The detector was calibrated for the TTS's current voice when it was built;
    # only reload + recalibrate when switching to a different voice.
    calibrated_voice = detector.tts.voice
    aes_by_voice = {}
    for voice_profile in voice_profiles:
        if voice_profile != calibrated_voice:
            detector.update_voice(voice_profile)
            detector.reload()
            calibrated_voice = voice_profile

        for attacker_name, AttackerMethod in attacker_map.items():
            suffix = "_legacy" if args.legacy_audio and not detector.is_commercial else ""
            suffix += "_use" if args.similarity == "use" else ""
            file_name = os.path.join(output_dir, f"{attacker_name}_{voice_profile}_{detector.detector_name}{suffix}.json")
            if os.path.exists(file_name) and do_skip: # Skip
                print("Skip:", file_name)
                continue

            model_wrapper.reset_stats()

            recipe = AttackerMethod.build(model_wrapper)

            dataset = Dataset(
                dataset=eval_data
            )

            attacker = Attacker(recipe, dataset)
            attacker.attack_args.num_examples = min(args.num_examples, len(eval_data)) if args.num_examples > 0 else -1
            if args.query_budget is not None:
                attacker.attack.goal_function.query_budget = args.query_budget

            sim_constraint, similarity_info = configure_similarity(attacker.attack, args.similarity, args.sim_threshold)
            print(f"[{attacker_name}] similarity constraint: {similarity_info}")

            results = attacker.attack_dataset()

            # Per-experiment feature for the Sec. 6 analysis (MF1): how tightly this
            # voice's original clips cluster in the detector's embedding space.
            if voice_profile not in aes_by_voice and hasattr(detector, "audio_encoder_similarity"):
                n = attacker.attack_args.num_examples
                originals = [t for t, _ in (eval_data if n == -1 else eval_data[:n])]
                aes_by_voice[voice_profile] = detector.audio_encoder_similarity(detector.tts(originals))
            analysis_info = {"audio_encoder_similarity": aes_by_voice.get(voice_profile)}

            save_experiment_results(model_wrapper, attacker, attacker_name = attacker_name, detector = detector,
                                    file_name = file_name, similarity_info = similarity_info,
                                    sim_constraint = sim_constraint, analysis_info = analysis_info)