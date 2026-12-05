import os
import gc
from platform_utils import get_device, free_memory, load_checkpoint  # before torch
import math
import json
import yaml
import torch
import random
import librosa
import requests
import mimetypes
import numpy as np
from typing import Type, Dict
import soundfile as sf
# Detector model code (fairseq, transformers, ...) is imported lazily inside each
# loader so that API-only runs don't need the local model stack installed.

from utils import hash_to_int32
from tts_utils import TTSGenerator, KokoroTTS, CoquiTTS, F5TTSGenerator, OpenAITTS
from vars import aasist2_path, rawnet2_path, clad_path, detector_cache_dir, wav2net2_path, ensure_checkpoint
from api_detector import APIDetector

from dotenv import load_dotenv
load_dotenv()

import nltk


def _ensure_nltk(resource, path):
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)


# Needed by TextAttack's part-of-speech constraint.
_ensure_nltk('averaged_perceptron_tagger_eng', 'taggers/averaged_perceptron_tagger_eng')

# AASIST2, RawNet2 and CLAD were trained on ASVspoof audio: 16 kHz, with a
# fixed input length of 64,600 samples (~4.04 s).
DETECTOR_SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
WINDOW_MODES = ("full", "first")
WINDOW_AGGREGATIONS = ("mean", "min")
# Reproduces the original pipeline used for the paper: no resampling (the
# detector sees the TTS's native sample rate) and only the first window.
LEGACY_AUDIO_OPTIONS = {"sample_rate": None, "window_mode": "first", "window_agg": "mean"}
DEFAULT_AUDIO_OPTIONS = {"sample_rate": DETECTOR_SAMPLE_RATE, "window_mode": "full", "window_agg": "mean"}

# Batch-norm calibration (paper App. B.1): adapt the detector's BN statistics
# to the TTS on sentences that are never attacked, until detection accuracy on
# a held-out set of synthetic clips reaches `target_accuracy`.
#   target_accuracy: 0 disables the loop (original fixed-size calibration)
#   step:            sentences added per extra round
#   max_sentences:   upper bound on calibration sentences
#   val_size:        held-out sentences used to measure accuracy
#   patience:        stop after this many rounds without improvement (BN
#                    running stats are a moving average, so accuracy plateaus);
#                    the best round's BN statistics are restored at the end
#   bonafide_paths:  optional real-speech files; reported after calibration
#                    (not used for stopping) to catch a detector that has
#                    simply learned to call everything fake
DEFAULT_CALIBRATION = {"target_accuracy": 0.9, "step": 40, "max_sentences": 400,
                       "val_size": 50, "patience": 3, "bonafide_paths": None}
_BN_BUFFERS = ("running_mean", "running_var", "num_batches_tracked")


def pad(x, max_len=64600):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    # need to pad
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


def window_audio(x, win=WINDOW_SAMPLES, mode="full"):
    """Split 1-D audio into fixed-length detector inputs.

    full:  cover the whole clip with non-overlapping windows; the last window
           is aligned to the end of the clip so nothing is padded or dropped.
    first: legacy behaviour, only the first `win` samples are scored.
    Clips shorter than one window are tiled up to `win` (as in training).
    """
    if len(x) <= win or mode == "first":
        return [pad(x, win)]
    starts = list(range(0, len(x) - win + 1, win))
    if starts[-1] + win < len(x):
        starts.append(len(x) - win)
    return [x[s:s + win] for s in starts]

def set_random_seed(random_seed):
    torch.manual_seed(random_seed)
    random.seed(random_seed)
    np.random.seed(random_seed)
    os.environ['PYTHONHASHSEED'] = str(random_seed)
    cudnn_deterministic = True
    cudnn_benchmark = False

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.backends.cudnn.benchmark = cudnn_benchmark
    return

def detector_quality(spoof_p_real, bonafide_p_real, threshold=0.5):
    """Precision / recall / F1 for both classes from P(real) scores."""
    spoof_p_real, bonafide_p_real = np.asarray(spoof_p_real), np.asarray(bonafide_p_real)
    tp_b = int((bonafide_p_real > threshold).sum())   # bona fide called bona fide
    fn_b = len(bonafide_p_real) - tp_b
    tp_s = int((spoof_p_real <= threshold).sum())     # spoof called spoof
    fn_s = len(spoof_p_real) - tp_s

    def prf(tp, fn, fp):
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}

    out = {"spoof": prf(tp_s, fn_s, fn_b), "bonafide": prf(tp_b, fn_b, fn_s),
           "n_spoof": len(spoof_p_real), "n_bonafide": len(bonafide_p_real)}
    if len(spoof_p_real) and len(bonafide_p_real):
        out.update(separation_metrics(spoof_p_real, bonafide_p_real))
    return out


def separation_metrics(spoof_p_real, bonafide_p_real):
    """Threshold-free: AUC = P(a real clip scores higher than a fake one);
    EER = error rate where false acceptances equal false rejections."""
    s, b = np.asarray(spoof_p_real, dtype=float), np.asarray(bonafide_p_real, dtype=float)
    auc = float(((b[:, None] > s[None, :]).sum() + 0.5 * (b[:, None] == s[None, :]).sum()) / (len(b) * len(s)))
    thresholds = np.unique(np.concatenate([s, b, [-np.inf, np.inf]]))
    far = np.array([(s >= t).mean() for t in thresholds])   # fakes accepted as real
    frr = np.array([(b < t).mean() for t in thresholds])    # real rejected as fake
    i = int(np.argmin(np.abs(far - frr)))
    return {"auc": round(auc, 4), "eer": round(float((far[i] + frr[i]) / 2), 4)}


class DeepfakeDetector:
    # Max windows per forward pass (long clips produce several windows).
    max_windows_per_forward = 16

    def __init__(self, tts: TTSGenerator, batch_size = 4, audio_options = None, calibration_options = None):
        # Prepare detector
        self.calibration = dict(DEFAULT_CALIBRATION, **(calibration_options or {}))
        self.calibration_pool = None
        self.calibration_val = None
        self.calibration_initial = 0
        self.calibration_report = {"skipped": "no calibration data"}
        opts = dict(DEFAULT_AUDIO_OPTIONS, **(audio_options or {}))
        if opts["window_mode"] not in WINDOW_MODES:
            raise ValueError(f"window_mode must be one of {WINDOW_MODES}")
        if opts["window_agg"] not in WINDOW_AGGREGATIONS:
            raise ValueError(f"window_agg must be one of {WINDOW_AGGREGATIONS}")
        self.sample_rate = opts["sample_rate"]  # None = keep the file's native rate (legacy)
        self.window_mode = opts["window_mode"]
        self.window_agg = opts["window_agg"]
        self.rest_cnt = 0
        self.is_commercial = False
        self.device = get_device()
        set_random_seed(1234)
        self.tts = tts
        self.batch_size = batch_size
        self.eer_threshold = 0.5

    def load(self):
        raise NotImplementedError("Subclasses must override load()")
    
    def reload(self):
        del self.model
        free_memory()

        self.load()


    def set_calibration_data(self, calibration_data, initial):
        """calibration_data: sentences never attacked (attack.py uses the
        transcripts shorter than 10 words). initial: the detector's original
        fixed calibration size, used as the first calibration round."""
        self.calibration_initial = max(0, int(initial))
        if not calibration_data:
            self.calibration_pool = None
            return
        if not self.calibration["target_accuracy"]:
            # Fixed-size mode reproduces the original code exactly (same list, duplicates included).
            self.calibration_val = []
            self.calibration_pool = list(calibration_data)
            return
        unique = list(dict.fromkeys(calibration_data))
        n_val = int(self.calibration["val_size"])
        if n_val < 1:
            raise ValueError("calibration val_size must be >= 1 when target_accuracy > 0")
        if len(unique) <= n_val:
            raise ValueError(f"Need more than {n_val} unique calibration sentences (got {len(unique)}).")
        # Held-out accuracy set comes from the end, calibration rounds from the start.
        self.calibration_val = unique[-n_val:]
        self.calibration_pool = unique[:-n_val]

    def _bn_pass(self, texts):
        self.model.train()
        self.__call__(texts)
        self.model.eval()

    def _bn_state(self):
        return {k: v.detach().clone() for k, v in self.model.state_dict().items() if k.endswith(_BN_BUFFERS)}

    def _fake_detection_accuracy(self):
        """(share of held-out TTS clips detected as fake, their mean P(real))."""
        self.model.eval()
        probs, is_real = self.__call__(self.calibration_val)
        return float(np.mean(~is_real)), float(np.mean(probs))

    @staticmethod
    def _better(acc, p_real, best_acc, best_p_real, tol=1e-3):
        # Accuracy first; at equal accuracy a lower mean P(real) on synthetic
        # clips still counts as progress (accuracy alone is too coarse).
        return acc > best_acc or (acc == best_acc and p_real < best_p_real - tol)

    def calibrate_bn_stats(self):
        if self.calibration_pool is None:
            self.calibration_report = {"skipped": "no calibration data"}
            return
        target = float(self.calibration["target_accuracy"] or 0)
        pool = self.calibration_pool
        max_n = min(int(self.calibration["max_sentences"]), len(pool))
        step = max(1, int(self.calibration["step"]))
        print("Start Calibrate Batch Norm", f"(target accuracy {target:.0%})" if target else "(fixed size)")

        if not target:  # original behaviour: one fixed-size pass
            n = min(self.calibration_initial, len(pool))
            if n:
                self._bn_pass(pool[:n])
            self.calibration_report = {"mode": "fixed", "sentences": n}
            return

        patience = max(1, int(self.calibration.get("patience") or 1))
        used = 0
        acc, p_real = self._fake_detection_accuracy()
        history = [{"sentences": 0, "val_accuracy": round(acc, 4), "val_mean_p_real": round(p_real, 4)}]
        best_acc, best_p, best_used, best_state, stale = acc, p_real, 0, self._bn_state(), 0
        while acc < target and used < max_n and stale < patience:
            n = min(self.calibration_initial if used == 0 and self.calibration_initial else step, max_n - used)
            self._bn_pass(pool[used:used + n])
            used += n
            acc, p_real = self._fake_detection_accuracy()
            history.append({"sentences": used, "val_accuracy": round(acc, 4), "val_mean_p_real": round(p_real, 4)})
            print(f"  calibration: {used} sentences -> held-out detection accuracy {acc:.1%} "
                  f"(mean P(real) {p_real:.3f})")
            if self._better(acc, p_real, best_acc, best_p):
                best_acc, best_p, best_used, best_state, stale = acc, p_real, used, self._bn_state(), 0
            else:
                stale += 1

        stop = "target" if acc >= target else "max_sentences" if used >= max_n else "plateau"
        restored = best_used != used
        if restored:  # later rounds didn't help: go back to the best one
            self.model.load_state_dict(best_state, strict=False)
            acc = best_acc
        self.calibration_report = {
            "mode": "until_target",
            "target_accuracy": target,
            "reached_target": acc >= target,
            "stop_reason": stop,
            "sentences": used,
            "best_at_sentences": best_used,
            "restored_best": restored,
            "val_size": len(self.calibration_val),
            "final_val_accuracy": round(acc, 4),
            "history": history,
        }
        if acc < target:
            print(f"  [warning] calibration stopped ({stop}) at {used} sentences; best held-out accuracy "
                  f"{best_acc:.1%} at {best_used} sentences (< target {target:.0%}).")
        bonafide = self.calibration.get("bonafide_paths")
        if bonafide:
            probs = self.score_audio_files(bonafide)
            self.calibration_report["bonafide"] = {
                "files": len(bonafide),
                "accuracy": round(float(np.mean(probs > 0.5)), 4),
                "mean_p_real": round(float(np.mean(probs)), 4),
            }
            print(f"  bona fide check: {self.calibration_report['bonafide']}")
            # Clean (pre-attack) detector quality: held-out TTS clips (spoof)
            # + real speech (bona fide). Paper features MF2 / MF3.
            spoof_probs, _ = self.__call__(self.calibration_val)
            self.calibration_report["detector_eval"] = detector_quality(spoof_probs, probs)

    def update_voice(self, voice):
        self.tts.update_voice(voice)
    
    def audio_pipeline_info(self):
        return {"detector_sample_rate": self.sample_rate or "native (not resampled)",
                "window_samples": WINDOW_SAMPLES,
                "window_mode": self.window_mode,
                "window_agg": self.window_agg}

    def prepare_detector_data(self, audio_files):
        """Load, resample and window each file.

        Returns (windows [N, WINDOW_SAMPLES] on device, owners [N]) where
        owners[i] is the index of the file window i came from.
        """
        windows, owners = [], []
        for idx, file in enumerate(audio_files):
            try:
                # Resample to the rate the detector was trained on.
                X, _ = librosa.load(file, sr=self.sample_rate, mono=True)
            except Exception as e:
                raise ValueError(f"Could not load audio {file}: {e}") from e
            for w in window_audio(X, WINDOW_SAMPLES, self.window_mode):
                windows.append(torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)))
                owners.append(idx)
        return torch.stack(windows, dim = 0).to(self.device), np.array(owners)

    def score_windows(self, windows):
        """P(real) for each window, in chunks to bound memory."""
        out = []
        with torch.no_grad():  # BN running stats still update in train mode (calibration)
            for i in range(0, windows.shape[0], self.max_windows_per_forward):
                logits = self.model(windows[i:i + self.max_windows_per_forward])
                out.append(torch.softmax(logits, dim = 1)[:, 1].float().cpu().numpy().ravel())
        return np.concatenate(out)

    def aggregate(self, window_probs, owners, n_files):
        agg = np.mean if self.window_agg == "mean" else np.min
        return np.array([agg(window_probs[owners == i]) for i in range(n_files)])
    
    def _classifier_layer(self):
        """The final 2-way linear layer; its input is the detector embedding
        (AASIST2 out_layer 160-d, RawNet2 fc2_gru 1024-d, CLAD fc 160-d)."""
        layers = [m for m in self.model.modules() if isinstance(m, torch.nn.Linear) and m.out_features == 2]
        if not layers:
            raise RuntimeError("Could not find the detector's final classification layer")
        return layers[-1]

    def embed_audio_files(self, paths):
        """Detector embedding per file (mean over the file's windows)."""
        captured = []
        hook = self._classifier_layer().register_forward_hook(
            lambda mod, inp, out: captured.append(inp[0].detach().float().cpu()))
        self.model.eval()
        out = []
        try:
            for i in range(0, len(paths), self.batch_size):
                chunk = paths[i:i + self.batch_size]
                windows, owners = self.prepare_detector_data(chunk)
                captured.clear()
                self.score_windows(windows)
                emb = torch.cat(captured).numpy()
                out.extend(emb[owners == j].mean(axis=0) for j in range(len(chunk)))
        finally:
            hook.remove()
        return np.stack(out)

    def audio_encoder_similarity(self, paths):
        """Paper Eqs. 12-13: mean cosine similarity between each sample's
        embedding and the normalised centroid of the group."""
        e = self.embed_audio_files(paths)
        e_hat = e / np.linalg.norm(e, axis=1, keepdims=True)
        c = e.mean(axis=0)
        c_hat = c / np.linalg.norm(c)
        return float((e_hat @ c_hat).mean())

    def score_audio_files(self, paths):
        """P(real) for audio files directly (no TTS)."""
        self.model.eval()
        out = []
        for i in range(0, len(paths), self.batch_size):
            chunk = paths[i:i + self.batch_size]
            windows, owners = self.prepare_detector_data(chunk)
            out.append(self.aggregate(self.score_windows(windows), owners, len(chunk)))
        return np.concatenate(out) if out else np.array([])

    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]

        batch_size = self.batch_size
        probs = []
        step = math.ceil(len(texts)/ batch_size)
        for idx in range(step):
            _texts = texts[idx * batch_size:(idx+1) * batch_size]
            paths = self.tts(_texts)

            if len(paths) == 0:
                probs.append(np.array([-100]))
                continue

            windows, owners = self.prepare_detector_data(paths)
            window_probs = self.score_windows(windows)
            probs.append(self.aggregate(window_probs, owners, len(paths)))
            self.rest_cnt += len(_texts)
            if self.rest_cnt > 50:
                self.rest_cnt = 0
                free_memory()
            
        probs = np.concatenate(probs, 0)
        labels = probs > 0.5
        return probs, labels

class AASIST2Detector(DeepfakeDetector):
    def __init__(self, 
                 tts: TTSGenerator, 
                 calibration_data = None, 
                 batch_size = 4,
                 audio_options = None,
                 calibration_options = None):
        
        super().__init__(tts=tts, batch_size = batch_size, audio_options = audio_options,
                         calibration_options = calibration_options)
        self.detector_name = "aasist2"
        # Original fixed calibration sizes (first round of the calibration loop).
        self.set_calibration_data(calibration_data, 300 if isinstance(tts, F5TTSGenerator) else 100)
        self.load()

    def load(self):
        from asv_models.aasist2 import Model, convert_fairseq_state_dict
        # transformers (default, all platforms) or the original fairseq front end
        # (Linux + Python 3.10, `install.py --with-aasist2`).
        backend = os.environ.get("LING_ADV_AASIST2_BACKEND", "transformers").strip().lower()
        ensure_checkpoint(aasist2_path)
        state = load_checkpoint(aasist2_path)
        if backend == "fairseq":
            try:
                import fairseq  # noqa: F401
            except ImportError as e:
                raise RuntimeError(
                    "LING_ADV_AASIST2_BACKEND=fairseq needs fairseq (Linux + Python 3.10: "
                    "`python install.py --with-aasist2`). Unset it to use the transformers backend."
                ) from e
            ensure_checkpoint(wav2net2_path)
            self.model = Model(self.device, wav2net2_path, ssl_backend="fairseq")
        else:
            self.model = Model(self.device, ssl_backend="transformers")
            state = convert_fairseq_state_dict(state, self.model)
        self.model = self.model.to(self.device)
        self.model.load_state_dict(state)  # strict: every weight must be placed
        self.model.eval()
        self.calibrate_bn_stats()


class RawNet2Detector(DeepfakeDetector):
    def __init__(self, 
                 tts: TTSGenerator, 
                 calibration_data = None, 
                 batch_size = 4,
                 audio_options = None,
                 calibration_options = None):
        
        super().__init__(tts=tts, batch_size = batch_size, audio_options = audio_options,
                         calibration_options = calibration_options)
        self.detector_name = "rawnet2"
        # Original fixed calibration sizes (first round of the calibration loop);
        # originally none for Coqui / OpenAI.
        initial = 0 if isinstance(tts, (CoquiTTS, OpenAITTS)) else 40
        if initial == 0 and not self.calibration["target_accuracy"]:
            calibration_data = None
        self.set_calibration_data(calibration_data, initial)
        self.load()
        

    def load(self):
        from asv_models.rawnet2 import RawNet
        ensure_checkpoint(rawnet2_path)
        dir_yaml = os.path.splitext('data/model_config_RawNet2')[0] + '.yaml'

        with open(dir_yaml, 'r') as f_yaml:
            parser1 = yaml.load(f_yaml,Loader=yaml.FullLoader)

        self.model = RawNet(parser1['model'],  self.device).to( self.device)
        self.model.load_state_dict(load_checkpoint(rawnet2_path))
        self.model.eval()
        self.calibrate_bn_stats()


class CLADDetector(DeepfakeDetector):
    def __init__(self, 
                 tts: TTSGenerator, 
                 calibration_data = None, 
                 batch_size = 4,
                 audio_options = None,
                 calibration_options = None):
        super().__init__(tts=tts, batch_size = batch_size, audio_options = audio_options,
                         calibration_options = calibration_options)
        self.detector_name = "clad"
        # Original fixed calibration sizes (first round of the calibration loop).
        initial = 80 if isinstance(tts, CoquiTTS) else 100 if isinstance(tts, F5TTSGenerator) else 40
        self.set_calibration_data(calibration_data, initial)

        self.load()
        
    def load_model(self):
        from asv_models import AASIST
        from asv_models.CLADModel import DownStreamLinearClassifier
        ensure_checkpoint(clad_path)

        with open("data/AASIST.conf", "r") as f_json:        
            aasist_config = json.loads(f_json.read())

        aasist_model_config = aasist_config["model_config"]
        aasist_encoder = AASIST.AasistEncoder(aasist_model_config).to(self.device)
        downstream_model = DownStreamLinearClassifier(aasist_encoder, input_depth=160)
        checkpoint = load_checkpoint(clad_path)
        downstream_model.load_state_dict(checkpoint["state_dict"])
        downstream_model = downstream_model.to(self.device)
        return downstream_model

    def load(self):
        self.model = self.load_model()
        self.model.eval()
        self.calibrate_bn_stats()


### Commercial Detector

def get_audio_length(file_path):
    try:
        return float(sf.info(file_path).duration)
    except Exception:
        return float(librosa.get_duration(path=file_path))

class CommercialDetector:
    def __init__(self, tts: TTSGenerator = None, voice = None):
        self.cache_path = detector_cache_dir
        self.is_commercial = True
        if not hasattr(self, "detector_name"):
            self.detector_name = 'default'
        self.cache_path = os.path.join(self.cache_path, self.detector_name)
        os.makedirs(self.cache_path, exist_ok=True)
        if tts is None:
            self.tts = KokoroTTS(voice = voice)
        else:
            self.tts = tts

        self.total_processed_length = 0
        self.eer_threshold = 0.5

    def write(self, path, data):
        with open(path, 'w') as f:
            json.dump(data, f)
        return
    
    def read(self, path):
        with open(path) as f:
            data = json.load(f)

        return data

    def update_voice(self, voice):
        self.tts.update_voice(voice)

    def reload(self):
        return

    def __call__(self, texts, audio_paths = None):
        if isinstance(texts, str):
            texts = [texts]

        results = []
        if audio_paths is None:
            audio_paths = self.tts(texts)
        elif isinstance(audio_paths, str):
            audio_paths = [audio_paths]

        for audio_path in audio_paths:
            hash_value = hash_to_int32(audio_path)
            cached_path = os.path.join(self.cache_path, f"{hash_value}.json")
            if os.path.exists(cached_path):
                cached_data = self.read(cached_path)
                audio_length = cached_data['audio_length']
                results.append(cached_data['result'])
            else:
                data = self.detector(audio_path)
                audio_length = get_audio_length(audio_path)
                cached_data = {
                    "file": audio_path,
                    "audio_length": audio_length,
                    "result": data
                }
                self.write(cached_path, cached_data)
                results.append(data)
            
            self.total_processed_length += audio_length

        probs = np.array(results)[:, 1]
        labels = probs > 0.5
        return probs, labels

    def detector(self, path):
        raise NotImplementedError("Subclasses must override detector()")

    def get_total_audio_length(self):
        return f"{self.total_processed_length/3600:.2f} hours"
    
    def get_total_cost(self):
        cost = 10 * self.total_processed_length / 3600
        cost = f"${cost:.2}"
        return cost


class HiveAIDetector(CommercialDetector):
    def __init__(self, tts = None, voice = None, **kwargs):
        self.detector_name = 'the_hive_ai'
        super().__init__(tts = tts, voice = voice)
        self.token = os.getenv('HIVEAI_API')

    def detector(self, path, num_try = 0):
        url = "https://api.thehive.ai/api/v2/task/sync"
        
        headers = {
            "accept": "application/json",
            "authorization": f"token {self.token}"
        }

        files = {'media': open(path, 'rb')}
        try:
            response = requests.request("POST", url, headers=headers, files=files)
            rs = response.json()
            outputs = rs['status'][0]['response']['output'][0]['classes']
        except:
            if num_try < 3:
                return self.detector(path, num_try=num_try+1)
            else:
                raise ValueError
            
        data = [0, 0]
        for output in outputs:
            if output['class'] == 'ai_generated':
                data[0] = output['score']
            else:
                data[1] = output['score']
        
        return data


class DeepMediaAIDetector(CommercialDetector):
    def __init__(self, tts = None, voice=None, **kwargs):
        self.detector_name = 'deep_media_ai'
        super().__init__(tts = tts, voice = voice)
        self.token = os.getenv('DEEPID_API_KEY')
        self.session_token = self.request_session_token()

    def request_session_token(self):
        r = requests.get(
            "https://api.deepidentify.ai/user/token/session",
            headers={"Authorization": f"Bearer {self.token}"}
        )
        return r.json()

    def upload_file(self, file_path):
        with open(file_path, 'rb') as f:
            files = {'file': (os.path.basename(file_path), f, mimetypes.guess_type(file_path)[0])}
            r = requests.post(
                "https://api.deepidentify.ai/file/uploadS3",
                headers={"Authorization": f"Bearer {self.token}"},
                files=files
            )
        data = r.json()
        uploaded_filename = data.get('filename', None)
        return uploaded_filename
    
    def process_turbo_mode(self, filename, num_try = 0, local_path = None):
        """https://deepmedia.ai/documentation/deepid-api-quick-start-guide
            Interpret the probability
            Low probability (e.g., < 0.3): The media is likely authentic.

            Medium probability (e.g., 0.3 - 0.7): Exercise caution; the media might have been manipulated.

            High probability (e.g., > 0.7): Consider the media likely to be a deepfake."""
        
        r = requests.post(
            "https://api.deepidentify.ai/file/process/rt",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}"
            },
            json={
                "s3Location": filename,
                "modality": "audio"
            }
        )
        try:
            rs = r.json()['results']['audio']
        except Exception as e:
            if num_try < 3:
                return self.process_turbo_mode(
                    filename=filename, num_try=num_try+1, local_path=local_path
                )
            else:
                os.remove(local_path)
                raise ValueError
        return r.json()['results']['audio']

    def detector(self, path):
        uploaded_filename = self.upload_file(path)

        fake_prob = self.process_turbo_mode(uploaded_filename, local_path = path)
        data = [fake_prob, 1 - fake_prob]
        return data


class STTPipeline:
    def __init__(self, device = None, batch_size = 4, auto_cache = True):
        if device is None:
            device = get_device()

        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        torch_dtype = torch.float16 if str(device).startswith('cuda') else torch.float32

        model_id = "openai/whisper-large-v3-turbo"

        stt = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
        )
        stt.to(device)

        processor = AutoProcessor.from_pretrained(model_id)

        self.stt_pipeline = pipeline(
            "automatic-speech-recognition",
            model=stt,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=device)
        
        self.batch_size = batch_size
        self.auto_cache = auto_cache

    def read_text(self, path):
        with open(path) as f:
            data = f.readlines()
        
        data = "\n".join(data).strip()
        return data

    def write_text(self, path, text):
        with open(path, 'w') as f:
            f.writelines(text)

    def __call__(self, audio_paths):
        if self.auto_cache:
            ### Replace extension .wav to .txt, then save as the same place
            cached_paths = [os.path.splitext(path)[0] + ".txt" for path in audio_paths]
            results = []
            pending = []
            for idx, (cached_path, audio_path) in enumerate(zip(cached_paths, audio_paths)):
                if os.path.exists(cached_path):
                    results.append((idx, self.read_text(cached_path)))
                else:
                    pending.append((idx, audio_path, cached_path))
            
            if len(pending) > 0:
                audio_files = [d[1] for d in pending]
                idx_pending = [d[0] for d in pending]
                transcripts = self.stt_pipeline(audio_files, batch_size=self.batch_size)
                transcripts = [r['text'].strip() for r in transcripts]
                results += [(idx, text) for idx, text in zip(idx_pending, transcripts)]

                for d, transcript in zip(pending, transcripts):
                    cached_file = d[2]
                    self.write_text(cached_file, transcript)

            results = sorted(results, key=lambda x: x[0])
            results = [d[1] for d in results]

        else:
            results = self.stt_pipeline(audio_paths, batch_size=self.batch_size)
            results = [r['text'].strip() for r in results]

        return results



ASV_MODELS_REGISTER: Dict[str, Type[DeepfakeDetector] | Type[CommercialDetector]] = {
    "AASIST2": AASIST2Detector,
    "CLAD": CLADDetector,
    "RAWNET2": RawNet2Detector,
    "HIVEAI": HiveAIDetector,
    "DEEPID": DeepMediaAIDetector,
    "API": APIDetector,  # any HTTP detector, configured via --api-config / --api-url
}