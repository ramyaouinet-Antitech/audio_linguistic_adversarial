"""Section 6 features of the paper (arXiv 2505.17513), per adversarial sample.

Every delta is perturbed minus original (paper Eqs. 4, 6, 7, 9, 10, 11).

Linguistic
  LF1 perturbed_pct        fraction of original words that were changed (Eq. 3)
  LF2 d_readability        Dale-Chall readability score (textstat)
  LF3 semantic_similarity  cosine(original, perturbed) sentence embeddings (Eq. 5);
                           reported, but left out of the regression as in the paper
  LF4 d_ppl                token perplexity of a causal LM (paper: Llama 3; size not stated)
  LF5 d_tree_depth         maximum dependency-tree depth (parser not stated; spaCy here)
Acoustic
  AF1 dtw_distance         DTW alignment cost between log-mel spectrograms (Eq. 8)
  AF2 d_duration           seconds (Eq. 9)
  AF3 d_phoneme_ppl        CharsiuG2P perplexity of the phoneme sequence (Eq. 10)
  AF4 d_CE/d_CU/d_PC/d_PQ  Meta Audiobox Aesthetics axes (Eq. 11)
Model-level (per experiment, computed by attack.py)
  MF1 audio_encoder_similarity, MF2 spoof_f1, MF3 bonafide_f1

Choices the paper leaves open are module constants / CLI options and are
written to the analysis report.
"""
import math
import re
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np

# Open choices (recorded in the report).
DEFAULT_PPL_MODEL = "gpt2"  # paper: "Llama 3" (gated on Hugging Face; pass e.g. meta-llama/Llama-3.2-1B)
DEFAULT_G2P_MODEL = "charsiu/g2p_multilingual_byT5_small_100"
G2P_TOKENIZER = "google/byt5-small"
G2P_LANG_PREFIX = "<eng-us>: "
SPACY_MODEL = "en_core_web_sm"
MEL = {"sr": 16000, "n_fft": 400, "hop_length": 160, "n_mels": 80}  # 25 ms / 10 ms frames
AESTHETIC_AXES = ("CE", "CU", "PC", "PQ")

_WORD = re.compile(r"[\w']+")


# ----------------------------------------------------------------- linguistic
def words(text):
    return _WORD.findall(text.lower())


def perturbed_percentage(original, perturbed):
    """LF1: share of original words replaced, deleted or with insertions next to them."""
    o, p = words(original), words(perturbed)
    if not o:
        return 0.0
    changed = sum(max(i2 - i1, 1 if tag == "insert" else 0)
                  for tag, i1, i2, _, _ in SequenceMatcher(a=o, b=p, autojunk=False).get_opcodes()
                  if tag != "equal")
    return min(1.0, changed / len(o))


def dale_chall(text):
    import textstat
    return float(textstat.dale_chall_readability_score(text))


@lru_cache(maxsize=1)
def _spacy():
    import spacy
    try:
        return spacy.load(SPACY_MODEL, disable=["ner", "lemmatizer"])
    except OSError:
        from spacy.cli import download
        download(SPACY_MODEL)
        return spacy.load(SPACY_MODEL, disable=["ner", "lemmatizer"])


def tree_depth(text):
    """LF5: maximum depth of the dependency tree(s); a lone root has depth 1."""
    def depth(tok):
        # spaCy creates a new Token object on each access, so compare indices
        # (the root is its own head).
        d = 1
        while tok.head.i != tok.i:
            tok = tok.head
            d += 1
        return d
    doc = _spacy()(text)
    return max((depth(t) for t in doc), default=0)


class CausalLMPerplexity:
    """LF4: exp(mean token negative log-likelihood) under a causal LM."""

    def __init__(self, model_name=DEFAULT_PPL_MODEL, device="cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model_name
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
        self.cache = {}

    def __call__(self, text):
        if text not in self.cache:
            ids = self.tok(text, return_tensors="pt").input_ids
            bos = self.tok.bos_token_id
            if bos is not None and (ids.shape[1] == 0 or ids[0, 0] != bos):
                ids = self.torch.cat([self.torch.tensor([[bos]]), ids], dim=1)
            ids = ids.to(self.device)
            with self.torch.no_grad():
                loss = self.model(ids, labels=ids).loss.item()
            self.cache[text] = math.exp(loss)
        return self.cache[text]


class PhonemePerplexity:
    """AF3: CharsiuG2P (byT5) perplexity of its own greedy phoneme output,
    over all words of the text (higher = harder / less certain to pronounce)."""

    def __init__(self, model_name=DEFAULT_G2P_MODEL, device="cpu"):
        import torch
        from transformers import AutoTokenizer, T5ForConditionalGeneration
        self.torch = torch
        self.name = model_name
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(G2P_TOKENIZER)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(device).eval()
        self.word_cache = {}

    def _word_nll(self, ws):
        todo = [w for w in dict.fromkeys(ws) if w not in self.word_cache]
        for i in range(0, len(todo), 64):
            batch = todo[i:i + 64]
            enc = self.tok([G2P_LANG_PREFIX + w for w in batch], padding=True,
                           add_special_tokens=False, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out = self.model.generate(**enc, num_beams=1, max_length=50,
                                          output_scores=True, return_dict_in_generate=True)
            scores = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
            mask = out.sequences[:, 1:] != self.tok.pad_token_id
            for w, s, m in zip(batch, scores, mask):
                self.word_cache[w] = (-s[m].sum().item(), int(m.sum().item()))
        return [self.word_cache[w] for w in ws]

    def __call__(self, text):
        ws = words(text)
        if not ws:
            return float("nan")
        nll = self._word_nll(ws)
        return math.exp(sum(n for n, _ in nll) / max(1, sum(c for _, c in nll)))


class SentenceSimilarity:
    """LF3: cosine similarity of sentence embeddings (USE or SBERT)."""

    def __init__(self, kind="sbert"):
        self.kind = kind
        if kind == "use":
            from textattack.constraints.semantics.sentence_encoders.universal_sentence_encoder import (
                UniversalSentenceEncoder)
            self.enc = UniversalSentenceEncoder()
            self.name = "universal-sentence-encoder"
        else:
            from sentence_transformers import SentenceTransformer
            self.name = "sentence-transformers/all-MiniLM-L6-v2"
            self.enc = SentenceTransformer(self.name, device="cpu")

    def __call__(self, a, b):
        e = self.enc.encode([a, b])
        e = e.detach().cpu().numpy() if hasattr(e, "detach") else np.asarray(e)
        return float(e[0] @ e[1] / (np.linalg.norm(e[0]) * np.linalg.norm(e[1])))


# -------------------------------------------------------------------- acoustic
def load_audio(path, sr=MEL["sr"]):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y


def duration(path):
    import soundfile as sf
    return float(sf.info(path).duration)


def log_mel(y):
    import librosa
    m = librosa.feature.melspectrogram(y=y, sr=MEL["sr"], n_fft=MEL["n_fft"],
                                       hop_length=MEL["hop_length"], n_mels=MEL["n_mels"])
    return librosa.power_to_db(m, ref=np.max)


def dtw_distance(path_a, path_b):
    """AF1: DTW alignment cost between log-mel spectrograms, divided by the
    warping-path length so it doesn't simply grow with clip length."""
    import librosa
    a, b = log_mel(load_audio(path_a)), log_mel(load_audio(path_b))
    D, wp = librosa.sequence.dtw(X=a, Y=b, metric="euclidean")
    return float(D[-1, -1] / len(wp))


class Aesthetics:
    """AF4: Meta Audiobox Aesthetics (Content Enjoyment, Content Usefulness,
    Production Complexity, Production Quality)."""

    def __init__(self):
        import soundfile as sf
        import torch
        from audiobox_aesthetics.infer import initialize_predictor
        self.sf, self.torch = sf, torch
        self.predictor = initialize_predictor()
        self.name = "facebook/audiobox-aesthetics"

    def __call__(self, paths):
        batch = []
        for p in paths:
            # Pass waveforms directly: the package's own loader needs FFmpeg.
            y, sr = self.sf.read(p, dtype="float32", always_2d=True)
            batch.append({"path": self.torch.from_numpy(y.T.copy()), "sample_rate": sr})
        rows = self.predictor.forward(batch)
        return [{ax: float(r[ax]) for ax in AESTHETIC_AXES} for r in rows]
