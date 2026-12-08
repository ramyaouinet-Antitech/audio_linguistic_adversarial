"""Generic HTTP deepfake-detector adapter.

Lets the attack pipeline target *any* detector exposed over HTTP. Everything
API-specific (URL, auth, how the audio is sent, where the score lives in the
JSON response) comes from a small JSON config, e.g.:

    {
      "name": "my_detector",
      "url": "https://api.example.com/v1/detect",
      "headers": {"Authorization": "Bearer ${MY_DETECTOR_API_KEY}"},
      "request":  {"format": "multipart", "file_field": "file"},
      "response": {"score_path": "result.fake_probability", "score_meaning": "fake"}
    }

See configs/api_detector.example.json for all options.

Only depends on `requests` and `numpy` so it can be used (and probed with
probe_api.py) without the local detector / TTS model stack installed.
"""
import os
import re
import json
import time
import base64
import hashlib
import mimetypes
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "audio_linguistic_adversarial" / "detector_outputs"

DEFAULT_CONFIG = {
    "name": "api_detector",
    "url": None,
    "method": "POST",
    "headers": {},
    "query_params": {},
    "request": {
        # multipart:   audio uploaded as a form file field (most common)
        # json_base64: JSON body with the audio base64-encoded in `audio_field`
        # raw:         raw audio bytes as the request body
        "format": "multipart",
        "file_field": "file",
        "audio_field": "audio",
        "content_type": None,  # auto-detected from extension if None
        "extra_fields": {},  # extra form / JSON fields sent with every request
    },
    "response": {
        # Path into the JSON response. Dots separate keys, integers index
        # lists, and [key=value] picks the first list item whose `key` equals
        # `value`. e.g. "status.0.response.output.0.classes[class=ai_generated].score"
        "score_path": "score",
        # What the score means: "fake" (prob. of being fake/spoof) or "real"
        # (prob. of being bona fide / human).
        "score_meaning": "fake",
        # Divide the score by this (e.g. 100 for APIs returning percentages).
        "score_max": 1.0,
        # Optional: use a label instead of / as fallback for a score.
        "label_path": None,
        "fake_labels": ["fake", "spoof", "deepfake", "ai_generated", "synthetic", "1", "true"],
    },
    # Audio is classified as fake when fake_prob >= threshold.
    "threshold": 0.5,
    "timeout": 60,
    "max_retries": 3,
    "retry_backoff": 2.0,
    "min_interval_sec": 0.0,  # simple client-side rate limit between requests
    "concurrency": 1,  # parallel requests per batch
    "cache": True,  # cache responses keyed by (url, config, audio bytes)
    "cost_per_hour": None,  # optional, for cost estimates in the results file
}

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class APIDetectorError(RuntimeError):
    pass


def _deep_merge(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _expand_env(value):
    """Replace ${VAR} with environment variables (recursively)."""
    if isinstance(value, str):
        def repl(m):
            var = m.group(1)
            if var not in os.environ:
                raise APIDetectorError(f"Environment variable {var} is not set (referenced in API config).")
            return os.environ[var]
        return _ENV_RE.sub(repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _parse_path(path):
    tokens = []
    for part in path.replace("[", ".[").split("."):
        if part == "":
            continue
        if part.startswith("[") and part.endswith("]") and "=" in part:
            key, val = part[1:-1].split("=", 1)
            tokens.append(("select", key.strip(), val.strip()))
        elif re.fullmatch(r"-?\d+", part):
            tokens.append(("index", int(part)))
        else:
            tokens.append(("key", part))
    return tokens


def extract_path(data, path):
    """Resolve a score/label path (see DEFAULT_CONFIG) against parsed JSON."""
    cur = data
    for tok in _parse_path(path):
        try:
            if tok[0] == "key":
                cur = cur[tok[1]]
            elif tok[0] == "index":
                cur = cur[tok[1]]
            else:
                _, key, val = tok
                cur = next(item for item in cur if isinstance(item, dict) and str(item.get(key)) == val)
        except (KeyError, IndexError, TypeError, StopIteration):
            raise APIDetectorError(
                f"Could not resolve '{path}' in response (failed at {tok}). Response was: "
                f"{json.dumps(data)[:500]}"
            )
    return cur


def load_api_config(config_path=None, url=None, overrides=None):
    cfg = DEFAULT_CONFIG
    if config_path:
        with open(config_path) as f:
            cfg = _deep_merge(cfg, json.load(f))
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    if url:
        cfg = _deep_merge(cfg, {"url": url})
    if not cfg.get("url"):
        raise APIDetectorError("API detector needs a URL (set `url` in the config or pass --api-url).")
    if cfg["request"]["format"] not in ("multipart", "json_base64", "raw"):
        raise APIDetectorError(f"Unknown request.format: {cfg['request']['format']}")
    if cfg["response"]["score_meaning"] not in ("fake", "real"):
        raise APIDetectorError("response.score_meaning must be 'fake' or 'real'.")
    if not cfg["response"].get("score_path") and not cfg["response"].get("label_path"):
        raise APIDetectorError("Set response.score_path and/or response.label_path.")
    return cfg


def _audio_duration(path):
    try:
        import soundfile as sf
        return float(sf.info(path).duration)
    except Exception:
        try:
            import wave
            with wave.open(path) as w:
                return w.getnframes() / float(w.getframerate())
        except Exception:
            return 0.0


class APIDetector:
    """Detector backed by an arbitrary HTTP API.

    Same interface as asv_utils.CommercialDetector: calling it with texts
    synthesizes audio via `tts` and returns (real_probs, is_real_labels).
    """

    def __init__(self, tts=None, config=None, config_path=None, url=None, cache_dir=None, **kwargs):
        # **kwargs swallows e.g. calibration_data passed by attack.py
        self.config = config if config is not None else load_api_config(config_path, url)
        self.detector_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.config["name"])
        self.tts = tts
        self.is_commercial = True
        self.threshold = float(self.config["threshold"])
        # attack.py compares *real* scores against this, so convert.
        self.eer_threshold = 1.0 - self.threshold

        self.cache_enabled = bool(self.config["cache"])
        self.cache_path = Path(cache_dir or DEFAULT_CACHE_DIR) / self.detector_name
        self.cache_path.mkdir(parents=True, exist_ok=True)
        # The cache key covers everything that can change the answer, but not secrets.
        key_cfg = {k: self.config[k] for k in ("url", "method", "query_params", "request", "response")}
        self._config_fingerprint = hashlib.sha256(
            json.dumps(key_cfg, sort_keys=True).encode()
        ).hexdigest()

        self._session = requests.Session()
        self._last_request_time = 0.0
        self.stats = {"api_calls": 0, "cache_hits": 0, "failed_calls": 0, "audio_seconds": 0.0}

    # ---- interface used by attack.py -------------------------------------------------
    def update_voice(self, voice):
        if self.tts is not None:
            self.tts.update_voice(voice)

    def reload(self):
        return

    def __call__(self, texts, audio_paths=None):
        if isinstance(texts, str):
            texts = [texts]
        if audio_paths is None:
            if self.tts is None:
                raise APIDetectorError("No TTS configured; pass audio_paths explicitly.")
            audio_paths = self.tts(texts)
        elif isinstance(audio_paths, str):
            audio_paths = [audio_paths]

        workers = max(1, int(self.config["concurrency"]))
        if workers == 1:
            fake_probs = [self.score_file(p) for p in audio_paths]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fake_probs = list(ex.map(self.score_file, audio_paths))

        real_probs = 1.0 - np.array(fake_probs, dtype=float)
        labels = real_probs > self.eer_threshold  # True == classified as real
        return real_probs, labels

    def get_stats(self):
        stats = dict(self.stats)
        stats["audio_hours"] = round(stats["audio_seconds"] / 3600, 4)
        if self.config.get("cost_per_hour") is not None:
            stats["estimated_cost"] = round(stats["audio_hours"] * float(self.config["cost_per_hour"]), 4)
        return stats

    # ---- core --------------------------------------------------------------------------
    def score_file(self, audio_path):
        """Return P(fake) in [0, 1] for one audio file."""
        audio_path = str(audio_path)
        with open(audio_path, "rb") as f:
            audio_bytes = f.read()

        cache_file = self.cache_path / (
            hashlib.sha256(self._config_fingerprint.encode() + audio_bytes).hexdigest()[:32] + ".json"
        )
        if self.cache_enabled and cache_file.exists():
            with open(cache_file) as f:
                cached = json.load(f)
            self.stats["cache_hits"] += 1
            return cached["fake_prob"]

        response_json = self.query_raw(audio_path, audio_bytes)
        fake_prob = self.parse_response(response_json)
        self.stats["audio_seconds"] += _audio_duration(audio_path)

        if self.cache_enabled:
            with open(cache_file, "w") as f:
                json.dump({"file": audio_path, "fake_prob": fake_prob, "response": response_json}, f)
        return fake_prob

    def parse_response(self, data):
        rcfg = self.config["response"]
        if rcfg.get("score_path"):
            raw = extract_path(data, rcfg["score_path"])
            try:
                score = float(raw) / float(rcfg.get("score_max") or 1.0)
            except (TypeError, ValueError):
                raise APIDetectorError(f"Score at '{rcfg['score_path']}' is not numeric: {raw!r}")
            score = min(max(score, 0.0), 1.0)
            return score if rcfg["score_meaning"] == "fake" else 1.0 - score

        label = str(extract_path(data, rcfg["label_path"])).strip().lower()
        fake_labels = {str(l).strip().lower() for l in rcfg.get("fake_labels") or []}
        return 1.0 if label in fake_labels else 0.0

    def _build_request(self, audio_path, audio_bytes):
        rcfg = self.config["request"]
        fmt = rcfg["format"]
        extra = _expand_env(rcfg.get("extra_fields") or {})
        content_type = rcfg.get("content_type") or mimetypes.guess_type(audio_path)[0] or "audio/wav"
        kwargs = {}
        if fmt == "multipart":
            kwargs["files"] = {rcfg["file_field"]: (os.path.basename(audio_path), audio_bytes, content_type)}
            if extra:
                kwargs["data"] = extra
        elif fmt == "json_base64":
            body = dict(extra)
            body[rcfg["audio_field"]] = base64.b64encode(audio_bytes).decode("ascii")
            kwargs["json"] = body
        else:  # raw
            kwargs["data"] = audio_bytes
            kwargs["headers"] = {"Content-Type": content_type}
        return kwargs

    def query_raw(self, audio_path, audio_bytes=None):
        """Send one file to the API and return the parsed JSON response."""
        if audio_bytes is None:
            with open(audio_path, "rb") as f:
                audio_bytes = f.read()
        cfg = self.config
        headers = _expand_env(cfg.get("headers") or {})
        params = _expand_env(cfg.get("query_params") or {})
        url = _expand_env(cfg["url"])

        last_err = None
        for attempt in range(int(cfg["max_retries"]) + 1):
            if attempt:
                time.sleep(float(cfg["retry_backoff"]) ** attempt)
            wait = float(cfg["min_interval_sec"]) - (time.time() - self._last_request_time)
            if wait > 0:
                time.sleep(wait)

            req_kwargs = self._build_request(audio_path, audio_bytes)
            req_headers = dict(headers)
            req_headers.update(req_kwargs.pop("headers", {}))
            try:
                self._last_request_time = time.time()
                self.stats["api_calls"] += 1
                resp = self._session.request(
                    cfg["method"], url, headers=req_headers, params=params,
                    timeout=float(cfg["timeout"]), **req_kwargs,
                )
            except requests.RequestException as e:
                last_err = f"{type(e).__name__}: {e}"
                self.stats["failed_calls"] += 1
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                self.stats["failed_calls"] += 1
                continue
            if resp.status_code >= 400:
                self.stats["failed_calls"] += 1
                raise APIDetectorError(f"HTTP {resp.status_code} from {cfg['url']}: {resp.text[:500]}")
            try:
                return resp.json()
            except ValueError:
                raise APIDetectorError(f"Non-JSON response from {cfg['url']}: {resp.text[:500]}")

        raise APIDetectorError(f"API request failed after {int(cfg['max_retries']) + 1} attempts: {last_err}")
