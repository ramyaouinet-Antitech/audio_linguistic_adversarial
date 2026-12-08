"""Detector targets: HTTP APIs and local Python plugins.

A target is a JSON config in the targets directory. `"type": "http"` (default)
is an HTTP endpoint (see api_detector.py). `"type": "plugin"` loads a Python
class from the plugins directory and calls it in-process:

    class Detector:                 # in <plugins_dir>/<module>.py
        threshold = 0.5             # optional; P(fake) >= threshold => fake
        def __init__(self, **options): ...
        def score(self, audio_path: str) -> float:      # P(fake) in [0, 1]
            ...
        # optional, for efficiency:
        def score_batch(self, audio_paths: list[str]) -> list[float]: ...

SECURITY: a plugin is arbitrary Python that the operator trusts. Plugins load
only from the configured plugins directory (never a client-supplied path), and
only inside the detached worker/engine process — never in the MCP server. An
MCP client can only name a registered target; it cannot add or point at code.
"""
import importlib.util
import json
import re
from pathlib import Path

import numpy as np

PLUGIN_TEMPLATE = '''\
"""A ling-adv-mcp detector plugin. Register it with:
    ling-adv-mcp add-target --type plugin --name {name} --module {name} \\
        --class Detector --authorization "internal"
"""


class Detector:
    # P(fake) >= threshold counts as "fake".
    threshold = 0.5

    def __init__(self, **options):
        # Load your model once. `options` come from the target config's "options".
        # self.model = load_my_model(options.get("checkpoint"))
        pass

    def score(self, audio_path: str) -> float:
        """Return the probability (0..1) that the audio at audio_path is fake."""
        # audio_path is a 24 kHz mono WAV produced by the TTS. Load and resample
        # it however your model needs (e.g. soundfile + librosa).
        raise NotImplementedError

    # Optional: override for batched scoring.
    # def score_batch(self, audio_paths):
    #     return [self.score(p) for p in audio_paths]
'''


def load_target_config(path):
    cfg = json.loads(Path(path).read_text())
    cfg.setdefault("type", "http")
    return cfg


def _load_plugin_class(cfg, plugins_dir):
    """Import the plugin's class from a file in plugins_dir. The module name is
    a bare file stem (no path separators), so nothing outside plugins_dir and
    no arbitrary importable module can be loaded."""
    module = str(cfg.get("module") or "")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", module):
        raise ValueError(f"plugin 'module' must be a bare module name (got {module!r})")
    file = Path(plugins_dir) / f"{module}.py"
    if not file.is_file():
        raise FileNotFoundError(f"plugin module not found: {file}")
    spec = importlib.util.spec_from_file_location(f"ling_adv_plugin_{module}", file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls_name = cfg.get("class", "Detector")
    if not hasattr(mod, cls_name):
        raise AttributeError(f"{file} has no class {cls_name!r}")
    return getattr(mod, cls_name)


class PluginDetector:
    """Wraps a local Python detector plugin with the same surface the attack
    engine uses for HTTP detectors."""

    def __init__(self, cfg, plugins_dir, tts=None):
        cls = _load_plugin_class(cfg, plugins_dir)
        self._impl = cls(**(cfg.get("options") or {}))
        self.tts = tts
        self.config = {"name": cfg.get("name", "plugin"),
                       "url": f"plugin://{cfg.get('module')}.{cfg.get('class', 'Detector')}"}
        self.detector_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", cfg.get("name", "plugin"))
        self.threshold = float(cfg.get("threshold", getattr(self._impl, "threshold", 0.5)))
        self.eer_threshold = 1.0 - self.threshold
        self.is_commercial = True  # treated like an external detector (no calibration)
        self._calls = 0

    def _score_files(self, paths):
        if hasattr(self._impl, "score_batch"):
            fakes = list(self._impl.score_batch(list(paths)))
        else:
            fakes = [float(self._impl.score(p)) for p in paths]
        self._calls += len(paths)
        return np.clip(np.asarray(fakes, dtype=float), 0.0, 1.0)

    def __call__(self, texts, audio_paths=None):
        if audio_paths is None:
            if self.tts is None:
                raise RuntimeError("No TTS configured; pass audio_paths.")
            audio_paths = self.tts(texts)
        fake = self._score_files(audio_paths)
        real = 1.0 - fake
        return real, real > self.eer_threshold

    # --- probe parity with APIDetector
    def query_raw(self, audio_path, audio_bytes=None):
        return {"p_fake": float(self._score_files([audio_path])[0])}

    def parse_response(self, raw):
        return float(raw["p_fake"])

    def get_stats(self):
        return {"detector_calls": self._calls, "type": "plugin"}


def make_detector(config_path, plugins_dir, tts=None):
    """Build the right detector for a target config (http or plugin)."""
    cfg = load_target_config(config_path)
    if cfg["type"] == "plugin":
        return PluginDetector(cfg, plugins_dir, tts=tts)
    from ling_adv_mcp.api_detector import APIDetector, load_api_config
    return APIDetector(tts=tts, config=load_api_config(config_path))
