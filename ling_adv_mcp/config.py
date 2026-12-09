"""Server configuration: where jobs and detector targets live, and the limits
every request is checked against.

Settings come from (later wins): the defaults below, a JSON file at
$LING_ADV_MCP_CONFIG (default <cache>/mcp_config.json), then environment
variables LING_ADV_MCP_<UPPERCASE_KEY>. A client cannot change any of it.
"""
import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


KOKORO_VOICES = {
    "af_heart": "American female", "am_adam": "American male",
    "bf_lily": "British female", "bm_george": "British male",
}


def cache_dir() -> Path:
    d = Path(os.environ.get("LING_ADV_CACHE_DIR") or (Path.home() / ".cache" / "ling-adv-mcp"))
    d.mkdir(parents=True, exist_ok=True)
    return d


@dataclass
class ServerConfig:
    jobs_dir: str = field(default_factory=lambda: str(cache_dir() / "jobs"))
    # Detector targets the server may call: one api_detector JSON config per
    # file. Clients refer to them by file name and can never pass a URL.
    targets_dir: str = field(default_factory=lambda: str(cache_dir() / "targets"))
    # Python detector plugins the operator trusts (type:"plugin" targets).
    plugins_dir: str = field(default_factory=lambda: str(cache_dir() / "plugins"))
    # Reference clips for voice-cloning TTS (F5 / Coqui): one audio file per voice.
    voices_dir: str = field(default_factory=lambda: str(cache_dir() / "voices"))
    max_examples: int = 200            # transcripts per attack job
    max_query_budget: int = 500        # detector queries per transcript
    max_api_calls: int = 5000          # worst-case detector calls per job
    max_heavy_jobs: int = 1            # attacks at once
    max_jobs: int = 3                  # all running jobs
    max_texts_per_score: int = 20
    python: str = ""

    @property
    def python_exe(self) -> str:
        import sys
        return self.python or sys.executable

    def to_dict(self):
        return asdict(self)


def load_config() -> ServerConfig:
    cfg = ServerConfig()
    path = Path(os.environ.get("LING_ADV_MCP_CONFIG") or (cache_dir() / "mcp_config.json"))
    overrides = {}
    if path.exists():
        overrides.update(json.loads(path.read_text()))
    for f in fields(ServerConfig):
        env = os.environ.get(f"LING_ADV_MCP_{f.name.upper()}")
        if env is not None:
            overrides[f.name] = env
    for f in fields(ServerConfig):
        if f.name in overrides:
            v = overrides[f.name]
            setattr(cfg, f.name, int(v) if f.type in (int, "int") else str(v))
    Path(cfg.jobs_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.targets_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.plugins_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.voices_dir).mkdir(parents=True, exist_ok=True)
    return cfg


def api_targets(cfg: ServerConfig) -> dict:
    """name -> {path, host, authorization, description}. Only targets with a
    non-empty `authorization` field (who approved testing them) may be used."""
    from urllib.parse import urlparse
    out = {}
    d = Path(cfg.targets_dir)
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            c = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        kind = c.get("type", "http")
        if kind == "plugin":
            host = f"plugin:{c.get('module')}.{c.get('class', 'Detector')}"
        else:
            host = urlparse(c.get("url") or "").netloc
        out[p.stem] = {
            "path": str(p), "type": kind, "host": host,
            "authorization": (c.get("authorization") or "").strip(),
            "description": c.get("description", ""),
        }
    return out
