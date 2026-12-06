"""Server configuration: where jobs live, which API targets exist, and the
limits every request is checked against.

Settings come from (later wins): defaults below, a JSON file at
$LING_ADV_MCP_CONFIG (default <cache>/mcp_config.json), then environment
variables LING_ADV_MCP_<UPPERCASE_KEY>. None of it can be changed by a client.
"""
import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _cache_dir() -> Path:
    return Path(os.environ.get("LING_ADV_CACHE_DIR") or (Path.home() / ".cache" / "audio_linguistic_adversarial"))


@dataclass
class ServerConfig:
    jobs_dir: str = field(default_factory=lambda: str(_cache_dir() / "jobs"))
    # API detectors the server may call: one api_detector JSON config per file.
    # Clients refer to them by file name; they can never pass a URL.
    targets_dir: str = field(default_factory=lambda: str(REPO_ROOT / "configs" / "targets"))
    max_examples: int = 200            # transcripts per attack job
    max_query_budget: int = 500        # detector queries per transcript
    max_api_calls: int = 5000          # worst-case API calls per job (API targets)
    max_heavy_jobs: int = 1            # attacks / grids / evaluations at once (one GPU)
    max_jobs: int = 3                  # all running jobs, incl. quick scoring jobs
    max_texts_per_score: int = 20
    python: str = field(default_factory=lambda: os.environ.get("LING_ADV_PYTHON") or "")

    @property
    def python_exe(self) -> str:
        import sys
        return self.python or sys.executable

    def to_dict(self):
        return asdict(self)


def load_config() -> ServerConfig:
    cfg = ServerConfig()
    path = Path(os.environ.get("LING_ADV_MCP_CONFIG") or (_cache_dir() / "mcp_config.json"))
    overrides = {}
    if path.exists():
        overrides.update(json.loads(path.read_text()))
    for f in fields(ServerConfig):
        env = os.environ.get(f"LING_ADV_MCP_{f.name.upper()}")
        if env is not None:
            overrides[f.name] = env
    for f in fields(ServerConfig):
        if f.name in overrides:
            value = overrides[f.name]
            setattr(cfg, f.name, int(value) if f.type in (int, "int") else str(value))
    Path(cfg.jobs_dir).mkdir(parents=True, exist_ok=True)
    return cfg


def api_targets(cfg: ServerConfig) -> dict:
    """name -> {path, url host, authorization}. Only targets with an
    `authorization` field (who approved testing it) can be used."""
    out = {}
    d = Path(cfg.targets_dir)
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.json")):
        try:
            c = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        from urllib.parse import urlparse
        out[p.stem] = {
            "path": str(p),
            "host": urlparse(c.get("url") or "").netloc,
            "authorization": (c.get("authorization") or "").strip(),
            "description": c.get("description", ""),
        }
    return out
