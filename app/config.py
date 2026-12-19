"""Pipeline version configs, access roles, and paths."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"
INDEX_DIR = ROOT / "index"
LOG_PATH = ROOT / "logs" / "queries.jsonl"
ENV_PATH = ROOT / ".env"

# Role -> highest access tier it may see.
TIER_LEVEL = {"public": 0, "internal": 1, "restricted": 2}
ROLE_MAX_TIER = {"customer": 0, "agent": 1, "engineer": 2}


def parse_env_file(path: Path) -> dict[str, str]:
    """Read KEY=VALUE lines (comments, blank lines and optional quotes are allowed). Missing file -> {}."""
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        out[key] = value
    return out


def load_env_file(path: Path = ENV_PATH) -> None:
    """Copy .env values into os.environ. A variable already set in the shell wins; empty values are ignored."""
    for key, value in parse_env_file(path).items():
        if value:
            os.environ.setdefault(key, value)


load_env_file()

# Model IDs are OpenRouter slugs (provider/model). Override with STRONG_MODEL / CHEAP_MODEL in .env.
SONNET = os.environ.get("STRONG_MODEL", "anthropic/claude-sonnet-5.5")  # strong generator
HAIKU = os.environ.get("CHEAP_MODEL", "anthropic/claude-haiku-5.5")     # cheap generator / fallback
COST_UNITS = {SONNET: 3, HAIKU: 1}  # relative cost used by the router's ceiling


@dataclass
class VersionConfig:
    name: str
    retrieval: str                 # "dense" | "hybrid"
    rerank: bool
    dense_model: str               # "bge-base-en-v1.5" | "e5-base-v2"
    chunking: str                  # "structure" | "fixed:<words>"
    top_n: int                     # candidates per retriever
    fuse_pool: int                 # RRF pool size before re-rank
    top_k: int                     # sources kept for context
    dense_min: float               # refusal threshold when no re-ranker score
    rerank_min: float              # refusal threshold on re-ranker score
    context_budget_words: int
    reserved_share: float          # share of budget reserved for top-1 source
    stale_after_days: int
    reference_date: str
    per_type_pool: int = 0        # >0: keep top-k per source type before re-rank (hybrid only)
    authority_slot: bool = False  # manual/wiki source takes the first context slot when it passes
    generation: dict = field(default_factory=dict)
    router: dict = field(default_factory=dict)
    defenses: dict = field(default_factory=dict)

    @property
    def index_key(self) -> str:
        return f"{self.chunking.replace(':', '')}__{self.dense_model}"


def active_version() -> str:
    return (CONFIG_DIR / "active").read_text().strip()


def set_active_version(name: str) -> None:
    load_config(name)  # validate it exists
    (CONFIG_DIR / "active").write_text(name + "\n")


def load_config(name: str | None = None, overrides: dict | None = None) -> VersionConfig:
    name = name or active_version()
    raw = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
    raw.update(overrides or {})
    return VersionConfig(**raw)
