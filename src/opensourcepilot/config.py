"""Load app settings from config/config.yaml, falling back to sensible defaults.

Design: one dataclass holds every setting with its default. The YAML file only needs to
list the values you want to change. Unknown keys are rejected so a typo like
`score_treshold` fails loudly instead of being silently ignored.
"""

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("config/config.yaml")


@dataclass
class AppConfig:
    # Topics used later (Stage 2) to find candidate repositories.
    search_topics: list[str] = field(default_factory=lambda: ["python", "machine-learning"])
    # Issue labels that signal newcomer-friendly work.
    labels: list[str] = field(default_factory=lambda: ["good first issue", "help wanted"])
    # Ignore issues opened more than this many days ago.
    max_issue_age_days: int = 90
    # Show at most this many issues per daily run.
    daily_result_limit: int = 20
    # Only report issues scoring at or above this value (scores are 0..1).
    score_threshold: float = 0.5
    # Where the GitHub client stores cached JSON responses.
    cache_dir: str = "data/cache"
    # SQLite database file.
    db_path: str = "data/opensourcepilot.db"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Read the YAML file at `path` and return a validated AppConfig.

    A missing file is not an error: every setting has a default.
    """
    path = Path(path)
    if not path.exists():
        config = AppConfig()
        _validate(config)
        return config

    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}  # an empty file loads as None

    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level must be a mapping of setting: value")

    allowed = {f.name for f in fields(AppConfig)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"{path}: unknown setting(s): {', '.join(sorted(unknown))}")

    config = AppConfig(**raw)
    _validate(config)
    return config


def _validate(config: AppConfig) -> None:
    """Raise ValueError if any setting has the wrong type or an impossible value."""
    for name in ("search_topics", "labels"):
        value = getattr(config, name)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{name} must be a list of strings")

    for name in ("max_issue_age_days", "daily_result_limit"):
        value = getattr(config, name)
        # bool is a subclass of int in Python, so exclude it explicitly
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")

    threshold = config.score_threshold
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ValueError(f"score_threshold must be a number, got {threshold!r}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"score_threshold must be between 0 and 1, got {threshold}")
    config.score_threshold = float(threshold)

    for name in ("cache_dir", "db_path"):
        if not isinstance(getattr(config, name), str):
            raise ValueError(f"{name} must be a string path")
