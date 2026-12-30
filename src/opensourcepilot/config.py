"""Load app settings from config/config.yaml, falling back to sensible defaults.

Design: one dataclass holds every setting with its default. The YAML file only needs to
list the values you want to change. Unknown keys are rejected so a typo like
`score_treshold` fails loudly instead of being silently ignored.
"""

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path("config/config.yaml")

# The baseline scorer's components. Their weights must sum to 100, so the maximum score is 100.
WEIGHT_KEYS = ("topic", "labels", "clarity", "recency", "repo_activity", "scope")


def _default_topics() -> list[str]:
    return [
        "machine learning",
        "deep learning",
        "nlp",
        "computer vision",
        "mlops",
        "data science",
        "pytorch",
        "tensorflow",
        "scikit-learn",
    ]


def _default_topic_keywords() -> list[str]:
    return [
        "torch",
        "model",
        "training",
        "dataset",
        "transformer",
        "embedding",
        "neural",
        "inference",
        "tokenizer",
        "classifier",
    ]


def _default_weights() -> dict[str, int]:
    return {
        "topic": 20,
        "labels": 20,
        "clarity": 20,
        "recency": 15,
        "repo_activity": 15,
        "scope": 10,
    }


@dataclass
class AppConfig:
    # Free-text search phrases for AI/ML issues. Also count towards topic relevance.
    search_topics: list[str] = field(default_factory=_default_topics)
    # Extra words that count towards topic relevance (scoring only, not searched).
    topic_keywords: list[str] = field(default_factory=_default_topic_keywords)
    # Repository language used in the search query.
    language: str = "python"
    # Issue labels that signal newcomer-friendly work. One search runs per label.
    labels: list[str] = field(default_factory=lambda: ["good first issue", "help wanted"])
    # Labels that earn full label points in the baseline; other `labels` earn half.
    strong_labels: list[str] = field(
        default_factory=lambda: ["good first issue", "first-timers-only", "beginner", "easy"]
    )
    # Ignore issues opened more than this many days ago.
    max_issue_age_days: int = 90
    # Skip issues whose body has fewer characters than this.
    min_body_chars: int = 80
    # Pages (of 100 results) fetched per search query. Keeps search requests low.
    search_max_pages: int = 2
    # Show at most this many issues per daily run.
    daily_result_limit: int = 20
    # Only report issues scoring at or above this value (scores are 0..1).
    score_threshold: float = 0.5
    # Points per baseline component; must sum to 100.
    baseline_weights: dict[str, int] = field(default_factory=_default_weights)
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


def _is_number(value) -> bool:
    # bool is a subclass of int in Python, so exclude it explicitly
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate(config: AppConfig) -> None:
    """Raise ValueError if any setting has the wrong type or an impossible value."""
    for name in ("search_topics", "topic_keywords", "labels", "strong_labels"):
        value = getattr(config, name)
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{name} must be a list of strings")

    if not config.search_topics:
        raise ValueError("search_topics must not be empty")
    if not config.labels:
        raise ValueError("labels must not be empty")

    if not isinstance(config.language, str) or not config.language.strip():
        raise ValueError("language must be a non-empty string")

    for name in ("max_issue_age_days", "min_body_chars", "search_max_pages", "daily_result_limit"):
        value = getattr(config, name)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")

    threshold = config.score_threshold
    if not _is_number(threshold):
        raise ValueError(f"score_threshold must be a number, got {threshold!r}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"score_threshold must be between 0 and 1, got {threshold}")
    config.score_threshold = float(threshold)

    _validate_weights(config.baseline_weights)

    for name in ("cache_dir", "db_path"):
        if not isinstance(getattr(config, name), str):
            raise ValueError(f"{name} must be a string path")


def _validate_weights(weights) -> None:
    if not isinstance(weights, dict):
        raise ValueError("baseline_weights must be a mapping of component: points")
    if set(weights) != set(WEIGHT_KEYS):
        raise ValueError(f"baseline_weights must have exactly these keys: {', '.join(WEIGHT_KEYS)}")
    for key, value in weights.items():
        # Whole numbers only: then each component's rounded points can never push the
        # total above 100.
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"baseline_weights.{key} must be a whole number >= 0, got {value!r}")
    total = sum(weights.values())
    if total != 100:
        raise ValueError(f"baseline_weights must sum to 100, got {total}")
