from pathlib import Path

import pytest

from opensourcepilot.config import AppConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_missing_file_gives_defaults(tmp_path):
    config = load_config(tmp_path / "does-not-exist.yaml")
    assert config == AppConfig()
    assert "good first issue" in config.labels
    assert config.score_threshold == 0.5


def test_empty_file_gives_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("")
    assert load_config(path) == AppConfig()


def test_yaml_overrides_only_given_keys(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("max_issue_age_days: 30\nlabels: [bug]\nscore_threshold: 0.7\n")
    config = load_config(path)
    assert config.max_issue_age_days == 30
    assert config.labels == ["bug"]
    assert config.score_threshold == 0.7
    # untouched keys keep their defaults
    assert config.daily_result_limit == AppConfig().daily_result_limit


def test_unknown_key_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("score_treshold: 0.7\n")  # typo on purpose
    with pytest.raises(ValueError, match="unknown setting"):
        load_config(path)


@pytest.mark.parametrize(
    "line",
    [
        "score_threshold: 1.5",
        "score_threshold: -0.1",
        "score_threshold: high",
        "max_issue_age_days: 0",
        "daily_result_limit: -5",
        "daily_result_limit: true",
        "labels: good first issue",  # a string, not a list
        "labels: []",
        "search_max_pages: 0",
        "min_body_chars: -1",
        "language: ''",
    ],
)
def test_invalid_values_are_rejected(tmp_path, line):
    path = tmp_path / "config.yaml"
    path.write_text(line + "\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_shipped_config_file_is_valid():
    config = load_config(REPO_ROOT / "config" / "config.yaml")
    assert config == AppConfig()  # the committed file documents the defaults


WEIGHTS_OK = "topic: 20, labels: 20, clarity: 20, recency: 15, repo_activity: 15, scope: 10"


def test_weights_can_be_changed(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "baseline_weights: {topic: 50, labels: 50, clarity: 0, recency: 0, "
        "repo_activity: 0, scope: 0}\n"
    )
    assert load_config(path).baseline_weights["topic"] == 50


@pytest.mark.parametrize(
    "weights, message",
    [
        (WEIGHTS_OK.replace("scope: 10", "scope: 11"), "sum to 100"),
        (WEIGHTS_OK.replace(", scope: 10", ""), "exactly these keys"),
        (WEIGHTS_OK + ", popularity: 0", "exactly these keys"),
        (WEIGHTS_OK.replace("scope: 10", "scope: -10").replace("topic: 20", "topic: 40"), ">= 0"),
        (
            WEIGHTS_OK.replace("scope: 10", "scope: 9.5").replace("topic: 20", "topic: 20.5"),
            "whole",
        ),
    ],
)
def test_bad_weights_are_rejected(tmp_path, weights, message):
    path = tmp_path / "config.yaml"
    path.write_text(f"baseline_weights: {{{weights}}}\n")
    with pytest.raises(ValueError, match=message):
        load_config(path)
