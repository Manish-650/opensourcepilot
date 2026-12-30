"""Heuristic baseline scorer: transparent hand-written rules, NOT a trained model.

It gives each issue 0-100 points from six components. Each component works out a
fraction between 0 and 1, which is multiplied by its weight from config
(`baseline_weights`, which sums to 100) and rounded to whole points:

  topic          does the text mention AI/ML keywords?
  labels         does it carry a beginner label ("good first issue" > "help wanted")?
  clarity        is the body long enough, with code blocks and reproduction steps?
  recency        how new is it? (fresh issues are less likely to be already taken)
  repo_activity  is the repo popular and still being pushed to?
  scope          does the title/labels hint at a small task (typo, docs) or a big one (refactor)?

Why a baseline: later ML models must beat it to be worth using (see CLAUDE.md).
Deterministic: the current time is passed in, so the same inputs always give the same score.

Leakage note: only the issue as opened (title, body, labels, created_at) and a repo snapshot
are used. Comment counts or later events are never used.
"""

import math
import re
from dataclasses import dataclass
from datetime import datetime

from opensourcepilot.config import AppConfig
from opensourcepilot.discovery import parse_github_time
from opensourcepilot.models import Issue, Repo, ScoredIssue

MODEL_NAME = "rule_baseline_v1"
DISCLAIMER = "Heuristic baseline (hand-written rules, not a trained model)"

# --- clarity ---
LONG_BODY_CHARS = 300  # a body this long usually explains the problem properly
CODE_BLOCK = "```"  # Markdown fenced code block
REPRO_PATTERNS = [
    r"steps to reproduce",
    r"to reproduce",
    r"expected (behaviou?r|result|output)",
    r"actual (behaviou?r|result|output)",
    r"^\s*1[.)]\s+\S",  # a numbered list ("1. do this") on its own line
]

# --- topic ---
TOPIC_HITS_FOR_FULL_POINTS = 3

# --- repo activity ---
STARS_FOR_FULL_POINTS = 10_000  # stars use a log scale: 10 -> 1/4, 100 -> 1/2, 10k -> full
RECENT_PUSH_DAYS = 30
SOMEWHAT_RECENT_PUSH_DAYS = 90

# --- scope (matched in the title and labels only; bodies mention too many things) ---
SMALL_SCOPE_HINTS = [
    "typo",
    "docs",
    "documentation",
    "docstring",
    "readme",
    "example",
    "test",
    "error message",
    "warning",
]
LARGE_SCOPE_HINTS = [
    "refactor",
    "redesign",
    "rewrite",
    "architecture",
    "rfc",
    "proposal",
    "breaking change",
    "roadmap",
    "epic",
]


@dataclass
class Component:
    name: str  # one of config.WEIGHT_KEYS
    points: int  # what this component contributed to the total
    weight: int  # the most it could have contributed
    why: str  # human-readable explanation

    def as_reason(self) -> str:
        return f"+{self.points}/{self.weight} {self.name}: {self.why}"


def normalise_label(label: str) -> str:
    """'Good-First-Issue' and 'good_first_issue' both become 'good first issue'."""
    return " ".join(label.lower().replace("-", " ").replace("_", " ").split())


def find_keywords(text: str, keywords: list[str]) -> list[str]:
    """Keywords found in `text` as whole words (an optional plural 's' is allowed).

    'model' matches "model" and "models" but not "remodel" or "modeling".
    """
    text = text.lower()
    found = []
    for keyword in keywords:
        pattern = r"(?<![a-z0-9])" + re.escape(keyword.lower()) + r"s?(?![a-z0-9])"
        if re.search(pattern, text) and keyword.lower() not in found:
            found.append(keyword.lower())
    return found


def _days_between(earlier: str, now: datetime) -> float:
    return (now - parse_github_time(earlier)).total_seconds() / 86400


# --- the six components: each returns (fraction 0..1, explanation) ---------


def topic_fraction(issue: Issue, config: AppConfig) -> tuple[float, str]:
    keywords = config.search_topics + config.topic_keywords
    hits = find_keywords(issue.title + "\n" + issue.body, keywords)
    if not hits:
        return 0.0, "no AI/ML keywords found"
    shown = ", ".join(f"'{h}'" for h in hits[:5])
    fraction = min(1.0, len(hits) / TOPIC_HITS_FOR_FULL_POINTS)
    return fraction, f"{len(hits)} AI/ML keyword(s): {shown}"


def labels_fraction(issue: Issue, config: AppConfig) -> tuple[float, str]:
    issue_labels = {normalise_label(label) for label in issue.labels}
    for strong in config.strong_labels:
        if normalise_label(strong) in issue_labels:
            return 1.0, f"has strong beginner label '{strong}'"
    for label in config.labels:
        if normalise_label(label) in issue_labels:
            return 0.5, f"has beginner-friendly label '{label}'"
    return 0.0, "no beginner label"


def clarity_fraction(issue: Issue, config: AppConfig) -> tuple[float, str]:
    body = issue.body
    fraction = 0.0
    notes = []
    length = len(body.strip())
    if length >= LONG_BODY_CHARS:
        fraction += 0.4
        notes.append(f"detailed body ({length} chars)")
    elif length >= config.min_body_chars:
        fraction += 0.2
        notes.append(f"short body ({length} chars)")
    else:
        notes.append(f"very short body ({length} chars)")
    if CODE_BLOCK in body:
        fraction += 0.3
        notes.append("has code block")
    if any(re.search(p, body, re.IGNORECASE | re.MULTILINE) for p in REPRO_PATTERNS):
        fraction += 0.3
        notes.append("has reproduction steps")
    return min(1.0, fraction), ", ".join(notes)


def recency_fraction(issue: Issue, config: AppConfig, now: datetime) -> tuple[float, str]:
    age = max(0.0, _days_between(issue.created_at, now))
    fraction = max(0.0, 1.0 - age / config.max_issue_age_days)
    return fraction, f"opened {int(age)} day(s) ago (window {config.max_issue_age_days})"


def repo_activity_fraction(repo: Repo | None, now: datetime) -> tuple[float, str]:
    if repo is None:
        return 0.0, "repo info unavailable"
    stars_part = 0.5 * min(1.0, math.log10(repo.stars + 1) / math.log10(STARS_FOR_FULL_POINTS))
    if repo.pushed_at is None:
        push_part, push_note = 0.0, "last push unknown"
    else:
        days = max(0.0, _days_between(repo.pushed_at, now))
        if days <= RECENT_PUSH_DAYS:
            push_part = 0.5
        elif days <= SOMEWHAT_RECENT_PUSH_DAYS:
            push_part = 0.25
        else:
            push_part = 0.0
        push_note = f"last push {int(days)} day(s) ago"
    return stars_part + push_part, f"{repo.stars:,} stars, {push_note}"


def scope_fraction(issue: Issue) -> tuple[float, str]:
    text = issue.title + "\n" + "\n".join(issue.labels)
    small = find_keywords(text, SMALL_SCOPE_HINTS)
    large = find_keywords(text, LARGE_SCOPE_HINTS)
    fraction = min(1.0, max(0.0, 0.5 + 0.25 * len(small) - 0.25 * len(large)))
    notes = []
    if small:
        notes.append("small-task hints: " + ", ".join(f"'{h}'" for h in small))
    if large:
        notes.append("large-task hints: " + ", ".join(f"'{h}'" for h in large))
    return fraction, "; ".join(notes) or "no scope hints (neutral)"


# --- putting it together ---------------------------------------------------


def score_breakdown(
    issue: Issue, repo: Repo | None, config: AppConfig, now: datetime
) -> list[Component]:
    """Score each component. The points of all components add up to the total score."""
    fractions = {
        "topic": topic_fraction(issue, config),
        "labels": labels_fraction(issue, config),
        "clarity": clarity_fraction(issue, config),
        "recency": recency_fraction(issue, config, now),
        "repo_activity": repo_activity_fraction(repo, now),
        "scope": scope_fraction(issue),
    }
    components = []
    for name, (fraction, why) in fractions.items():
        weight = config.baseline_weights[name]
        components.append(Component(name, round(fraction * weight), weight, why))
    return components


def score_issue(issue: Issue, repo: Repo | None, config: AppConfig, now: datetime) -> ScoredIssue:
    """Score one issue 0-100. Stored as 0..1 (points / 100) so ML models can share the column."""
    components = score_breakdown(issue, repo, config, now)
    total = sum(c.points for c in components)
    return ScoredIssue(
        issue=issue,
        score=total / 100,
        model_name=MODEL_NAME,
        reasons=[c.as_reason() for c in components],
    )
