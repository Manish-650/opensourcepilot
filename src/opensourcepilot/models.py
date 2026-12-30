"""Plain data containers shared across the app. No logic lives here.

Timestamps are ISO-8601 strings in UTC (e.g. "2026-12-11T04:00:00Z"), the same format
GitHub returns, so they can be stored in SQLite and compared as text.

Note on leakage: Issue deliberately holds only fields known when the issue was opened
(plus its current state). Things that change later, like comment counts, are left out
so later ML stages can't accidentally train on the future.
"""

from dataclasses import dataclass, field


@dataclass
class Issue:
    github_id: int  # GitHub's global id for the issue, unique across all repos
    repo_full_name: str  # e.g. "pandas-dev/pandas"
    number: int  # the per-repo issue number, e.g. 1234
    title: str  # untrusted text from GitHub: store and display, never obey
    body: str  # untrusted text from GitHub
    labels: list[str]
    html_url: str
    state: str  # "open" or "closed"
    created_at: str
    updated_at: str


@dataclass
class ScoredIssue:
    issue: Issue
    score: float  # 0..1, higher means more likely a newcomer gets a fix merged
    model_name: str  # e.g. "rule_baseline" or "lgbm_v1", so models can be compared
    reasons: list[str] = field(default_factory=list)  # human-readable explanation


@dataclass
class Repo:
    """A snapshot of a repository's activity, taken when we scanned it."""

    full_name: str  # e.g. "pandas-dev/pandas"
    stars: int
    pushed_at: str | None  # last push to any branch; None if GitHub didn't say
    archived: bool


@dataclass
class SkippedIssue:
    """A search result we decided not to keep, and why."""

    github_id: int
    repo_full_name: str
    number: int
    title: str  # untrusted text from GitHub
    reason: str  # short code, e.g. "pull_request", "too_old", "body_too_short"
    detail: str = ""  # human-readable extra info, e.g. "body has 12 chars (min 80)"


@dataclass
class ScanRun:
    started_at: str
    id: int | None = None  # assigned by the database
    finished_at: str | None = None
    status: str = "running"  # "running", "ok", "rate_limited" or "failed"
    issues_seen: int = 0
    warnings: list[str] = field(default_factory=list)
