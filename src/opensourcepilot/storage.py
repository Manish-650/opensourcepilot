"""SQLite storage using the standard-library sqlite3 module and plain SQL.

Tables:
  issues     one row per GitHub issue (github_id is the primary key, so no duplicates)
  scan_runs  one row per scan, with its status and any warnings
  scores     one row per (issue, run, model): keeps score history across runs
  feedback   the owner's judgement of an issue, for later training/evaluation

Lists (labels, reasons, warnings) are stored as JSON text to keep the schema simple.
"""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from opensourcepilot.models import Issue, ScanRun, ScoredIssue

SCHEMA = """
CREATE TABLE IF NOT EXISTS issues (
    github_id      INTEGER PRIMARY KEY,
    repo_full_name TEXT NOT NULL,
    number         INTEGER NOT NULL,
    title          TEXT NOT NULL,
    body           TEXT NOT NULL,
    labels         TEXT NOT NULL,      -- JSON list of strings
    html_url       TEXT NOT NULL,
    state          TEXT NOT NULL,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    first_seen_at  TEXT NOT NULL,      -- when we first stored it; never changes
    last_seen_at   TEXT NOT NULL       -- refreshed on every upsert
);

CREATE TABLE IF NOT EXISTS scan_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    status      TEXT NOT NULL,
    issues_seen INTEGER NOT NULL DEFAULT 0,
    warnings    TEXT NOT NULL DEFAULT '[]'   -- JSON list of strings
);

CREATE TABLE IF NOT EXISTS scores (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_github_id INTEGER NOT NULL REFERENCES issues(github_id),
    scan_run_id     INTEGER NOT NULL REFERENCES scan_runs(id),
    model_name      TEXT NOT NULL,
    score           REAL NOT NULL,
    reasons         TEXT NOT NULL DEFAULT '[]',  -- JSON list of strings
    created_at      TEXT NOT NULL,
    UNIQUE (issue_github_id, scan_run_id, model_name)
);

CREATE TABLE IF NOT EXISTS feedback (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_github_id INTEGER NOT NULL REFERENCES issues(github_id),
    label           TEXT NOT NULL,   -- e.g. "useful", "not_useful", "merged"
    note            TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL
);
"""


def utc_now() -> str:
    """Current UTC time as an ISO string like GitHub's: 2026-12-11T04:00:00Z."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open (creating if needed) the database and make sure all tables exist."""
    if str(db_path) != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["title"]
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite leaves FK checks off by default
    conn.executescript(SCHEMA)
    return conn


# --- issues ---------------------------------------------------------------


def upsert_issue(conn: sqlite3.Connection, issue: Issue) -> None:
    """Insert the issue, or update it if this github_id is already stored.

    ON CONFLICT makes duplicates impossible: the same issue seen in many scans stays
    one row. first_seen_at is only set on the first insert.
    """
    now = utc_now()
    conn.execute(
        """
        INSERT INTO issues (github_id, repo_full_name, number, title, body, labels,
                            html_url, state, created_at, updated_at, first_seen_at, last_seen_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(github_id) DO UPDATE SET
            repo_full_name = excluded.repo_full_name,
            number         = excluded.number,
            title          = excluded.title,
            body           = excluded.body,
            labels         = excluded.labels,
            html_url       = excluded.html_url,
            state          = excluded.state,
            updated_at     = excluded.updated_at,
            last_seen_at   = excluded.last_seen_at
        """,
        (
            issue.github_id,
            issue.repo_full_name,
            issue.number,
            issue.title,
            issue.body,
            json.dumps(issue.labels),
            issue.html_url,
            issue.state,
            issue.created_at,
            issue.updated_at,
            now,
            now,
        ),
    )
    conn.commit()


def get_issue(conn: sqlite3.Connection, github_id: int) -> Issue | None:
    row = conn.execute("SELECT * FROM issues WHERE github_id = ?", (github_id,)).fetchone()
    if row is None:
        return None
    return Issue(
        github_id=row["github_id"],
        repo_full_name=row["repo_full_name"],
        number=row["number"],
        title=row["title"],
        body=row["body"],
        labels=json.loads(row["labels"]),
        html_url=row["html_url"],
        state=row["state"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


# --- scan runs ------------------------------------------------------------


def start_scan_run(conn: sqlite3.Connection) -> ScanRun:
    """Record that a scan has started and return it with its database id."""
    run = ScanRun(started_at=utc_now())
    cursor = conn.execute(
        "INSERT INTO scan_runs (started_at, status) VALUES (?, ?)",
        (run.started_at, run.status),
    )
    conn.commit()
    run.id = cursor.lastrowid
    return run


def finish_scan_run(conn: sqlite3.Connection, run: ScanRun, status: str = "ok") -> None:
    """Mark a scan as finished, saving its final status, count and warnings."""
    run.finished_at = utc_now()
    run.status = status
    conn.execute(
        """
        UPDATE scan_runs SET finished_at = ?, status = ?, issues_seen = ?, warnings = ?
        WHERE id = ?
        """,
        (run.finished_at, run.status, run.issues_seen, json.dumps(run.warnings), run.id),
    )
    conn.commit()


# --- scores ---------------------------------------------------------------


def save_score(conn: sqlite3.Connection, scored: ScoredIssue, scan_run_id: int) -> None:
    """Store a score for this run. Re-saving in the same run overwrites, never duplicates.

    Scores from different runs are separate rows, so history is kept.
    """
    conn.execute(
        """
        INSERT INTO scores (issue_github_id, scan_run_id, model_name, score, reasons, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(issue_github_id, scan_run_id, model_name) DO UPDATE SET
            score   = excluded.score,
            reasons = excluded.reasons
        """,
        (
            scored.issue.github_id,
            scan_run_id,
            scored.model_name,
            scored.score,
            json.dumps(scored.reasons),
            utc_now(),
        ),
    )
    conn.commit()


def score_history(conn: sqlite3.Connection, github_id: int) -> list[dict]:
    """All stored scores for one issue, oldest run first."""
    rows = conn.execute(
        """
        SELECT scan_run_id, model_name, score, reasons, created_at
        FROM scores WHERE issue_github_id = ?
        ORDER BY scan_run_id, model_name
        """,
        (github_id,),
    ).fetchall()
    return [{**dict(row), "reasons": json.loads(row["reasons"])} for row in rows]


# --- feedback -------------------------------------------------------------


def add_feedback(conn: sqlite3.Connection, github_id: int, label: str, note: str = "") -> None:
    conn.execute(
        "INSERT INTO feedback (issue_github_id, label, note, created_at) VALUES (?, ?, ?, ?)",
        (github_id, label, note, utc_now()),
    )
    conn.commit()
