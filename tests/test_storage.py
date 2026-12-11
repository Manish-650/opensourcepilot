import sqlite3
from dataclasses import replace

import pytest

from opensourcepilot import storage
from opensourcepilot.models import Issue, ScoredIssue


def make_issue(**overrides) -> Issue:
    issue = Issue(
        github_id=111,
        repo_full_name="octo/repo",
        number=7,
        title="Fix typo in README",
        body="There is a typo.",
        labels=["good first issue"],
        html_url="https://github.com/octo/repo/issues/7",
        state="open",
        created_at="2026-12-01T00:00:00Z",
        updated_at="2026-12-01T00:00:00Z",
    )
    return replace(issue, **overrides)


@pytest.fixture
def conn(db_path):
    connection = storage.connect(db_path)
    yield connection
    connection.close()


def count(conn, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_connect_creates_all_tables(conn):
    names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"issues", "scores", "scan_runs", "feedback"} <= names


def test_upsert_same_issue_twice_keeps_one_row(conn):
    storage.upsert_issue(conn, make_issue())
    storage.upsert_issue(conn, make_issue(title="Fix typo (updated)", labels=["bug"]))

    assert count(conn, "issues") == 1
    stored = storage.get_issue(conn, 111)
    assert stored.title == "Fix typo (updated)"
    assert stored.labels == ["bug"]


def test_upsert_keeps_first_seen_at(conn, monkeypatch):
    monkeypatch.setattr(storage, "utc_now", lambda: "2026-12-01T00:00:00Z")
    storage.upsert_issue(conn, make_issue())
    monkeypatch.setattr(storage, "utc_now", lambda: "2026-12-05T00:00:00Z")
    storage.upsert_issue(conn, make_issue())

    row = conn.execute("SELECT first_seen_at, last_seen_at FROM issues").fetchone()
    assert row["first_seen_at"] == "2026-12-01T00:00:00Z"
    assert row["last_seen_at"] == "2026-12-05T00:00:00Z"


def test_different_issues_are_separate_rows(conn):
    storage.upsert_issue(conn, make_issue(github_id=1))
    storage.upsert_issue(conn, make_issue(github_id=2))
    assert count(conn, "issues") == 2


def test_scores_keep_history_across_runs(conn):
    issue = make_issue()
    storage.upsert_issue(conn, issue)
    run1 = storage.start_scan_run(conn)
    storage.save_score(conn, ScoredIssue(issue, 0.4, "rule_baseline", ["has label"]), run1.id)
    run2 = storage.start_scan_run(conn)
    storage.save_score(conn, ScoredIssue(issue, 0.6, "rule_baseline"), run2.id)

    history = storage.score_history(conn, issue.github_id)
    assert [h["score"] for h in history] == [0.4, 0.6]
    assert history[0]["reasons"] == ["has label"]


def test_same_run_rescoring_does_not_duplicate(conn):
    issue = make_issue()
    storage.upsert_issue(conn, issue)
    run = storage.start_scan_run(conn)
    storage.save_score(conn, ScoredIssue(issue, 0.4, "rule_baseline"), run.id)
    storage.save_score(conn, ScoredIssue(issue, 0.9, "rule_baseline"), run.id)

    assert count(conn, "scores") == 1
    assert storage.score_history(conn, issue.github_id)[0]["score"] == 0.9


def test_two_models_same_run_are_both_kept(conn):
    issue = make_issue()
    storage.upsert_issue(conn, issue)
    run = storage.start_scan_run(conn)
    storage.save_score(conn, ScoredIssue(issue, 0.4, "rule_baseline"), run.id)
    storage.save_score(conn, ScoredIssue(issue, 0.7, "lgbm_v1"), run.id)
    assert count(conn, "scores") == 2


def test_finish_scan_run_saves_status_and_warnings(conn):
    run = storage.start_scan_run(conn)
    run.issues_seen = 5
    run.warnings.append("rate limited")
    storage.finish_scan_run(conn, run, status="rate_limited")

    row = conn.execute("SELECT * FROM scan_runs WHERE id = ?", (run.id,)).fetchone()
    assert row["status"] == "rate_limited"
    assert row["issues_seen"] == 5
    assert row["warnings"] == '["rate limited"]'
    assert row["finished_at"] is not None


def test_feedback_is_saved(conn):
    storage.upsert_issue(conn, make_issue())
    storage.add_feedback(conn, 111, "useful", "clear repro steps")
    row = conn.execute("SELECT label, note FROM feedback").fetchone()
    assert (row["label"], row["note"]) == ("useful", "clear repro steps")


def test_foreign_keys_are_enforced(conn):
    with pytest.raises(sqlite3.IntegrityError):
        storage.add_feedback(conn, 999, "useful")  # no such issue
