import sqlite3
from dataclasses import replace

import pytest

from opensourcepilot import storage
from opensourcepilot.models import Issue, Repo, ScoredIssue, SkippedIssue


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
    assert {"issues", "scores", "scan_runs", "feedback", "repos", "skipped_issues"} <= names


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


def test_find_issue_by_repo_and_number_ignores_case(conn):
    storage.upsert_issue(conn, make_issue())
    assert storage.find_issue(conn, "Octo/Repo", 7).github_id == 111
    assert storage.find_issue(conn, "octo/repo", 8) is None


def test_known_issue_ids(conn):
    storage.upsert_issue(conn, make_issue(github_id=1))
    storage.upsert_issue(conn, make_issue(github_id=2))
    assert storage.known_issue_ids(conn) == {1, 2}


def test_repo_upsert_and_get(conn):
    storage.upsert_repo(conn, Repo("octo/repo", 10, "2026-12-01T00:00:00Z", False))
    storage.upsert_repo(conn, Repo("octo/repo", 25, None, True))
    assert storage.get_repo(conn, "octo/repo") == Repo("octo/repo", 25, None, True)
    assert count(conn, "repos") == 1
    assert storage.get_repo(conn, "nobody/here") is None


def test_top_scores_uses_latest_run_and_open_issues_only(conn):
    good, closed = make_issue(github_id=1), make_issue(github_id=2, state="closed")
    other = make_issue(github_id=3)
    for issue in (good, closed, other):
        storage.upsert_issue(conn, issue)
    run1 = storage.start_scan_run(conn)
    storage.save_score(conn, ScoredIssue(good, 0.9, "rule_baseline_v1"), run1.id)
    storage.save_score(conn, ScoredIssue(closed, 0.95, "rule_baseline_v1"), run1.id)
    storage.save_score(conn, ScoredIssue(other, 0.5, "rule_baseline_v1"), run1.id)
    storage.save_score(conn, ScoredIssue(other, 0.99, "lgbm_v1"), run1.id)  # other model
    run2 = storage.start_scan_run(conn)
    storage.save_score(conn, ScoredIssue(good, 0.3, "rule_baseline_v1"), run2.id)

    ranked = storage.top_scores(conn, "rule_baseline_v1")
    assert [(r["issue"].github_id, r["score"]) for r in ranked] == [(3, 0.5), (1, 0.3)]
    assert storage.latest_score(conn, 1, "rule_baseline_v1")["score"] == 0.3


def test_skips_and_stats(conn):
    storage.upsert_issue(conn, make_issue())
    run = storage.start_scan_run(conn)
    storage.save_score(conn, ScoredIssue(make_issue(), 0.8, "rule_baseline_v1"), run.id)
    storage.save_skips(
        conn,
        [
            SkippedIssue(5, "a/b", 1, "t", "too_old", "opened 100 days ago"),
            SkippedIssue(6, "a/b", 2, "t", "too_old"),
            SkippedIssue(7, "a/b", 3, "t", "pull_request"),
        ],
        run.id,
    )
    storage.finish_scan_run(conn, run)

    stats = storage.get_stats(conn, "rule_baseline_v1")
    assert stats["issues"] == 1 and stats["scored_issues"] == 1
    assert stats["score_median"] == 0.8
    assert stats["last_run"]["status"] == "ok"
    assert stats["last_run_skips"] == {"too_old": 2, "pull_request": 1}


def test_stats_on_empty_database(conn):
    stats = storage.get_stats(conn, "rule_baseline_v1")
    assert stats["issues"] == 0
    assert stats["last_run"] is None
    assert stats["score_median"] is None
