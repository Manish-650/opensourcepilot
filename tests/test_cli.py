"""CLI tests: run main() like a user would, against the fake GitHub API and a temp DB."""

import sqlite3

import httpx
import pytest

from conftest import SCAN_NOW
from opensourcepilot.cli import main, safe_text


@pytest.fixture
def config_file(tmp_path):
    """A config that keeps the database and cache inside the test's temp folder."""
    path = tmp_path / "config.yaml"
    path.write_text(f"db_path: {tmp_path / 'test.db'}\ncache_dir: {tmp_path / 'cache'}\n")
    return path


@pytest.fixture
def run(config_file, capsys):
    """run("top", "--limit", "1") -> (exit_code, stdout, stderr)"""

    def _run(*argv):
        code = main(["--config", str(config_file), *argv], now=SCAN_NOW)
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return _run


# --- scan ---------------------------------------------------------------------------


def test_scan_reports_counts_reasons_and_top(mock_github, run):
    code, out, _ = run("scan")
    assert code == 0
    assert "Heuristic baseline" in out
    assert "GitHub token: not set" in out
    assert "Search queries (4):" in out
    assert "Network requests: 4 search, 7 total" in out
    assert "Kept and scored: 3 issue(s)" in out
    assert "Skipped: 7 issue(s)" in out
    for reason in ("pull_request", "not_open", "too_old", "body_too_short", "repo_archived"):
        assert reason in out
    assert "Duplicates across queries (counted once): 1" in out
    assert "Status: ok" in out
    # best issue first in the top-5 table
    assert out.index("octo/ml-lib#42") < out.index("nlp/tok#5")


def test_scan_verbose_lists_each_skip(mock_github, run):
    _, out, _ = run("scan", "--verbose")
    assert "Skipped issues:" in out
    assert "octo/ml-lib#43" in out and "search result is a pull request" in out
    assert "body has 7 chars (min 80)" in out


def test_second_scan_skips_stored_issues_and_uses_cache(mock_github, run):
    run("scan")
    code, out, _ = run("scan")
    assert code == 0
    assert "Kept and scored: 0 issue(s)" in out
    assert "already_in_db" in out
    assert "Network requests: 0 search, 0 total" in out  # all answered from the cache


def test_token_is_used_but_never_printed_or_stored(mock_github, run, monkeypatch, tmp_path):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_secret_value")
    _, out, err = run("scan")
    assert "GitHub token: found" in out
    assert "ghp_test_secret_value" not in out + err
    assert mock_github["search"].calls[0].request.headers["Authorization"].endswith("secret_value")
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert b"ghp_test_secret_value" not in path.read_bytes()


def test_scan_stopped_by_rate_limit_exits_3_and_records_it(respx_mock, run, tmp_path):
    respx_mock.get("https://api.github.com/search/issues").mock(
        return_value=httpx.Response(403, headers={"Retry-After": "3600"})
    )
    code, out, _ = run("scan")
    assert code == 3
    assert "Status: rate_limited" in out
    _, stats_out, _ = run("stats")
    assert "status rate_limited" in stats_out


def test_scan_http_error_exits_3(respx_mock, run):
    respx_mock.get("https://api.github.com/search/issues").mock(return_value=httpx.Response(500))
    code, out, _ = run("scan")
    assert code == 3
    assert "Status: failed" in out


def test_archived_repo_issue_is_not_stored(mock_github, run, tmp_path):
    run("scan")
    conn = sqlite3.connect(tmp_path / "test.db")
    ids = {row[0] for row in conn.execute("SELECT github_id FROM issues")}
    conn.close()
    assert ids == {1001, 1007, 1009}  # 1008 is in an archived repo


# --- top ------------------------------------------------------------------------------


def test_top_ranks_best_first(mock_github, run):
    run("scan")
    code, out, _ = run("top")
    assert code == 0
    lines = [line for line in out.splitlines() if "#" in line and line.strip()[:1].isdigit()]
    assert [line.split()[2] for line in lines] == ["octo/ml-lib#42", "octo/ml-lib#44", "nlp/tok#5"]
    assert "Heuristic baseline" in out


def test_top_limit(mock_github, run):
    run("scan")
    _, out, _ = run("top", "--limit", "1")
    assert "octo/ml-lib#42" in out
    assert "octo/ml-lib#44" not in out
    assert "Showing 1 of 3" in out


def test_top_hides_issues_below_threshold(mock_github, run, config_file):
    run("scan")
    config_file.write_text(config_file.read_text() + "score_threshold: 0.6\n")
    _, out, _ = run("top")
    assert "nlp/tok#5" not in out  # scores 54
    assert "1 below the threshold hidden" in out


def test_top_without_database_is_a_helpful_error(run, tmp_path):
    code, out, err = run("top")
    assert code == 1
    assert "No database" in err and "scan" in err
    assert not (tmp_path / "test.db").exists()  # read commands never create one


@pytest.mark.parametrize("bad", ["0", "-3", "ten"])
def test_top_rejects_bad_limit(run, bad):
    with pytest.raises(SystemExit) as exit_info:
        run("top", "--limit", bad)
    assert exit_info.value.code == 2


# --- stats ------------------------------------------------------------------------------


def test_stats_after_scan(mock_github, run):
    run("scan")
    code, out, _ = run("stats")
    assert code == 0
    assert "Issues stored: 3 (3 open)" in out
    assert "Scan runs: 1" in out
    assert "min 54, median 72, max 100" in out
    assert "repo_archived" in out


# --- explain ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ref", ["1001", "octo/ml-lib#42", "OCTO/ML-LIB#42", "https://github.com/octo/ml-lib/issues/42"]
)
def test_explain_accepts_id_ref_or_url(mock_github, run, ref):
    run("scan")
    code, out, _ = run("explain", ref)
    assert code == 0
    assert "octo/ml-lib#42" in out
    assert "Score: 100/100 from rule_baseline_v1" in out
    for component in ("topic", "labels", "clarity", "recency", "repo_activity", "scope"):
        assert f" {component}: " in out
    assert "Heuristic baseline" in out


def test_explain_unknown_issue_exits_1(mock_github, run):
    run("scan")
    code, _, err = run("explain", "octo/ml-lib#999")
    assert code == 1
    assert "not in the database" in err


def test_explain_garbage_ref_exits_2(mock_github, run):
    run("scan")
    code, _, err = run("explain", "not an issue")
    assert code == 2
    assert "owner/repo#123" in err


# --- config and output safety ---------------------------------------------------------------


def test_bad_config_exits_2(run, config_file):
    config_file.write_text("score_treshold: 0.5\n")
    code, _, err = run("stats")
    assert code == 2
    assert "unknown setting" in err


def test_safe_text_strips_terminal_escapes_and_newlines():
    assert safe_text("\x1b[31mred\x1b[0m title\nnext line") == "[31mred[0m title next line"
    assert safe_text("a" * 10, max_len=5) == "aaaa…"
