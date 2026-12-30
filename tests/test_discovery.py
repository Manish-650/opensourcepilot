"""Discovery tests: query building and filtering. GitHub is faked by `mock_github`."""

from datetime import UTC, datetime

import httpx
import pytest

from conftest import SCAN_NOW, load_fixture
from opensourcepilot.config import AppConfig
from opensourcepilot.discovery import (
    build_queries,
    check_item,
    discover,
    fetch_repos,
    repo_name_from_url,
)


def item(item_id: int) -> dict:
    """One raw search item from the fixture, by id."""
    return next(i for i in load_fixture()["search_page"]["items"] if i["id"] == item_id)


def reasons_by_id(result) -> dict[int, str]:
    return {s.github_id: s.reason for s in result.skipped}


# --- query building -----------------------------------------------------------


def test_queries_cover_every_label_and_topic_group():
    queries = build_queries(AppConfig(), SCAN_NOW)
    # 2 labels x 2 topic groups (9 topics, at most 6 per query)
    assert len(queries) == 4
    assert sum('label:"good first issue"' in q for q in queries) == 2
    assert sum('label:"help wanted"' in q for q in queries) == 2
    for topic in ('"machine learning"', "pytorch", '"scikit-learn"', "nlp"):
        assert any(topic in q for q in queries), topic


def test_queries_respect_github_limits():
    for query in build_queries(AppConfig(), SCAN_NOW):
        assert query.count(" OR ") <= 5  # GitHub allows at most 5 operators
        assert len(query) <= 256
        assert query.startswith("is:issue is:open language:python ")


def test_query_date_comes_from_max_age():
    config = AppConfig(max_issue_age_days=30)
    query = build_queries(config, datetime(2026, 12, 31, tzinfo=UTC))[0]
    assert "created:>=2026-12-01" in query


def test_overlong_query_is_a_clear_error():
    config = AppConfig(labels=["x" * 300])
    with pytest.raises(ValueError, match="GitHub max 256"):
        build_queries(config, SCAN_NOW)


# --- single-item checks ----------------------------------------------------------


def test_pull_requests_are_excluded():
    issue, skipped = check_item(item(1002), AppConfig(), set(), SCAN_NOW)
    assert issue is None
    assert skipped.reason == "pull_request"


def test_good_item_is_kept_with_parsed_fields():
    issue, skipped = check_item(item(1001), AppConfig(), set(), SCAN_NOW)
    assert skipped is None
    assert issue.repo_full_name == "octo/ml-lib"
    assert issue.number == 42
    assert issue.labels == ["good first issue", "documentation"]


@pytest.mark.parametrize(
    "item_id, reason, detail_part",
    [
        (1003, "not_open", "closed"),
        (1004, "too_old", "max 90"),
        (1005, "body_too_short", "0 chars"),  # null body
        (1006, "body_too_short", "7 chars"),
        (1010, "bad_repository_url", "not a GitHub repo URL"),
    ],
)
def test_skip_reasons_are_recorded(item_id, reason, detail_part):
    issue, skipped = check_item(item(item_id), AppConfig(), set(), SCAN_NOW)
    assert issue is None
    assert skipped.reason == reason
    assert detail_part in skipped.detail


def test_already_stored_issue_is_skipped():
    issue, skipped = check_item(item(1001), AppConfig(), {1001}, SCAN_NOW)
    assert issue is None
    assert skipped.reason == "already_in_db"


def test_missing_fields_are_skipped_not_crashing():
    broken = {"id": 5, "repository_url": "https://api.github.com/repos/a/b", "state": "open"}
    issue, skipped = check_item(broken, AppConfig(), set(), SCAN_NOW)
    assert issue is None
    assert skipped.reason == "malformed"


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://api.github.com/repos/octo/ml-lib", "octo/ml-lib"),
        ("https://evil.example/repos/octo/ml-lib", None),
        ("https://api.github.com/repos/octo/ml-lib/../../x", None),
        ("https://api.github.com/repos/onlyowner", None),
        (None, None),
    ],
)
def test_repo_name_from_url(url, expected):
    assert repo_name_from_url(url) == expected


# --- full discovery against the fake API ------------------------------------------


def test_discover_sorts_results_into_kept_and_skipped(mock_github, client):
    result = discover(client, AppConfig(), known_ids=set(), now=SCAN_NOW)

    assert sorted(i.github_id for i in result.issues) == [1001, 1007, 1008, 1009]
    assert reasons_by_id(result) == {
        1002: "pull_request",
        1003: "not_open",
        1004: "too_old",
        1005: "body_too_short",
        1006: "body_too_short",
        1010: "bad_repository_url",
    }
    assert result.duplicates == 1  # 1001 came back from a second query


def test_discover_keeps_search_requests_small(mock_github, client):
    result = discover(client, AppConfig(), known_ids=set(), now=SCAN_NOW)
    assert result.search_requests == 4  # one page per query; well under 30/minute
    assert mock_github["search"].call_count == 4


def test_discover_skips_known_ids(mock_github, client):
    result = discover(client, AppConfig(), known_ids={1001, 1009}, now=SCAN_NOW)
    assert sorted(i.github_id for i in result.issues) == [1007, 1008]
    assert reasons_by_id(result)[1009] == "already_in_db"


def test_discover_keeps_partial_results_on_rate_limit(respx_mock, client):
    first_page = load_fixture()["search_page"]
    respx_mock.get("https://api.github.com/search/issues").mock(
        side_effect=[
            httpx.Response(200, json=first_page),
            httpx.Response(403, headers={"Retry-After": "3600"}),  # too long to wait
        ]
    )
    result = discover(client, AppConfig(), known_ids=set(), now=SCAN_NOW)
    assert result.stopped_early is not None
    assert len(result.issues) == 4  # what the first query found is kept


# --- repos ------------------------------------------------------------------------


def test_fetch_repos_reads_activity(mock_github, client):
    repos, warnings, limited = fetch_repos(
        client, ["octo/ml-lib", "old/archived-ml", "octo/ml-lib"]
    )
    assert set(repos) == {"octo/ml-lib", "old/archived-ml"}
    assert repos["octo/ml-lib"].stars == 12000
    assert repos["old/archived-ml"].archived is True
    assert warnings == [] and limited is False
    assert mock_github["repos"]["octo/ml-lib"].call_count == 1  # de-duplicated


def test_fetch_repos_turns_404_into_warning(respx_mock, client):
    respx_mock.get("https://api.github.com/repos/gone/away").mock(return_value=httpx.Response(404))
    repos, warnings, limited = fetch_repos(client, ["gone/away"])
    assert repos == {}
    assert warnings == ["Could not fetch repo gone/away: HTTP 404"]
    assert limited is False
