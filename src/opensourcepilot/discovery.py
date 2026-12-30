"""Find candidate issues with GitHub issue search, and filter out ones we can't use.

How the search works:
  * GitHub *issue* search has no `topic:` filter, so topics are searched as free text.
  * A query may contain at most 5 OR operators, so topics are split into groups of 6.
  * One query runs per (beginner label x topic group). With 2 labels and 9 topics that is
    4 queries, each fetching at most `search_max_pages` pages of 100 results. Search is
    limited to 30 requests/minute with a token (10 without), so this stays well under.

Every result we drop is recorded as a SkippedIssue with a reason code, so a scan can
always answer "why wasn't issue X kept?".

All text from GitHub (titles, bodies, labels, repo names) is untrusted. It is only stored
and matched against keywords, never interpreted.
"""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import httpx

from opensourcepilot.config import AppConfig
from opensourcepilot.github_client import GitHubClient, RateLimitError
from opensourcepilot.models import Issue, Repo, SkippedIssue

MAX_OR_OPERATORS = 5  # GitHub search limit on AND/OR/NOT operators per query
TERMS_PER_QUERY = MAX_OR_OPERATORS + 1  # 6 terms joined by 5 ORs
MAX_QUERY_LENGTH = 256  # GitHub rejects longer search queries
REPO_URL_PREFIX = "https://api.github.com/repos/"
# GitHub owner and repo names only use letters, digits, '-', '_' and '.'.
REPO_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


@dataclass
class DiscoveryResult:
    issues: list[Issue] = field(default_factory=list)  # kept, ready to score
    skipped: list[SkippedIssue] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    duplicates: int = 0  # same issue returned by more than one query (counted once)
    search_requests: int = 0  # search requests that actually hit the network
    # Set if a rate limit stopped the search early; results gathered so far are kept.
    stopped_early: str | None = None


def parse_github_time(value: str) -> datetime:
    """Parse GitHub's "2026-12-11T04:00:00Z" into a timezone-aware UTC datetime."""
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _quote(term: str) -> str:
    """Quote a search term unless it's a single plain word (letters/digits only)."""
    return term if term.isalnum() else f'"{term}"'


def build_queries(config: AppConfig, today: datetime) -> list[str]:
    """Build the search query strings. Pure function: same input, same queries."""
    cutoff = (today - timedelta(days=config.max_issue_age_days)).strftime("%Y-%m-%d")
    topics = config.search_topics
    groups = [topics[i : i + TERMS_PER_QUERY] for i in range(0, len(topics), TERMS_PER_QUERY)]

    queries = []
    for label in config.labels:
        for group in groups:
            terms = " OR ".join(_quote(t) for t in group)
            query = (
                f'is:issue is:open language:{config.language} label:"{label}" '
                f"created:>={cutoff} {terms}"
            )
            if len(query) > MAX_QUERY_LENGTH:
                raise ValueError(
                    f"Search query is {len(query)} chars (GitHub max {MAX_QUERY_LENGTH}); "
                    "use shorter labels or topics: " + query
                )
            queries.append(query)
    return queries


def repo_name_from_url(repository_url: str) -> str | None:
    """'https://api.github.com/repos/owner/name' -> 'owner/name', or None if it looks wrong."""
    if not isinstance(repository_url, str) or not repository_url.startswith(REPO_URL_PREFIX):
        return None
    name = repository_url[len(REPO_URL_PREFIX) :]
    return name if REPO_NAME_PATTERN.match(name) else None


def item_to_issue(item: dict, repo_full_name: str) -> Issue:
    """Turn one search result into an Issue. Only fields known at opening time are kept."""
    return Issue(
        github_id=int(item["id"]),
        repo_full_name=repo_full_name,
        number=int(item["number"]),
        title=str(item.get("title") or ""),
        body=str(item.get("body") or ""),  # GitHub sends null for an empty body
        labels=[str(label["name"]) for label in item.get("labels") or []],
        html_url=str(item.get("html_url") or ""),
        state=str(item.get("state") or ""),
        created_at=str(item["created_at"]),
        updated_at=str(item.get("updated_at") or item["created_at"]),
    )


def check_item(
    item: dict, config: AppConfig, known_ids: set[int], now: datetime
) -> tuple[Issue | None, SkippedIssue | None]:
    """Decide whether to keep one search result. Returns (issue, None) or (None, skip).

    Checks run in a fixed order and the first failing one is the recorded reason.
    """
    github_id = item.get("id", 0)
    number = item.get("number", 0)
    title = str(item.get("title") or "")
    repo = repo_name_from_url(item.get("repository_url", ""))

    def skip(reason: str, detail: str = "") -> tuple[None, SkippedIssue]:
        return None, SkippedIssue(github_id, repo or "?", number, title, reason, detail)

    # Search returns PRs as well as issues; PR items carry a "pull_request" key.
    if "pull_request" in item:
        return skip("pull_request", "search result is a pull request")
    if repo is None:
        return skip("bad_repository_url", "repository_url is missing or not a GitHub repo URL")
    try:
        issue = item_to_issue(item, repo)
        created = parse_github_time(issue.created_at)
    except (KeyError, TypeError, ValueError) as error:
        return skip("malformed", f"could not read field: {error}")

    if issue.state != "open":
        return skip("not_open", f"state is {issue.state!r}")
    age_days = (now - created).days
    if age_days > config.max_issue_age_days:
        return skip("too_old", f"opened {age_days} days ago (max {config.max_issue_age_days})")
    body_chars = len(issue.body.strip())
    if body_chars < config.min_body_chars:
        return skip("body_too_short", f"body has {body_chars} chars (min {config.min_body_chars})")
    if issue.github_id in known_ids:
        return skip("already_in_db", "stored by an earlier scan")
    return issue, None


def discover(
    client: GitHubClient, config: AppConfig, known_ids: set[int], now: datetime
) -> DiscoveryResult:
    """Run every search query and sort the results into kept issues and skipped ones."""
    result = DiscoveryResult(queries=build_queries(config, now))
    seen: set[int] = set()
    requests_before = client.requests_sent

    for query in result.queries:
        try:
            items = client.get_paginated(
                "search/issues",
                params={"q": query, "sort": "created", "order": "desc", "per_page": 100},
                max_pages=config.search_max_pages,
            )
        except RateLimitError as error:
            result.stopped_early = f"search stopped by rate limit: {error}"
            break
        for item in items:
            if not isinstance(item, dict):
                continue  # not something GitHub search returns; ignore it
            if item.get("id") in seen:
                result.duplicates += 1
                continue
            seen.add(item.get("id"))

            issue, skipped = check_item(item, config, known_ids, now)
            if issue is not None:
                result.issues.append(issue)
            else:
                result.skipped.append(skipped)

    result.search_requests = client.requests_sent - requests_before
    return result


def fetch_repos(client: GitHubClient, names: list[str]) -> tuple[dict[str, Repo], list[str], bool]:
    """Fetch stars / last push / archived for each repo (one core-API request each, cached).

    Returns (repos, warnings, rate_limited). A repo that can't be fetched (e.g. 404) becomes
    a warning instead of stopping the scan. On a rate limit we stop fetching and return what
    we have; issues from the missing repos are scored with "repo info unavailable".
    """
    repos: dict[str, Repo] = {}
    warnings: list[str] = []
    for name in sorted(set(names)):
        try:
            data = client.get_json(f"repos/{name}")
        except RateLimitError:
            warnings.append(f"Repo lookups stopped by rate limit before {name}")
            return repos, warnings, True
        except httpx.HTTPStatusError as error:
            warnings.append(f"Could not fetch repo {name}: HTTP {error.response.status_code}")
            continue
        repos[name] = Repo(
            full_name=name,
            stars=int(data.get("stargazers_count") or 0),
            pushed_at=data.get("pushed_at"),
            archived=bool(data.get("archived", False)),
        )
    return repos, warnings, False
