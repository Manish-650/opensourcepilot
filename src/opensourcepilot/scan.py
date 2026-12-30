"""One scan, start to finish: search -> filter -> fetch repos -> score -> save.

Kept separate from cli.py so it can be tested without parsing arguments or printing.
Whatever happens, the scan run row is finished with a status, so `stats` can always
report on the last run, including partial runs that hit a rate limit.
"""

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime

import httpx

from opensourcepilot import storage
from opensourcepilot.baseline import score_issue
from opensourcepilot.config import AppConfig
from opensourcepilot.discovery import DiscoveryResult, discover, fetch_repos
from opensourcepilot.github_client import GitHubClient, RateLimitError
from opensourcepilot.models import ScoredIssue, SkippedIssue


@dataclass
class ScanSummary:
    run_id: int
    status: str  # "ok", "rate_limited" or "failed"
    queries: list[str] = field(default_factory=list)
    search_requests: int = 0
    total_requests: int = 0  # search + repo requests that hit the network
    duplicates: int = 0
    scored: list[ScoredIssue] = field(default_factory=list)  # best first
    skipped: list[SkippedIssue] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None  # set when status is not "ok"


def run_scan(
    client: GitHubClient, conn: sqlite3.Connection, config: AppConfig, now: datetime
) -> ScanSummary:
    run = storage.start_scan_run(conn)
    summary = ScanSummary(run_id=run.id, status="ok")
    requests_before = client.requests_sent

    try:
        found: DiscoveryResult = discover(client, config, storage.known_issue_ids(conn), now)
        summary.queries = found.queries
        summary.search_requests = found.search_requests
        summary.duplicates = found.duplicates
        summary.skipped = list(found.skipped)
        if found.stopped_early:
            summary.status = "rate_limited"
            summary.error = f"Stopped early: {found.stopped_early}. Results so far were kept."

        repos, repo_warnings, repos_limited = fetch_repos(
            client, [i.repo_full_name for i in found.issues]
        )
        summary.warnings.extend(repo_warnings)
        if repos_limited:
            summary.status = "rate_limited"
            summary.error = summary.error or "Repo lookups stopped by rate limit; scored anyway."
        for repo in repos.values():
            storage.upsert_repo(conn, repo)

        for issue in found.issues:
            repo = repos.get(issue.repo_full_name)
            if repo is not None and repo.archived:
                summary.skipped.append(
                    SkippedIssue(
                        issue.github_id,
                        issue.repo_full_name,
                        issue.number,
                        issue.title,
                        "repo_archived",
                        "repository is archived (read-only)",
                    )
                )
                continue
            storage.upsert_issue(conn, issue)
            scored = score_issue(issue, repo, config, now)
            storage.save_score(conn, scored, run.id)
            summary.scored.append(scored)

    except RateLimitError as error:  # discovery and repo lookups handle their own; just in case
        summary.status = "rate_limited"
        summary.error = f"Stopped early because of GitHub rate limits: {error}"
    except httpx.HTTPError as error:
        # str(error) holds the URL and status only, never request headers (so no token).
        summary.status = "failed"
        summary.error = f"GitHub request failed: {error}"

    summary.scored.sort(key=lambda s: (-s.score, s.issue.github_id))
    summary.total_requests = client.requests_sent - requests_before
    summary.warnings = client.warnings + summary.warnings
    if summary.error:
        summary.warnings.append(summary.error)

    storage.save_skips(conn, summary.skipped, run.id)
    run.issues_seen = len(summary.scored) + len(summary.skipped)
    run.warnings = summary.warnings
    storage.finish_scan_run(conn, run, status=summary.status)
    return summary
