"""Command-line interface. Run as:  python -m opensourcepilot.cli <command>

Commands:
  scan               search GitHub, filter, score with the baseline, save to SQLite
  top [--limit N]    best-scoring open issues from the database
  stats              what's in the database and how the last scan went
  explain <issue>    why an issue got its score (issue = GitHub id or owner/repo#123)

Exit codes: 0 ok, 1 not found / no database yet, 2 bad config or arguments,
3 scan stopped early (rate limit) or failed.

Every title, label and repo name comes from GitHub and is untrusted, so it goes through
safe_text() before printing: that strips control characters, so a malicious title can't
send escape codes to your terminal.
"""

import argparse
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import yaml

from opensourcepilot import storage
from opensourcepilot.baseline import DISCLAIMER, MODEL_NAME
from opensourcepilot.config import DEFAULT_CONFIG_PATH, AppConfig, load_config
from opensourcepilot.github_client import GitHubClient
from opensourcepilot.scan import ScanSummary, run_scan

EXIT_OK = 0
EXIT_NOT_FOUND = 1
EXIT_BAD_INPUT = 2
EXIT_SCAN_INCOMPLETE = 3

# "owner/repo#123" or "https://github.com/owner/repo/issues/123"
ISSUE_REF = re.compile(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)#(\d+)$")
ISSUE_URL = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/issues/(\d+)/?$")


class CliError(Exception):
    """An expected problem to show the user as a one-line message (no traceback)."""

    def __init__(self, message: str, exit_code: int):
        super().__init__(message)
        self.exit_code = exit_code


# --- small helpers ----------------------------------------------------------


def safe_text(text: str, max_len: int | None = None) -> str:
    """Make untrusted text safe for one terminal line: no control characters, no newlines."""
    cleaned = "".join(
        " " if ch in "\n\r\t" else ch
        for ch in str(text)
        if ch in "\n\r\t" or not unicodedata.category(ch).startswith("C")
    )
    cleaned = " ".join(cleaned.split())
    if max_len is not None and len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    return cleaned


def points(score: float) -> int:
    """Stored scores are 0..1; people read them as 0-100."""
    return round(score * 100)


def issue_ref(issue) -> str:
    return safe_text(f"{issue.repo_full_name}#{issue.number}")


def print_ranked(rows: list[tuple[float, object]], out) -> None:
    """Print (score, issue) pairs as a table."""
    print(f"{'Rank':>4}  {'Score':>5}  {'Issue':<34}  {'Labels':<24}  Title", file=out)
    for rank, (score, issue) in enumerate(rows, start=1):
        labels = safe_text(", ".join(issue.labels), 24)
        print(
            f"{rank:>4}  {points(score):>5}  {issue_ref(issue)[:34]:<34}  {labels:<24}  "
            f"{safe_text(issue.title, 60)}",
            file=out,
        )


def open_existing_db(db_path: str) -> sqlite3.Connection:
    """Read commands use this: they must never create an empty database by accident."""
    if not Path(db_path).exists():
        raise CliError(
            f"No database at {db_path}. Run `python -m opensourcepilot.cli scan` first.",
            EXIT_NOT_FOUND,
        )
    return storage.connect(db_path)


# --- commands -----------------------------------------------------------------


def cmd_scan(args, config: AppConfig, out, now: datetime) -> int:
    print(f"OpenSourcePilot scan · {DISCLAIMER}", file=out)
    with GitHubClient(cache_dir=config.cache_dir) as client:
        if client.has_token:
            print("GitHub token: found (search 30 requests/min, core API 5000/hour)", file=out)
        else:
            print(
                "GitHub token: not set. Unauthenticated limits are search 10 requests/min and\n"
                "  core API 60/hour. For more: GITHUB_TOKEN=$(gh auth token) "
                "python -m opensourcepilot.cli scan",
                file=out,
            )
        conn = storage.connect(config.db_path)
        try:
            summary = run_scan(client, conn, config, now)
        finally:
            conn.close()

    print_scan_summary(summary, args.verbose, out)
    return EXIT_OK if summary.status == "ok" else EXIT_SCAN_INCOMPLETE


def print_scan_summary(summary: ScanSummary, verbose: bool, out) -> None:
    print(f"\nSearch queries ({len(summary.queries)}):", file=out)
    for n, query in enumerate(summary.queries, start=1):
        print(f"  {n}. {query}", file=out)
    print(
        f"Network requests: {summary.search_requests} search, {summary.total_requests} total "
        "(cached responses are not counted)",
        file=out,
    )

    print(f"\nKept and scored: {len(summary.scored)} issue(s)", file=out)
    print(f"Skipped: {len(summary.skipped)} issue(s)", file=out)
    for reason, count in Counter(s.reason for s in summary.skipped).most_common():
        print(f"  {reason:<20} {count}", file=out)
    if summary.duplicates:
        print(f"Duplicates across queries (counted once): {summary.duplicates}", file=out)
    if verbose and summary.skipped:
        print("\nSkipped issues:", file=out)
        for s in summary.skipped:
            ref = safe_text(f"{s.repo_full_name}#{s.number}")
            print(f"  {ref:<34} {s.reason:<18} {safe_text(s.detail, 60)}", file=out)

    if summary.warnings:
        print("\nWarnings:", file=out)
        for warning in summary.warnings:
            print(f"  - {safe_text(warning)}", file=out)

    if summary.scored:
        print("\nTop 5 from this scan:", file=out)
        print_ranked([(s.score, s.issue) for s in summary.scored[:5]], out)

    print(f"\nStatus: {summary.status} (scan run #{summary.run_id})", file=out)
    if summary.scored:
        print("Next: `python -m opensourcepilot.cli top` or `... explain <issue>`", file=out)


def cmd_top(args, config: AppConfig, out) -> int:
    limit = args.limit if args.limit is not None else config.daily_result_limit
    conn = open_existing_db(config.db_path)
    try:
        ranked = storage.top_scores(conn, MODEL_NAME)
    finally:
        conn.close()

    print(f"Top open issues · {DISCLAIMER}", file=out)
    if not ranked:
        print("No scored issues yet. Run `scan` first.", file=out)
        return EXIT_OK

    above = [r for r in ranked if r["score"] >= config.score_threshold]
    hidden = len(ranked) - len(above)
    shown = above[:limit]
    if shown:
        print_ranked([(r["score"], r["issue"]) for r in shown], out)
    else:
        print("No issues at or above the score threshold.", file=out)
    threshold = points(config.score_threshold)
    print(
        f"\nShowing {len(shown)} of {len(above)} issue(s) scoring >= {threshold}; "
        f"{hidden} below the threshold hidden (score_threshold in config).",
        file=out,
    )
    return EXIT_OK


def cmd_stats(args, config: AppConfig, out) -> int:
    conn = open_existing_db(config.db_path)
    try:
        stats = storage.get_stats(conn, MODEL_NAME)
    finally:
        conn.close()

    print(f"Database: {config.db_path}", file=out)
    print(f"Issues stored: {stats['issues']} ({stats['open_issues']} open)", file=out)
    print(f"Repos stored: {stats['repos']}", file=out)
    print(f"Scan runs: {stats['scan_runs']}", file=out)
    print(f"\nScores ({DISCLAIMER}):", file=out)
    if stats["scored_issues"]:
        print(
            f"  {stats['scored_issues']} open issue(s) scored; "
            f"min {points(stats['score_min'])}, median {points(stats['score_median'])}, "
            f"max {points(stats['score_max'])}",
            file=out,
        )
    else:
        print("  none yet", file=out)

    run = stats["last_run"]
    if run is None:
        print("\nNo scans yet.", file=out)
        return EXIT_OK
    print(
        f"\nLast scan: run #{run['id']}, status {run['status']}, started {run['started_at']}, "
        f"finished {run['finished_at'] or 'not finished'}",
        file=out,
    )
    print(f"  issues seen: {run['issues_seen']}", file=out)
    if stats["last_run_skips"]:
        print("  skipped, by reason:", file=out)
        for reason, count in stats["last_run_skips"].items():
            print(f"    {reason:<20} {count}", file=out)
    for warning in run["warnings"]:
        print(f"  warning: {safe_text(warning)}", file=out)
    return EXIT_OK


def cmd_explain(args, config: AppConfig, out) -> int:
    ref = args.issue.strip()
    conn = open_existing_db(config.db_path)
    try:
        if ref.isdigit():
            issue = storage.get_issue(conn, int(ref))
        else:
            match = ISSUE_REF.match(ref) or ISSUE_URL.match(ref)
            if match is None:
                raise CliError(
                    f"Can't read issue {ref!r}. Use a GitHub id (e.g. 2712345678) "
                    "or owner/repo#123.",
                    EXIT_BAD_INPUT,
                )
            issue = storage.find_issue(conn, match.group(1), int(match.group(2)))
        if issue is None:
            raise CliError(
                f"Issue {ref!r} is not in the database. `top` lists stored issues.",
                EXIT_NOT_FOUND,
            )
        score = storage.latest_score(conn, issue.github_id, MODEL_NAME)
    finally:
        conn.close()

    print(f"{issue_ref(issue)}  (GitHub id {issue.github_id})", file=out)
    print(f"Title:  {safe_text(issue.title)}", file=out)
    print(f"URL:    {safe_text(issue.html_url)}", file=out)
    print(f"Labels: {safe_text(', '.join(issue.labels)) or '(none)'}", file=out)
    print(f"Opened: {issue.created_at}   State: {safe_text(issue.state)}", file=out)
    if score is None:
        print(f"\nNot scored by {MODEL_NAME} yet.", file=out)
        return EXIT_OK
    print(
        f"\nScore: {points(score['score'])}/100 from {MODEL_NAME} "
        f"(scan run #{score['scan_run_id']}, {score['created_at']})",
        file=out,
    )
    print("Why (points earned / points possible):", file=out)
    for reason in score["reasons"]:
        print(f"  {safe_text(reason)}", file=out)
    print(f"\n{DISCLAIMER}. Recency is measured at scan time.", file=out)
    return EXIT_OK


# --- argument parsing ---------------------------------------------------------


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m opensourcepilot.cli",
        description=(
            "Rank open GitHub issues in AI/ML Python projects by how likely a newcomer can "
            "get a fix merged. Scores currently come from a heuristic baseline "
            "(hand-written rules), not a trained model. Read-only: never writes to GitHub."
        ),
        epilog="Example: GITHUB_TOKEN=$(gh auth token) python -m opensourcepilot.cli scan",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="settings file (default: %(default)s; missing file = built-in defaults)",
    )
    parser.add_argument("--db", help="SQLite database file (default: db_path from config)")
    commands = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    scan = commands.add_parser(
        "scan",
        help="search GitHub for candidate issues and score them",
        description=(
            "Search GitHub issues (one query per beginner label and topic group), skip "
            "unsuitable ones, fetch repo activity, score with the baseline and save. "
            "Uses GITHUB_TOKEN from the environment if set."
        ),
    )
    scan.add_argument(
        "-v", "--verbose", action="store_true", help="list every skipped issue and why"
    )

    top = commands.add_parser("top", help="show the best-scoring open issues")
    top.add_argument(
        "--limit",
        type=positive_int,
        help="how many to show (default: daily_result_limit from config)",
    )

    commands.add_parser("stats", help="database totals and how the last scan went")

    explain = commands.add_parser("explain", help="show why an issue got its score")
    explain.add_argument(
        "issue", help="GitHub issue id, owner/repo#123, or https://github.com/owner/repo/issues/123"
    )
    return parser


def main(argv: list[str] | None = None, now: datetime | None = None) -> int:
    """Entry point. `now` can be fixed by tests so recency scores don't drift."""
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
    except (ValueError, TypeError, yaml.YAMLError) as error:
        print(f"error: bad config file {args.config}: {error}", file=sys.stderr)
        return EXIT_BAD_INPUT
    if args.db:
        config.db_path = args.db

    out = sys.stdout
    try:
        if args.command == "scan":
            return cmd_scan(args, config, out, now or datetime.now(UTC))
        if args.command == "top":
            return cmd_top(args, config, out)
        if args.command == "stats":
            return cmd_stats(args, config, out)
        return cmd_explain(args, config, out)
    except CliError as error:
        print(f"error: {error}", file=sys.stderr)
        return error.exit_code


if __name__ == "__main__":
    sys.exit(main())
