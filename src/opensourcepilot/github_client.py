"""A small, read-only GitHub REST API client.

What it does:
  * GET requests only. No method sends POST/PATCH/PUT/DELETE, and an httpx request hook
    blocks any non-GET request even if someone calls the underlying httpx client directly.
  * Optional token from the GITHUB_TOKEN env var (higher rate limit). The token is never
    printed, logged, cached or shown in repr().
  * Pagination by following the `Link: <...>; rel="next"` header.
  * Rate limits: honours Retry-After and X-RateLimit-Remaining/Reset. Short waits are
    slept through; waits longer than `max_wait_seconds` stop cleanly with RateLimitError.
    Every wait or stop is recorded in `self.warnings`.
  * On-disk JSON cache (one file per URL) so repeated runs don't re-fetch.

`sleep` and `now` can be swapped for fakes so tests never actually wait.
"""

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

API_ROOT = "https://api.github.com/"
RATE_LIMIT_STATUSES = (403, 429)


class ReadOnlyViolation(RuntimeError):
    """Raised if anything tries to send a non-GET request through this client."""


class RateLimitError(RuntimeError):
    """Raised when GitHub asks us to wait longer than we are willing to."""


def _only_allow_get(request: httpx.Request) -> None:
    """httpx 'request' event hook: runs before every request leaves the process."""
    if request.method != "GET":
        raise ReadOnlyViolation(f"Blocked {request.method} request: this client is read-only")


class GitHubClient:
    def __init__(
        self,
        token: str | None = None,
        cache_dir: str | Path = "data/cache",
        cache_ttl_seconds: float = 12 * 60 * 60,
        max_wait_seconds: float = 60,
        max_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.time,
    ):
        if token is None:
            token = os.environ.get("GITHUB_TOKEN")
        token = (token or "").strip() or None  # treat "" as no token

        self.cache_dir = Path(cache_dir)
        self.cache_ttl_seconds = cache_ttl_seconds
        self.max_wait_seconds = max_wait_seconds
        self.max_retries = max_retries
        self._sleep = sleep
        self._now = now
        self.has_token = token is not None
        self.warnings: list[str] = []
        # Requests that actually went to the network (cache hits don't count).
        self.requests_sent = 0
        # Set when a successful response says we have 0 requests left; we then wait
        # (or stop) before sending the next request instead of hitting a 403.
        self._exhausted_until: float | None = None

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "opensourcepilot",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"

        # The token lives only inside the httpx client's headers.
        self._http = httpx.Client(
            headers=headers,
            timeout=30.0,
            follow_redirects=True,  # GitHub redirects renamed repos; hook still checks each hop
            event_hooks={"request": [_only_allow_get]},
        )

    def __repr__(self) -> str:
        # Never include the token.
        return f"GitHubClient(has_token={self.has_token}, cache_dir={str(self.cache_dir)!r})"

    def __enter__(self) -> "GitHubClient":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    # --- public API (GET only) -------------------------------------------

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """GET one API endpoint, e.g. get_json("repos/octo/repo"), and return parsed JSON."""
        body, _next_url = self._fetch(self._build_url(path, params))
        return body

    def get_paginated(
        self, path: str, params: dict[str, Any] | None = None, max_pages: int = 10
    ) -> list:
        """GET every page of a list endpoint and return all items in one list.

        Stops after `max_pages` (recording a warning) so one huge repo can't eat the budget.
        Endpoints like /search/issues return {"items": [...]}; their items are unwrapped.
        """
        url: str | None = self._build_url(path, params)
        items: list = []
        pages = 0
        while url is not None:
            if pages == max_pages:
                self._warn(f"Stopped after {max_pages} pages of {path}; more results exist")
                break
            body, next_url = self._fetch(url)
            items.extend(body["items"] if isinstance(body, dict) and "items" in body else body)
            pages += 1

            # The next link comes from a response header; only follow it if it points
            # back at the GitHub API.
            if next_url is not None and not next_url.startswith(API_ROOT):
                self._warn("Ignored a pagination link that does not point to api.github.com")
                next_url = None
            url = next_url
        return items

    # --- internals --------------------------------------------------------

    def _build_url(self, path: str, params: dict[str, Any] | None) -> str:
        """Turn "repos/o/r/issues" + params into a full URL with params in sorted order.

        Sorting makes the URL (and so the cache key) identical however the dict was built.
        """
        if path.startswith("https://"):
            if not path.startswith(API_ROOT):
                raise ValueError("Only https://api.github.com/ URLs are allowed")
            url = path
        else:
            url = API_ROOT + path.lstrip("/")
        if params:
            url = str(httpx.URL(url, params=dict(sorted(params.items()))))
        return url

    def _fetch(self, url: str) -> tuple[Any, str | None]:
        """Return (json_body, next_page_url), from the cache if fresh, else from GitHub."""
        cached = self._read_cache(url)
        if cached is not None:
            return cached["body"], cached["next_url"]

        response = self._get_with_rate_limits(url)
        body = response.json()
        next_url = response.links.get("next", {}).get("url")
        self._write_cache(url, body, next_url)
        return body, next_url

    def _get_with_rate_limits(self, url: str) -> httpx.Response:
        """Send the GET, waiting and retrying when GitHub says we're rate limited."""
        for attempt in range(self.max_retries + 1):
            self._wait_if_exhausted()
            response = self._http.get(url)  # the only network call in this class
            self.requests_sent += 1

            if response.status_code in RATE_LIMIT_STATUSES:
                wait = self._rate_limit_wait(response)
                if wait is None:
                    # A 403 without rate-limit headers is a real "forbidden": don't retry.
                    response.raise_for_status()
                if attempt == self.max_retries:
                    self._warn(f"Still rate limited after {self.max_retries} retries; stopping")
                    raise RateLimitError("GitHub rate limit: retries exhausted")
                self._sleep_or_stop(wait, f"GitHub returned {response.status_code}")
                continue

            response.raise_for_status()
            self._note_remaining(response)
            return response

        raise AssertionError("unreachable")  # the loop always returns or raises

    def _rate_limit_wait(self, response: httpx.Response) -> float | None:
        """How long GitHub wants us to wait, or None if this isn't a rate-limit response."""
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                return 60.0  # unexpected format: GitHub's docs say wait at least a minute
        if response.headers.get("X-RateLimit-Remaining") == "0":
            return self._seconds_until_reset(response)
        return None

    def _seconds_until_reset(self, response: httpx.Response) -> float:
        reset = response.headers.get("X-RateLimit-Reset")  # Unix timestamp, in seconds
        try:
            return max(0.0, float(reset) - self._now())
        except (TypeError, ValueError):
            return 60.0

    def _note_remaining(self, response: httpx.Response) -> None:
        """After a successful response, remember if we just used our last request."""
        if response.headers.get("X-RateLimit-Remaining") == "0":
            self._warn("Rate limit budget used up; will wait for reset before next request")
            self._exhausted_until = self._now() + self._seconds_until_reset(response)

    def _wait_if_exhausted(self) -> None:
        if self._exhausted_until is None:
            return
        wait = self._exhausted_until - self._now()
        self._exhausted_until = None
        if wait > 0:
            self._sleep_or_stop(wait, "Rate limit budget is used up")

    def _sleep_or_stop(self, seconds: float, reason: str) -> None:
        if seconds > self.max_wait_seconds:
            limit = self.max_wait_seconds
            self._warn(f"{reason}; need to wait {seconds:.0f}s (limit {limit}s), stopping")
            raise RateLimitError(f"{reason}; reset in {seconds:.0f}s")
        self._warn(f"{reason}; waiting {seconds:.0f}s")
        self._sleep(seconds)

    def _warn(self, message: str) -> None:
        self.warnings.append(message)
        logger.warning(message)

    # --- cache ------------------------------------------------------------

    def _cache_path(self, url: str) -> Path:
        # Hash the URL so any URL becomes a safe, fixed-length file name.
        return self.cache_dir / (hashlib.sha256(url.encode("utf-8")).hexdigest() + ".json")

    def _read_cache(self, url: str) -> dict | None:
        path = self._cache_path(url)
        if not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None  # unreadable cache file: just fetch again
        if entry.get("url") != url:
            return None
        if self._now() - entry.get("fetched_at", 0) >= self.cache_ttl_seconds:
            return None  # stale
        return entry

    def _write_cache(self, url: str, body: Any, next_url: str | None) -> None:
        # Only the URL, time and response body are stored: never headers or the token.
        entry = {"url": url, "fetched_at": self._now(), "body": body, "next_url": next_url}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._cache_path(url)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry), encoding="utf-8")
        os.replace(tmp, path)  # atomic: readers never see a half-written file
