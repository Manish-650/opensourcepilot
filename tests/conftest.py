"""Shared test fixtures. Tests must run with no token and no internet."""

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from opensourcepilot.github_client import GitHubClient


@pytest.fixture(autouse=True)
def no_github_token(monkeypatch):
    """Make sure a real token on the developer's machine never leaks into a test."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)


class FakeClock:
    """Stands in for time.time and time.sleep so rate-limit tests run instantly.

    sleep() doesn't wait; it records the duration and moves the clock forward.
    """

    def __init__(self, start: float = 1_000_000.0):
        self.current = start
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.current += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def cache_dir(tmp_path):
    return tmp_path / "cache"


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


# --- fake GitHub search API (used by discovery, scan and CLI tests) ----------

FIXTURES = Path(__file__).parent / "fixtures"
# All fixture dates are relative to this moment, so scores never drift as real time passes.
SCAN_NOW = datetime(2026, 12, 31, tzinfo=UTC)


def load_fixture() -> dict:
    return json.loads((FIXTURES / "github_search.json").read_text(encoding="utf-8"))


def fake_search_response(request: httpx.Request) -> httpx.Response:
    """Answer a /search/issues request based on its query string.

    - "good first issue" + first topic group -> the full fixture page
    - "good first issue" + second topic group -> issue 1001 again (a cross-query duplicate)
    - anything else ("help wanted" queries) -> no results
    """
    data = load_fixture()
    query = request.url.params["q"]
    items: list = []
    if 'label:"good first issue"' in query and '"machine learning"' in query:
        items = data["search_page"]["items"]
    elif 'label:"good first issue"' in query:
        items = [data["search_page"]["items"][0]]
    return httpx.Response(200, json={"total_count": len(items), "items": items})


@pytest.fixture
def mock_github(respx_mock):
    """Route the fake search + repo endpoints. Any other URL fails the test (respx)."""
    data = load_fixture()
    search = respx_mock.get("https://api.github.com/search/issues").mock(
        side_effect=fake_search_response
    )
    repos = {
        name: respx_mock.get(f"https://api.github.com/repos/{name}").mock(
            return_value=httpx.Response(200, json=body)
        )
        for name, body in data["repos"].items()
    }
    return {"search": search, "repos": repos}


@pytest.fixture
def client(cache_dir, clock):
    with GitHubClient(cache_dir=cache_dir, sleep=clock.sleep, now=clock.now) as c:
        yield c
