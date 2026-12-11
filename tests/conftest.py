"""Shared test fixtures. Tests must run with no token and no internet."""

import pytest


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
