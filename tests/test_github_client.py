"""GitHubClient tests. `respx_mock` intercepts every httpx request and fails the test on
any request that has no mocked route, so nothing here can reach the real internet."""

import inspect

import httpx
import pytest

from opensourcepilot import github_client
from opensourcepilot.github_client import GitHubClient, RateLimitError, ReadOnlyViolation

ISSUES_URL = "https://api.github.com/repos/octo/repo/issues"


@pytest.fixture
def make_client(cache_dir, clock):
    """Build clients that share the test's temp cache dir and fake clock."""
    clients = []

    def _make(**kwargs):
        options = {"cache_dir": cache_dir, "sleep": clock.sleep, "now": clock.now}
        options.update(kwargs)
        client = GitHubClient(**options)
        clients.append(client)
        return client

    yield _make
    for client in clients:
        client.close()


def page_response(items, next_page=None):
    headers = {}
    if next_page is not None:
        headers["Link"] = f'<{ISSUES_URL}?page={next_page}>; rel="next"'
    return httpx.Response(200, json=items, headers=headers)


# --- pagination -----------------------------------------------------------


def test_pagination_follows_link_headers(respx_mock, make_client):
    route = respx_mock.get(url__startswith=ISSUES_URL).mock(
        side_effect=[
            page_response([{"id": 1}, {"id": 2}], next_page=2),
            page_response([{"id": 3}], next_page=3),
            page_response([{"id": 4}]),
        ]
    )
    items = make_client().get_paginated("repos/octo/repo/issues")

    assert [i["id"] for i in items] == [1, 2, 3, 4]
    assert route.call_count == 3
    assert str(route.calls[1].request.url) == f"{ISSUES_URL}?page=2"


def test_pagination_unwraps_search_items(respx_mock, make_client):
    respx_mock.get("https://api.github.com/search/issues").mock(
        return_value=httpx.Response(200, json={"total_count": 1, "items": [{"id": 9}]})
    )
    items = make_client().get_paginated("search/issues", params={"q": "label:bug"})
    assert items == [{"id": 9}]


def test_pagination_stops_at_max_pages_with_warning(respx_mock, make_client):
    route = respx_mock.get(url__startswith=ISSUES_URL).mock(
        side_effect=[page_response([{"id": 1}], next_page=2), page_response([{"id": 2}], 3)]
    )
    client = make_client()
    items = client.get_paginated("repos/octo/repo/issues", max_pages=2)

    assert len(items) == 2
    assert route.call_count == 2
    assert any("Stopped after 2 pages" in w for w in client.warnings)


def test_pagination_refuses_off_domain_next_link(respx_mock, make_client):
    respx_mock.get(ISSUES_URL).mock(
        return_value=httpx.Response(
            200, json=[{"id": 1}], headers={"Link": '<https://evil.example/x>; rel="next"'}
        )
    )
    client = make_client()
    items = client.get_paginated("repos/octo/repo/issues")

    assert items == [{"id": 1}]  # no request to evil.example (respx would have failed)
    assert any("does not point to api.github.com" in w for w in client.warnings)


# --- rate limits ----------------------------------------------------------


def test_retry_after_waits_then_succeeds(respx_mock, make_client, clock):
    route = respx_mock.get(ISSUES_URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "5"}),
            httpx.Response(200, json=[{"id": 1}]),
        ]
    )
    client = make_client()
    assert client.get_json("repos/octo/repo/issues") == [{"id": 1}]
    assert route.call_count == 2
    assert clock.sleeps == [5.0]
    assert any("waiting 5s" in w for w in client.warnings)


def test_retry_after_too_long_stops_cleanly(respx_mock, make_client, clock):
    route = respx_mock.get(ISSUES_URL).mock(
        return_value=httpx.Response(403, headers={"Retry-After": "3600"})
    )
    client = make_client(max_wait_seconds=60)
    with pytest.raises(RateLimitError):
        client.get_json("repos/octo/repo/issues")

    assert route.call_count == 1
    assert clock.sleeps == []  # gave up without sleeping
    assert any("stopping" in w for w in client.warnings)


def test_gives_up_after_max_retries(respx_mock, make_client, clock):
    route = respx_mock.get(ISSUES_URL).mock(
        return_value=httpx.Response(429, headers={"Retry-After": "1"})
    )
    client = make_client(max_retries=2)
    with pytest.raises(RateLimitError):
        client.get_json("repos/octo/repo/issues")
    assert route.call_count == 3  # first try + 2 retries
    assert clock.sleeps == [1.0, 1.0]


def test_remaining_zero_with_near_reset_sleeps_until_reset(respx_mock, make_client, clock):
    reset_at = clock.now() + 20
    route = respx_mock.get(ISSUES_URL).mock(
        side_effect=[
            httpx.Response(
                403,
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(reset_at))},
            ),
            httpx.Response(200, json=[]),
        ]
    )
    assert make_client().get_json("repos/octo/repo/issues") == []
    assert route.call_count == 2
    assert clock.sleeps == [20.0]


def test_remaining_zero_with_far_reset_stops_cleanly(respx_mock, make_client, clock):
    reset_at = clock.now() + 3000
    respx_mock.get(ISSUES_URL).mock(
        return_value=httpx.Response(
            403, headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(reset_at))}
        )
    )
    client = make_client(max_wait_seconds=60)
    with pytest.raises(RateLimitError):
        client.get_json("repos/octo/repo/issues")
    assert clock.sleeps == []
    assert client.warnings  # the stop was recorded


def test_last_request_used_waits_before_next_request(respx_mock, make_client, clock):
    """A 200 with Remaining: 0 means the *next* request would fail, so wait first."""
    reset_at = clock.now() + 10
    respx_mock.get(url__startswith=ISSUES_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json=[{"id": 1}],
                headers={
                    "Link": f'<{ISSUES_URL}?page=2>; rel="next"',
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(int(reset_at)),
                },
            ),
            httpx.Response(200, json=[{"id": 2}]),
        ]
    )
    client = make_client()
    assert len(client.get_paginated("repos/octo/repo/issues")) == 2
    assert clock.sleeps == [10.0]
    assert any("budget used up" in w for w in client.warnings)


def test_plain_403_is_not_retried(respx_mock, make_client, clock):
    route = respx_mock.get(ISSUES_URL).mock(return_value=httpx.Response(403))
    with pytest.raises(httpx.HTTPStatusError):
        make_client().get_json("repos/octo/repo/issues")
    assert route.call_count == 1
    assert clock.sleeps == []


# --- cache ----------------------------------------------------------------


def test_cache_hit_avoids_second_request(respx_mock, make_client):
    route = respx_mock.get(ISSUES_URL).mock(return_value=httpx.Response(200, json=[{"id": 1}]))

    first = make_client().get_json("repos/octo/repo/issues")
    second = make_client().get_json("repos/octo/repo/issues")  # new client = a later run

    assert first == second == [{"id": 1}]
    assert route.call_count == 1


def test_cache_key_ignores_param_order(respx_mock, make_client):
    route = respx_mock.get(url__startswith=ISSUES_URL).mock(
        return_value=httpx.Response(200, json=[])
    )
    client = make_client()
    client.get_json("repos/octo/repo/issues", params={"state": "open", "per_page": 100})
    client.get_json("repos/octo/repo/issues", params={"per_page": 100, "state": "open"})
    assert route.call_count == 1


def test_paginated_walk_is_cached(respx_mock, make_client):
    route = respx_mock.get(url__startswith=ISSUES_URL).mock(
        side_effect=[page_response([{"id": 1}], next_page=2), page_response([{"id": 2}])]
    )
    make_client().get_paginated("repos/octo/repo/issues")
    again = make_client().get_paginated("repos/octo/repo/issues")
    assert [i["id"] for i in again] == [1, 2]
    assert route.call_count == 2  # only the first walk hit the network


def test_expired_cache_is_refetched(respx_mock, make_client, clock):
    route = respx_mock.get(ISSUES_URL).mock(return_value=httpx.Response(200, json=[]))
    client = make_client(cache_ttl_seconds=100)
    client.get_json("repos/octo/repo/issues")
    clock.current += 101
    client.get_json("repos/octo/repo/issues")
    assert route.call_count == 2


def test_error_responses_are_not_cached(respx_mock, make_client, cache_dir):
    respx_mock.get(ISSUES_URL).mock(return_value=httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        make_client().get_json("repos/octo/repo/issues")
    assert not cache_dir.exists() or not any(cache_dir.iterdir())


# --- token handling -------------------------------------------------------


def test_token_from_env_is_sent(respx_mock, make_client, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token-123")
    route = respx_mock.get(ISSUES_URL).mock(return_value=httpx.Response(200, json=[]))
    make_client().get_json("repos/octo/repo/issues")
    assert route.calls[0].request.headers["Authorization"] == "Bearer test-token-123"


def test_no_token_means_no_auth_header(respx_mock, make_client):
    route = respx_mock.get(ISSUES_URL).mock(return_value=httpx.Response(200, json=[]))
    client = make_client()
    client.get_json("repos/octo/repo/issues")
    assert "Authorization" not in route.calls[0].request.headers
    assert client.has_token is False


def test_token_never_in_repr_or_cache(respx_mock, make_client, cache_dir):
    respx_mock.get(ISSUES_URL).mock(return_value=httpx.Response(200, json=[]))
    client = make_client(token="secret-token-xyz")
    client.get_json("repos/octo/repo/issues")

    assert "secret-token-xyz" not in repr(client)
    for path in cache_dir.iterdir():
        assert "secret-token-xyz" not in path.read_text()


# --- read-only guarantee --------------------------------------------------


def test_client_has_no_write_methods():
    forbidden = {"post", "patch", "put", "delete", "request", "send"}
    names = {name.lower() for name in dir(GitHubClient)}
    assert not names & forbidden
    # And the module source never calls a write method on anything.
    source = inspect.getsource(github_client)
    for verb in ("post", "patch", "put", "delete"):
        assert f".{verb}(" not in source


@pytest.mark.parametrize("method", ["POST", "PATCH", "PUT", "DELETE"])
def test_underlying_http_client_blocks_writes(respx_mock, make_client, method):
    route = respx_mock.route(method=method, url__startswith="https://api.github.com/").mock(
        return_value=httpx.Response(201)
    )
    client = make_client()
    with pytest.raises(ReadOnlyViolation):
        client._http.request(method, ISSUES_URL, json={"title": "x"})
    assert route.call_count == 0  # blocked before it reached the (mock) network


def test_absolute_urls_must_be_github_api(make_client):
    with pytest.raises(ValueError):
        make_client().get_json("https://evil.example/repos")
