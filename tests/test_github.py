"""The client: cache, pagination, rate limits. All on a fake network."""

from __future__ import annotations

import http.client
import http.server
import json
import threading
import urllib.request
from datetime import timedelta, timezone
from itertools import islice
from pathlib import Path

import pytest

from helpers import T0, rate_headers
from mergeodds import __version__
from mergeodds.github import (
    API_URL,
    LONG_MAX_AGE,
    RAW_URL,
    GitHub,
    GitHubError,
    NotFound,
    OfflineMiss,
    RateLimited,
    UnexpectedAnswer,
    _SameHostAuthRedirect,
    build_url,
    cache_path,
    default_cache_dir,
    format_time,
    parse_time,
)

REPO = f"{API_URL}/repos/octo/demo"


# ------------------------------------------------------------------- helpers


def test_build_url_sorts_parameters_and_drops_none():
    url = build_url(API_URL, "/repos/a/b/pulls", {"state": "all", "per_page": 100, "page": None})
    assert url == "https://api.github.com/repos/a/b/pulls?per_page=100&state=all"


def test_build_url_keeps_an_absolute_url():
    absolute = "https://api.github.com/repositories/1/pulls?page=2"
    assert build_url(API_URL, absolute) == absolute
    assert build_url(API_URL, absolute, {"x": 1}) == absolute + "&x=1"


def test_build_url_encodes_values():
    url = build_url(API_URL, "/search/issues", {"q": "repo:a/b is:pr created:>=2026-07-15"})
    assert url.endswith("?q=repo%3Aa%2Fb+is%3Apr+created%3A%3E%3D2026-07-15")


def test_cache_path_is_readable_and_unique_per_url(tmp_path):
    one = cache_path(tmp_path, f"{REPO}/pulls?per_page=100&state=all")
    two = cache_path(tmp_path, f"{REPO}/pulls?per_page=100&state=open")
    assert one.parent == tmp_path / "v1" / "api.github.com" / "repos" / "octo" / "demo"
    assert one.name.startswith("pulls__per_page=100&state=all__")
    assert one.suffix == ".json"
    assert one != two


def test_cache_path_has_no_unsafe_characters(tmp_path):
    path = cache_path(tmp_path, f"{REPO}/actions/runs?created=%3E%3D2026-07-15&x=a/b")
    assert "%" not in path.name and "/" not in path.name and ">" not in path.name


def test_cache_path_differs_for_urls_that_differ_only_in_case(tmp_path):
    upper = cache_path(tmp_path, "https://raw.githubusercontent.com/o/r/HEAD/README.md")
    lower = cache_path(tmp_path, "https://raw.githubusercontent.com/o/r/HEAD/readme.md")
    assert upper.name.lower() != lower.name.lower()


def test_time_round_trip():
    stamp = parse_time("2026-11-17T08:01:02Z")
    assert stamp.tzinfo is not None and stamp.utcoffset() == timedelta(0)
    assert format_time(stamp) == "2026-11-17T08:01:02Z"
    assert format_time(stamp.astimezone(timezone(timedelta(hours=5)))) == "2026-11-17T08:01:02Z"


def test_default_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("MERGEODDS_CACHE_DIR", str(tmp_path / "explicit"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert default_cache_dir() == tmp_path / "explicit"
    monkeypatch.delenv("MERGEODDS_CACHE_DIR")
    assert default_cache_dir() == tmp_path / "xdg" / "mergeodds"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert default_cache_dir() == Path.home() / ".cache" / "mergeodds"


# --------------------------------------------------------------------- cache


def test_second_get_comes_from_the_cache(gh, transport):
    transport.add(REPO, {"full_name": "octo/demo"})
    first = gh.get("/repos/octo/demo")
    second = gh.get("/repos/octo/demo")
    assert first.data == second.data == {"full_name": "octo/demo"}
    assert (first.from_cache, second.from_cache) == (False, True)
    assert len(transport.calls) == 1
    assert (gh.network_requests, gh.api_requests, gh.cache_hits) == (1, 1, 1)


def test_the_cache_survives_a_new_client(make_client, transport):
    transport.add(REPO, {"full_name": "octo/demo"})
    make_client().get("/repos/octo/demo")
    again = make_client()
    assert again.get("/repos/octo/demo").from_cache
    assert again.network_requests == 0
    assert len(transport.calls) == 1


def test_an_entry_older_than_max_age_is_fetched_again(gh, transport, clock):
    transport.add(REPO, {"n": 1}, headers={"etag": 'W/"abc"'})
    transport.add(REPO, {"n": 2})
    assert gh.get("/repos/octo/demo").data == {"n": 1}
    clock.advance(hours=23)
    assert gh.get("/repos/octo/demo").data == {"n": 1}
    clock.advance(hours=2)
    assert gh.get("/repos/octo/demo").data == {"n": 2}
    assert len(transport.calls) == 2
    assert transport.calls[1][1]["If-None-Match"] == 'W/"abc"'
    assert "If-None-Match" not in transport.calls[0][1]


def test_not_modified_keeps_the_data_and_renews_the_entry(gh, transport, clock):
    transport.add(REPO, {"n": 1}, headers={"etag": '"abc"'})
    transport.add(REPO, b"", status=304)
    gh.get("/repos/octo/demo")
    clock.advance(hours=30)
    renewed = gh.get("/repos/octo/demo")
    assert renewed.data == {"n": 1}
    assert renewed.fetched_at == clock()
    assert not renewed.from_cache
    clock.advance(hours=1)
    assert gh.get("/repos/octo/demo").from_cache
    assert len(transport.calls) == 2


def test_max_age_can_be_set_per_call(gh, transport, clock):
    transport.add(REPO, {"n": 1})
    gh.get("/repos/octo/demo", max_age=LONG_MAX_AGE)
    clock.advance(days=29)
    assert gh.get("/repos/octo/demo", max_age=LONG_MAX_AGE).from_cache
    clock.advance(days=2)
    assert not gh.get("/repos/octo/demo", max_age=LONG_MAX_AGE).from_cache


def test_a_long_lived_entry_from_before_a_given_time_gets_the_normal_age(gh, transport, clock):
    transport.add(REPO, {"n": 1})
    transport.add(REPO, {"n": 2})
    gh.get("/repos/octo/demo", max_age=LONG_MAX_AGE)
    settled = clock() + timedelta(days=2)

    # Stored before that time: the entry lives for a day, as any other does.
    clock.advance(hours=20)
    early = gh.get("/repos/octo/demo", max_age=LONG_MAX_AGE, fetched_after=settled)
    assert (early.from_cache, early.data) == (True, {"n": 1})
    clock.advance(days=4)
    late = gh.get("/repos/octo/demo", max_age=LONG_MAX_AGE, fetched_after=settled)
    assert (late.from_cache, late.data) == (False, {"n": 2})

    # The new entry was stored after that time, so the long age applies to it.
    clock.advance(days=20)
    assert gh.get("/repos/octo/demo", max_age=LONG_MAX_AGE, fetched_after=settled).from_cache
    assert len(transport.calls) == 2


def test_offline_reads_an_entry_from_before_that_time_all_the_same(make_client, transport, clock):
    transport.add(REPO, {"n": 1})
    make_client().get("/repos/octo/demo")
    clock.advance(days=9)
    offline = make_client(offline=True)
    answer = offline.get("/repos/octo/demo", max_age=LONG_MAX_AGE, fetched_after=clock())
    assert answer.data == {"n": 1}
    assert len(transport.calls) == 1


def test_paginate_passes_the_time_on_to_every_page(gh, transport, clock):
    page2 = f"{API_URL}/repositories/7/issues/1/timeline?page=2"
    first = transport.api(
        "/repos/octo/demo/issues/1/timeline", [1], headers={"link": f'<{page2}>; rel="next"'}
    )
    transport.add(page2, [2])

    def read():
        pages = gh.paginate(
            "/repos/octo/demo/issues/1/timeline",
            max_age=LONG_MAX_AGE,
            fetched_after=T0 + timedelta(days=2),
        )
        return [page.data for page in pages]

    assert read() == [[1], [2]]
    clock.advance(days=5)
    assert read() == [[1], [2]]
    assert transport.urls == [first, page2, first, page2]
    clock.advance(days=5)
    assert read() == [[1], [2]]
    assert len(transport.calls) == 4


def test_refresh_ignores_a_fresh_entry(make_client, transport):
    transport.add(REPO, {"n": 1})
    transport.add(REPO, {"n": 2})
    make_client().get("/repos/octo/demo")
    assert make_client(refresh=True).get("/repos/octo/demo").data == {"n": 2}


def test_offline_never_touches_the_network(make_client, transport, clock):
    transport.add(REPO, {"n": 1})
    make_client().get("/repos/octo/demo")
    clock.advance(days=400)
    offline = make_client(offline=True)
    assert offline.get("/repos/octo/demo").data == {"n": 1}
    with pytest.raises(OfflineMiss) as caught:
        offline.get("/repos/octo/other")
    assert caught.value.url == f"{API_URL}/repos/octo/other"
    assert len(transport.calls) == 1
    assert offline.check_rate_limit() is None


def test_offline_wins_over_refresh(make_client, transport):
    transport.add(REPO, {"n": 1})
    make_client().get("/repos/octo/demo")
    both = make_client(offline=True, refresh=True)
    assert both.get("/repos/octo/demo").from_cache


def test_not_found_is_raised_and_remembered(gh, transport):
    with pytest.raises(NotFound) as caught:
        gh.get("/repos/octo/missing")
    assert caught.value.status == 404
    with pytest.raises(NotFound):
        gh.get("/repos/octo/missing")
    assert len(transport.calls) == 1
    allowed = gh.get("/repos/octo/missing", allow_404=True)
    assert (allowed.status, allowed.data) == (404, None)


def test_an_unexpected_status_is_an_error_and_is_not_cached(gh, transport):
    transport.add(REPO, {"message": "Validation Failed"}, status=422)
    with pytest.raises(GitHubError) as caught:
        gh.get("/repos/octo/demo")
    assert caught.value.status == 422
    assert not isinstance(caught.value, NotFound | RateLimited)
    assert not gh.is_cached("/repos/octo/demo")


def test_a_forbidden_reply_that_is_no_rate_limit_is_an_error(gh, transport):
    headers = rate_headers(41, T0 + timedelta(minutes=30))
    transport.add(REPO, {"message": "Resource not accessible"}, status=403, headers=headers)
    with pytest.raises(GitHubError) as caught:
        gh.get("/repos/octo/demo")
    assert caught.value.status == 403
    assert not isinstance(caught.value, RateLimited)
    assert len(transport.calls) == 1


def test_slim_runs_before_the_response_is_stored(gh, transport, tmp_path):
    transport.add(REPO, {"full_name": "octo/demo", "secret_noise": "x" * 50})
    reply = gh.get("/repos/octo/demo", slim=lambda data: {"full_name": data["full_name"]})
    assert reply.data == {"full_name": "octo/demo"}
    stored = cache_path(tmp_path / "cache", REPO).read_text()
    assert "secret_noise" not in stored
    assert json.loads(stored)["data"] == {"full_name": "octo/demo"}


def test_a_damaged_cache_file_is_read_as_a_miss(gh, transport, tmp_path):
    transport.add(REPO, {"n": 1})
    target = cache_path(tmp_path / "cache", REPO)
    target.parent.mkdir(parents=True)
    target.write_text("{not json")
    assert gh.get("/repos/octo/demo").data == {"n": 1}
    assert json.loads(target.read_text())["data"] == {"n": 1}


def test_an_entry_stored_for_another_url_is_not_used(gh, transport, tmp_path):
    transport.add(REPO, {"n": 1})
    target = cache_path(tmp_path / "cache", REPO)
    target.parent.mkdir(parents=True)
    entry = {"url": "https://example.invalid/", "status": 200, "fetched_at": format_time(T0)}
    target.write_text(json.dumps(entry))
    assert gh.get("/repos/octo/demo").data == {"n": 1}


def test_is_cached(gh, transport, clock):
    transport.api("/repos/octo/demo/pulls", [], {"state": "all"})
    assert not gh.is_cached("/repos/octo/demo/pulls", {"state": "all"})
    gh.get("/repos/octo/demo/pulls", {"state": "all"})
    assert gh.is_cached("/repos/octo/demo/pulls", {"state": "all"})
    assert not gh.is_cached("/repos/octo/demo/pulls", {"state": "open"})
    clock.advance(hours=25)
    assert not gh.is_cached("/repos/octo/demo/pulls", {"state": "all"})


def test_the_dates_of_the_oldest_and_the_newest_answer_are_kept(gh, transport, clock):
    transport.add(REPO, {"n": 1})
    transport.add(f"{REPO}/branches/main", {"name": "main"})
    gh.get("/repos/octo/demo")
    first = clock()
    clock.advance(hours=3)
    gh.get("/repos/octo/demo/branches/main")
    gh.get("/repos/octo/demo")
    assert (gh.oldest_data, gh.newest_data) == (first, clock())


def test_the_counters_can_start_again_and_the_budget_is_kept(gh, transport, clock):
    reset = clock() + timedelta(minutes=40)
    transport.add(REPO, {"n": 1}, headers=rate_headers(41, reset))
    gh.get("/repos/octo/demo")
    gh.get("/repos/octo/demo")
    assert (gh.network_requests, gh.api_requests, gh.cache_hits) == (1, 1, 1)
    assert gh.oldest_data == clock()

    gh.reset_counters()
    assert (gh.network_requests, gh.api_requests, gh.cache_hits, gh.stale_served) == (0, 0, 0, 0)
    assert (gh.oldest_data, gh.newest_data) == (None, None)
    assert gh.remaining() == 41

    clock.advance(hours=1)
    gh.get("/repos/octo/demo")
    assert (gh.network_requests, gh.cache_hits) == (0, 1)
    assert gh.oldest_data == clock() - timedelta(hours=1)


# ------------------------------------------------------------------- headers


def test_requests_identify_the_tool_and_nothing_else(gh, transport):
    transport.add(REPO, {})
    gh.get("/repos/octo/demo")
    headers = transport.calls[0][1]
    assert headers["User-Agent"] == f"mergeodds/{__version__}"
    assert headers["Accept"] == "application/vnd.github+json"
    assert headers["X-GitHub-Api-Version"] == "2022-11-28"
    assert "Authorization" not in headers
    assert not gh.authenticated


def test_the_token_goes_to_the_api_host_only(make_client, transport):
    client = make_client(token="secret-token")
    transport.add(REPO, {})
    transport.raw("/octo/demo/abc123/docs/My%20File.md", "hello")
    client.get("/repos/octo/demo")
    assert client.raw_file("octo", "demo", "abc123", "docs/My File.md") == "hello"
    api_call, raw_call = transport.calls
    assert api_call[1]["Authorization"] == "Bearer secret-token"
    assert raw_call[0] == "https://raw.githubusercontent.com/octo/demo/abc123/docs/My%20File.md"
    assert "Authorization" not in raw_call[1]
    assert "X-GitHub-Api-Version" not in raw_call[1]
    assert client.authenticated
    assert (client.network_requests, client.api_requests) == (2, 1)


def test_an_empty_token_counts_as_no_token(make_client):
    assert not make_client(token="").authenticated


def test_a_missing_raw_file_is_none_and_is_remembered(gh, transport):
    assert gh.raw_file("octo", "demo", "abc123", "AI_POLICY.md") is None
    assert gh.raw_file("octo", "demo", "abc123", "AI_POLICY.md") is None
    assert len(transport.calls) == 1
    assert gh.api_requests == 0


def test_a_file_at_a_commit_is_kept_long_and_a_file_at_a_branch_is_not(gh, transport, clock):
    commit = "a" * 40
    transport.raw(f"/octo/demo/{commit}/CONTRIBUTING.md", "pinned")
    transport.raw("/octo/.github/HEAD/CONTRIBUTING.md", "first")
    transport.raw("/octo/.github/HEAD/CONTRIBUTING.md", "second")
    assert gh.raw_file("octo", "demo", commit, "CONTRIBUTING.md") == "pinned"
    assert gh.raw_file("octo", ".github", "HEAD", "CONTRIBUTING.md") == "first"
    clock.advance(hours=23)
    assert gh.raw_file("octo", ".github", "HEAD", "CONTRIBUTING.md") == "first"
    clock.advance(days=3)
    assert gh.raw_file("octo", "demo", commit, "CONTRIBUTING.md") == "pinned"
    assert gh.raw_file("octo", ".github", "HEAD", "CONTRIBUTING.md") == "second"
    assert len(transport.calls) == 3


def test_a_redirect_to_another_host_loses_the_token():
    handler = _SameHostAuthRedirect()
    request = urllib.request.Request(REPO, headers={"Authorization": "Bearer secret-token"})
    elsewhere = handler.redirect_request(
        request, None, 302, "Found", {}, "https://objects.githubusercontent.com/x"
    )
    same_host = handler.redirect_request(
        request, None, 301, "Moved", {}, f"{API_URL}/repositories/1"
    )
    assert "Authorization" not in elsewhere.headers
    assert same_host.headers["Authorization"] == "Bearer secret-token"


# ---------------------------------------------------------------- pagination


def test_paginate_follows_the_next_link(gh, transport):
    page2 = f"{API_URL}/repositories/7/pulls?page=2&per_page=2"
    page3 = f"{API_URL}/repositories/7/pulls?page=3&per_page=2"
    transport.api(
        "/repos/octo/demo/pulls",
        [1, 2],
        {"per_page": 2},
        headers={"link": f'<{page2}>; rel="next", <{page3}>; rel="last"'},
    )
    transport.add(page2, [3, 4], headers={"link": f'<{page3}>; rel="next"'})
    transport.add(page3, [5], headers={"link": f'<{page2}>; rel="prev"'})
    pages = [page.data for page in gh.paginate("/repos/octo/demo/pulls", {"per_page": 2})]
    assert pages == [[1, 2], [3, 4], [5]]
    assert transport.urls == [f"{REPO}/pulls?per_page=2", page2, page3]


def test_paginate_stops_at_max_pages_and_resumes_from_the_cache(gh, transport):
    page2 = f"{API_URL}/repositories/7/pulls?page=2"
    transport.api("/repos/octo/demo/pulls", [1], headers={"link": f'<{page2}>; rel="next"'})
    transport.add(page2, [2])
    assert [p.data for p in gh.paginate("/repos/octo/demo/pulls", max_pages=1)] == [[1]]
    assert len(transport.calls) == 1
    assert [p.data for p in gh.paginate("/repos/octo/demo/pulls")] == [[1], [2]]
    assert len(transport.calls) == 2


def test_paginate_does_not_follow_a_link_to_a_page_it_has_read(gh, transport):
    # That page comes from the cache each time, so the list would never end.
    page2 = f"{API_URL}/repositories/7/pulls?page=2"
    page3 = f"{API_URL}/repositories/7/pulls?page=3"
    transport.api("/repos/octo/demo/pulls", [1], headers={"link": f'<{page2}>; rel="next"'})
    transport.add(page2, [2], headers={"link": f'<{page3}>; rel="next"'})
    transport.add(page3, [3], headers={"link": f'<{page2}>; rel="next"'})
    read = []
    with pytest.raises(UnexpectedAnswer) as caught:
        for page in islice(gh.paginate("/repos/octo/demo/pulls"), 10):
            read.append(page.data)
    assert read == [[1], [2], [3]]
    assert "page 3 of the list" in str(caught.value) and page2 in str(caught.value)
    assert len(transport.calls) == 3


def test_paginate_does_not_follow_a_page_that_names_itself(gh, transport):
    url = f"{REPO}/pulls"
    transport.api("/repos/octo/demo/pulls", [1], headers={"link": f'<{url}>; rel="next"'})
    with pytest.raises(UnexpectedAnswer, match="page 1 of the list"):
        list(islice(gh.paginate("/repos/octo/demo/pulls"), 10))
    assert len(transport.calls) == 1


@pytest.mark.parametrize(
    "link",
    [
        "https://api.github.com/repos/octo/demo/pulls?per_page=2&state=all&page=1",
        # GitHub's own links name the repository by its id.
        "https://api.github.com/repositories/7/pulls?per_page=2&state=all&page=1",
        "https://api.github.com/repositories/7/pulls?page=1&state=all&per_page=2",
        "https://api.github.com/repositories/7/pulls?per_page=2&state=all",
        "https://api.github.com/repositories/7/pulls?per_page=2&state=all&page=01",
        "https://api.github.com/repositories/7/pulls?per_page=2&state=all&page=0",
        "https://API.GitHub.com/repos/Octo/Demo/pulls?per_page=2&state=all&page=1",
    ],
)
def test_a_link_back_to_the_first_page_is_known_at_once(gh, transport, link):
    # The address of the first page has no "page=1", so the two are written differently.
    query = {"state": "all", "per_page": 2}
    transport.api(
        "/repos/octo/demo/pulls", [1, 2], query, headers={"link": f'<{link}>; rel="next"'}
    )
    transport.add(link, [1, 2], headers={"link": f'<{link}>; rel="next"'})
    read = []
    with pytest.raises(UnexpectedAnswer, match="page 1 of the list"):
        for page in islice(gh.paginate("/repos/octo/demo/pulls", query), 10):
            read.append(page.data)
    assert read == [[1, 2]]
    assert len(transport.calls) == 1


def test_a_link_back_to_page_one_from_a_later_page_is_known_at_once(gh, transport):
    page2 = f"{API_URL}/repositories/7/pulls?page=2"
    page1 = f"{API_URL}/repositories/7/pulls?page=1"
    transport.api("/repos/octo/demo/pulls", [1], headers={"link": f'<{page2}>; rel="next"'})
    transport.add(page2, [2], headers={"link": f'<{page1}>; rel="next"'})
    transport.add(page1, [1], headers={"link": f'<{page2}>; rel="next"'})
    with pytest.raises(UnexpectedAnswer, match="page 2 of the list"):
        list(islice(gh.paginate("/repos/octo/demo/pulls"), 10))
    assert len(transport.calls) == 2


def test_pages_that_differ_in_another_parameter_are_not_the_same(gh, transport):
    second = f"{API_URL}/repositories/7/pulls?after=abc"
    third = f"{API_URL}/repositories/7/pulls?after=def"
    transport.api("/repos/octo/demo/pulls", [1], headers={"link": f'<{second}>; rel="next"'})
    transport.add(second, [2], headers={"link": f'<{third}>; rel="next"'})
    transport.add(third, [3])
    assert [page.data for page in gh.paginate("/repos/octo/demo/pulls")] == [[1], [2], [3]]


def test_the_last_page_that_is_read_still_names_the_next_one(gh, transport):
    # That is how a caller knows that max_pages ended the reading, and not the list.
    page2 = f"{API_URL}/repositories/7/pulls?page=2"
    transport.api("/repos/octo/demo/pulls", [1], headers={"link": f'<{page2}>; rel="next"'})
    transport.add(page2, [2])
    *_, cut = gh.paginate("/repos/octo/demo/pulls", max_pages=1)
    *_, whole = gh.paginate("/repos/octo/demo/pulls", max_pages=2)
    assert (cut.next_url, whole.next_url) == (page2, None)


# --------------------------------------------------------------- rate limits


def test_remaining_requests_are_tracked_from_the_headers(gh, transport, clock):
    reset = T0 + timedelta(minutes=40)
    transport.add(REPO, {}, headers=rate_headers(57, reset))
    assert gh.remaining() is None
    gh.get("/repos/octo/demo")
    assert gh.remaining() == 57
    assert gh.reset_at() == reset
    clock.advance(minutes=41)
    assert gh.remaining() == 60


def test_the_primary_limit_raises_with_the_reset_time(gh, transport, clock):
    reset = T0 + timedelta(minutes=20)
    transport.add(
        REPO, {"message": "API rate limit exceeded"}, status=403, headers=rate_headers(0, reset)
    )
    transport.add(f"{REPO}/branches/main", {"name": "main"})
    with pytest.raises(RateLimited) as caught:
        gh.get("/repos/octo/demo")
    assert caught.value.resource == "core"
    assert caught.value.reset_at == reset
    assert caught.value.authenticated is False

    # Until the reset the client does not even ask.
    with pytest.raises(RateLimited):
        gh.get("/repos/octo/demo/branches/main")
    assert len(transport.calls) == 1

    clock.advance(minutes=21)
    assert gh.get("/repos/octo/demo/branches/main").data == {"name": "main"}


def test_a_429_with_no_budget_left_is_the_primary_limit(gh, transport):
    reset = T0 + timedelta(minutes=5)
    transport.add(REPO, {}, status=429, headers=rate_headers(0, reset))
    with pytest.raises(RateLimited) as caught:
        gh.get("/repos/octo/demo")
    assert caught.value.reset_at == reset


def test_an_expired_entry_is_served_when_the_limit_is_reached(gh, transport, clock):
    transport.add(REPO, {"n": 1})
    transport.add(REPO, {}, status=403, headers=rate_headers(0, T0 + timedelta(days=2)))
    gh.get("/repos/octo/demo")
    clock.advance(hours=30)
    stale = gh.get("/repos/octo/demo")
    assert stale.data == {"n": 1}
    assert stale.stale and stale.from_cache
    assert gh.stale_served == 1


def test_wait_mode_sleeps_until_the_reset(make_client, transport, sleeper, clock):
    reset = T0 + timedelta(minutes=10)
    transport.add(REPO, {}, status=403, headers=rate_headers(0, reset))
    transport.add(REPO, {"n": 1}, headers=rate_headers(59, reset + timedelta(hours=1)))
    messages: list[str] = []
    client = make_client(wait=True, log=messages.append)
    assert client.get("/repos/octo/demo").data == {"n": 1}
    assert sleeper.pauses == [602.0]
    assert clock() > reset
    assert "waiting 602s" in messages[0]
    assert client.remaining() == 59


def test_wait_mode_also_waits_before_asking_when_the_budget_is_known_to_be_empty(
    make_client, transport, sleeper
):
    reset = T0 + timedelta(minutes=3)
    transport.add(REPO, {"n": 1}, headers=rate_headers(0, reset))
    transport.add(f"{REPO}/branches/main", {"name": "main"})
    client = make_client(wait=True)
    client.get("/repos/octo/demo")
    assert sleeper.pauses == []
    client.get("/repos/octo/demo/branches/main")
    assert sleeper.pauses == [182.0]


def test_a_secondary_limit_is_retried_after_the_pause_github_asks_for(gh, transport, sleeper):
    transport.add(REPO, {"message": "slow down"}, status=403, headers={"retry-after": "7"})
    transport.add(REPO, {"n": 1})
    assert gh.get("/repos/octo/demo").data == {"n": 1}
    assert sleeper.pauses == [7.0]


def test_a_secondary_limit_without_a_header_backs_off(gh, transport, sleeper):
    body = {"message": "You have exceeded a secondary rate limit. Please wait."}
    transport.add(REPO, body, status=403)
    transport.add(REPO, body, status=403)
    transport.add(REPO, {"n": 1})
    assert gh.get("/repos/octo/demo").data == {"n": 1}
    assert sleeper.pauses == [30.0, 60.0]


def test_a_secondary_limit_that_does_not_clear_gives_up(gh, transport, sleeper):
    transport.add(REPO, {"message": "slow down"}, status=429, headers={"retry-after": "500"})
    with pytest.raises(RateLimited) as caught:
        gh.get("/repos/octo/demo")
    assert caught.value.reset_at is None
    assert sleeper.pauses == [120.0, 120.0, 120.0]
    assert len(transport.calls) == 4


def test_search_has_its_own_budget(gh, transport):
    reset = T0 + timedelta(minutes=1)
    transport.api(
        "/search/issues", {}, {"q": "x"}, status=403, headers=rate_headers(0, reset, 10, "search")
    )
    transport.add(REPO, {"n": 1}, headers=rate_headers(50, reset))
    with pytest.raises(RateLimited) as caught:
        gh.get("/search/issues", {"q": "x"})
    assert caught.value.resource == "search"
    assert gh.get("/repos/octo/demo").data == {"n": 1}
    assert gh.remaining("search") == 0
    assert gh.remaining() == 50


def test_check_rate_limit_asks_github(gh, transport):
    reset = int((T0 + timedelta(minutes=30)).timestamp())
    body = {"resources": {"core": {"limit": 60, "remaining": 12, "reset": reset}}}
    transport.api("/rate_limit", body)
    assert gh.check_rate_limit() == 12
    assert gh.remaining() == 12
    # The call is free on GitHub's side and is not counted here either.
    assert gh.api_requests == 0


def test_check_rate_limit_survives_a_broken_answer(gh, transport):
    transport.api("/rate_limit", "<html>", status=200)
    assert gh.check_rate_limit() is None


# ------------------------------------------------------------------- retries


def test_server_errors_are_retried(gh, transport, sleeper):
    transport.add(REPO, "bad gateway", status=502)
    transport.add(REPO, "bad gateway", status=502)
    transport.add(REPO, {"n": 1})
    assert gh.get("/repos/octo/demo").data == {"n": 1}
    assert sleeper.pauses == [1.5, 2.25]


def test_a_server_error_that_persists_is_reported(gh, transport, sleeper):
    transport.add(REPO, "down", status=503)
    with pytest.raises(GitHubError) as caught:
        gh.get("/repos/octo/demo")
    assert caught.value.status == 503
    assert len(transport.calls) == 4
    assert len(sleeper.pauses) == 3


def test_network_failures_are_retried_then_reported(gh, transport, sleeper):
    transport.fail(REPO, OSError("connection reset"))
    with pytest.raises(GitHubError) as caught:
        gh.get("/repos/octo/demo")
    assert "network error" in str(caught.value)
    assert caught.value.status is None
    assert len(transport.calls) == 3
    assert sleeper.pauses == [2.0, 4.0]
    assert gh.network_requests == 0


def test_a_network_failure_followed_by_success(gh, transport):
    transport.fail(REPO, TimeoutError("timed out"))
    transport.add(REPO, {"n": 1})
    assert gh.get("/repos/octo/demo").data == {"n": 1}


# ------------------------------------------- independent review, 2026-12-09


def test_two_writers_of_one_entry_do_not_get_in_each_others_way(gh, tmp_path):
    # Two runs that write the same entry at once each used to rename the other's
    # half-written file, and one of them failed.
    errors: list[BaseException] = []

    def writer(tag: str) -> None:
        for number in range(200):
            entry = {"url": REPO, "status": 200, "fetched_at": "2026-12-09T00:00:00Z"}
            entry.update({"etag": None, "next": None, "data": {"n": number, "by": tag}})
            try:
                gh._write_cache(REPO, entry)
            except OSError as error:
                errors.append(error)

    threads = [threading.Thread(target=writer, args=(tag,)) for tag in "ab"]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    stored = json.loads(cache_path(tmp_path / "cache", REPO).read_text())
    assert stored["data"]["n"] == 199
    assert list((tmp_path / "cache").rglob("*.tmp")) == []


def test_a_failed_write_leaves_no_temporary_file(gh, tmp_path, monkeypatch):
    def refuse(source, target):
        raise PermissionError("read-only")

    monkeypatch.setattr("mergeodds.github.os.replace", refuse)
    with pytest.raises(PermissionError):
        gh._write_cache(REPO, {"url": REPO, "data": {}})
    assert list((tmp_path / "cache").rglob("*.tmp")) == []


def test_a_200_answer_that_is_not_json_is_an_error_and_is_not_cached(gh, transport):
    transport.add(REPO, "<html><body>Unicorn!</body></html>")
    with pytest.raises(GitHubError) as caught:
        gh.get("/repos/octo/demo")
    assert "is not JSON" in str(caught.value)
    assert caught.value.status == 200
    assert not gh.is_cached("/repos/octo/demo")


# ----------------------------------------------------- broken and odd answers


@pytest.mark.parametrize(
    "error",
    [
        http.client.IncompleteRead(b"x" * 13, 5000),
        http.client.BadStatusLine("odd"),
        http.client.RemoteDisconnected("closed without an answer"),
        http.client.LineTooLong("header line"),
        http.client.CannotSendRequest(),
    ],
)
def test_a_connection_that_breaks_off_is_tried_again_and_then_reported(
    gh, transport, sleeper, error
):
    transport.fail(REPO, error)
    with pytest.raises(GitHubError, match="network error for .*: .+") as caught:
        gh.get("/repos/octo/demo")
    assert caught.value.status is None
    assert len(transport.calls) == 3
    assert sleeper.pauses == [2.0, 4.0]


def test_an_answer_that_breaks_off_once_costs_one_more_request(gh, transport):
    transport.fail(REPO, http.client.IncompleteRead(b"x", 50))
    transport.add(REPO, {"n": 1})
    assert gh.get("/repos/octo/demo").data == {"n": 1}


@pytest.mark.parametrize(
    "body", [[], None, "text", {"resources": []}, {"resources": {"core": {"limit": 60}}}]
)
def test_check_rate_limit_survives_an_odd_answer(gh, transport, body):
    transport.api("/rate_limit", body)
    assert gh.check_rate_limit() is None


def test_check_rate_limit_survives_a_connection_that_breaks_off(gh, transport):
    transport.fail(f"{API_URL}/rate_limit", http.client.IncompleteRead(b"x", 50))
    assert gh.check_rate_limit() is None


def test_a_retry_after_header_can_be_a_date(gh, transport, sleeper):
    transport.add(REPO, {}, status=429, headers={"retry-after": "Mon, 01 Jun 2026 12:01:00 GMT"})
    transport.add(REPO, {"n": 1})
    assert gh.get("/repos/octo/demo").data == {"n": 1}
    assert sleeper.pauses == [30.0]


@pytest.mark.parametrize("reset", ["soon", "nan", "-1", "1e300"])
def test_a_reset_time_that_is_no_number_is_not_known(gh, transport, reset):
    headers = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": reset}
    transport.add(REPO, {}, status=403, headers=headers)
    with pytest.raises(RateLimited, match="an unknown time") as caught:
        gh.get("/repos/octo/demo")
    assert caught.value.reset_at is None


def test_a_slimmer_that_refuses_the_answer_names_the_address(gh, transport):
    def refuse(data):
        raise UnexpectedAnswer("the list is not a JSON list")

    transport.add(REPO, {"message": "odd"})
    with pytest.raises(GitHubError, match=f"{REPO}, but the list is not a JSON list"):
        gh.get("/repos/octo/demo", slim=refuse)
    assert not gh.is_cached("/repos/octo/demo")


@pytest.mark.parametrize(
    "entry",
    [
        "[1, 2]",
        "null",
        json.dumps({"url": REPO}),
        json.dumps({"url": REPO, "status": 200, "fetched_at": "yesterday"}),
        json.dumps({"url": REPO, "status": 200, "fetched_at": "2026-06-01T12:00:00"}),
        json.dumps({"url": REPO, "status": None, "fetched_at": format_time(T0)}),
    ],
)
def test_a_cache_file_with_other_content_is_read_as_a_miss(gh, transport, tmp_path, entry):
    transport.add(REPO, {"n": 1})
    target = cache_path(tmp_path / "cache", REPO)
    target.parent.mkdir(parents=True)
    target.write_text(entry)
    assert gh.get("/repos/octo/demo").data == {"n": 1}


def test_a_cache_folder_that_cannot_be_written_is_said_once(make_client, transport, tmp_path):
    (tmp_path / "file").write_text("")
    said: list[str] = []
    client = make_client(cache_dir=tmp_path / "file" / "cache", log=said.append)
    transport.add(REPO, {"n": 1})
    transport.add(f"{REPO}/branches/main", {"n": 2})
    assert client.get("/repos/octo/demo").data == {"n": 1}
    assert client.get("/repos/octo/demo/branches/main").data == {"n": 2}
    assert len(said) == 1 and "cannot be written" in said[0]


# ---------------------------------------------------------- where the token goes


@pytest.mark.parametrize(
    ("address", "carries_the_token"),
    [
        (f"{API_URL}/repositories/7/pulls?page=2", True),
        ("https://API.github.com:443/repositories/7/pulls?page=2", True),
        # The address only starts with the same characters.
        ("https://api.github.com.example.net/pulls?page=2", False),
        ("https://api.github.com@example.net/pulls?page=2", False),
        ("https://api.github.community/pulls?page=2", False),
        # Another scheme or port.
        ("http://api.github.com/repositories/7/pulls?page=2", False),
        ("https://api.github.com:8443/repositories/7/pulls?page=2", False),
    ],
)
def test_only_the_api_host_gets_the_token(make_client, transport, address, carries_the_token):
    client = make_client(token="made-up-token")
    transport.add(REPO, [1], headers={"link": f'<{address}>; rel="next"'})
    transport.add(address, [2])
    assert [page.data for page in client.paginate("/repos/octo/demo")] == [[1], [2]]
    first, second = transport.calls
    assert first[1]["Authorization"] == "Bearer made-up-token"
    assert ("Authorization" in second[1]) is carries_the_token
    assert client.api_requests == 1 + carries_the_token


@pytest.mark.parametrize("address", ["https://[broken/pulls", "https://host:port/x", "https:///x"])
def test_a_next_page_without_a_usable_address_is_an_error(gh, transport, address):
    transport.add(REPO, [1], headers={"link": f'<{address}>; rel="next"'})
    with pytest.raises(GitHubError, match="not a web address"):
        list(gh.paginate("/repos/octo/demo"))


class _Local(http.server.BaseHTTPRequestHandler):
    """A server on this computer that notes each request and can redirect or break off."""

    def do_GET(self):
        self.server.seen.append((self.path, self.headers.get("Authorization")))
        target = self.server.redirects.get(self.path)
        body = b"{}"
        self.send_response(302 if target else 200)
        if target:
            self.send_header("Location", target)
        self.send_header("Content-Length", "5000" if self.path == "/broken" else str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_servers(monkeypatch):
    """Two servers on 127.0.0.1 with different ports."""
    monkeypatch.setenv("no_proxy", "*")
    servers = []
    for _ in range(2):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Local)
        server.seen, server.redirects = [], {}
        server.url = f"http://127.0.0.1:{server.server_port}"
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
    yield servers
    for server in servers:
        server.shutdown()
        server.server_close()


def test_a_redirect_keeps_the_token_on_the_same_server_only(local_servers, tmp_path):
    api, other = local_servers
    api.redirects = {"/moved": f"{api.url}/here", "/away": f"{other.url}/there"}
    other.redirects = {"/there": f"{api.url}/back"}
    client = GitHub(token="made-up-token", cache_dir=tmp_path, api_url=api.url)
    assert client.get("/moved").data == {}
    assert api.seen == [("/moved", "Bearer made-up-token"), ("/here", "Bearer made-up-token")]
    api.seen.clear()
    # The other port is another server. A redirect back does not bring the token back.
    assert client.get("/away").data == {}
    assert other.seen == [("/there", None)]
    assert api.seen == [("/away", "Bearer made-up-token"), ("/back", None)]


def test_a_redirect_to_another_scheme_loses_the_token():
    request = urllib.request.Request(REPO, headers={"Authorization": "Bearer made-up-token"})
    plain = _SameHostAuthRedirect().redirect_request(
        request, None, 301, "Moved", {}, REPO.replace("https:", "http:")
    )
    assert not plain.has_header("Authorization")


def test_an_answer_shorter_than_announced_is_reported(local_servers, tmp_path, sleeper):
    api, _other = local_servers
    client = GitHub(cache_dir=tmp_path, api_url=api.url, sleep=sleeper)
    with pytest.raises(GitHubError, match="IncompleteRead"):
        client.get("/broken")
    assert len(api.seen) == 3


# ------------------------------------------------------------------ cache paths


@pytest.mark.parametrize(
    "address",
    [
        f"{API_URL}/repos/foo/..",
        f"{API_URL}/repos/foo/../../../../../etc/passwd",
        f"{RAW_URL}/a/./../.../..../x.md",
        f"{RAW_URL}/a/%2e%2e/%2e%2e/x.md",
        f"{RAW_URL}/a/..\\..\\x.md?..",
        "https://../../x",
        "https://host/..?../..",
    ],
)
def test_every_cache_path_is_inside_the_cache_folder(tmp_path, address):
    root = tmp_path / "cache"
    path = cache_path(root, address)
    assert ".." not in path.parts
    assert path.resolve().is_relative_to(root.resolve())


def test_a_name_that_starts_with_a_dot_keeps_its_folder(tmp_path):
    path = cache_path(tmp_path, f"{RAW_URL}/octo/.github/HEAD/AI_POLICY.md")
    assert (
        path.parent == tmp_path / "v1" / "raw.githubusercontent.com" / "octo" / ".github" / "HEAD"
    )
