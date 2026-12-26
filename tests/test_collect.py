"""Fetching: what is asked for, what is kept, and what happens when reading has to stop."""

from __future__ import annotations

from datetime import timedelta

import pytest

from helpers import (
    LIST_PARAMS,
    T0,
    DemoRepo,
    api_action,
    api_comment,
    api_commit,
    api_pull,
    api_review,
    api_user,
    held_run,
    rate_headers,
)
from mergeodds import policy
from mergeodds.collect import (
    KIND_CLA_FILE,
    KIND_DCO_FILE,
    KIND_WORKFLOW,
    ListingIncomplete,
    ListingTooLarge,
    Options,
    classify_path,
    collect,
    describe_window,
    estimate_pull_count,
    fetch_files,
    fetch_pulls,
    fetch_timeline,
    pull_from_json,
    slim_branch,
    slim_check_runs,
    slim_pull,
    slim_pulls,
    slim_repo,
    slim_rules,
    slim_runs,
    slim_search_count,
    slim_status,
    slim_timeline,
    slim_tree,
    slimmer_for,
)
from mergeodds.github import API_URL, GitHubError, NotFound, build_url, format_time
from mergeodds.metrics import INSIDE, OUTSIDE, sample_order

NOW = T0  # 2026-06-01 12:00 UTC, the time on the test clock
SINCE = NOW - timedelta(days=90)  # 2026-03-03
SINCE_DAY = "2026-03-03"


def options(**overrides) -> Options:
    values = {"since": SINCE, "until": NOW, "sample": None, "inside_sample": None}
    values.update(overrides)
    return Options(**values)


@pytest.fixture
def demo(transport) -> DemoRepo:
    return DemoRepo(transport)


def small_repo(demo: DemoRepo) -> None:
    """Five pull requests, one branch rule, a CONTRIBUTING file and one held run."""
    demo.repo()
    demo.pulls(
        [
            api_pull(5, "newcomer", "NONE", created="2026-05-20T10:00:00Z"),
            api_pull(
                4, "dependabot[bot]", "CONTRIBUTOR", created="2026-05-10T10:00:00Z", account="Bot"
            ),
            api_pull(
                3,
                "regular",
                "CONTRIBUTOR",
                created="2026-05-01T10:00:00Z",
                merged="2026-05-02T10:00:00Z",
                sha="a" * 40,
            ),
            api_pull(
                2,
                "maintainer",
                "MEMBER",
                created="2026-04-20T10:00:00Z",
                merged="2026-04-20T12:00:00Z",
            ),
            api_pull(
                1,
                "drive-by",
                "FIRST_TIME_CONTRIBUTOR",
                created="2026-04-01T10:00:00Z",
                closed="2026-04-03T10:00:00Z",
            ),
        ]
    )
    demo.branch(contexts=("tests", "DCO"))
    demo.rules(
        [
            {"type": "deletion", "parameters": None},
            {
                "type": "pull_request",
                "ruleset_id": 3,
                "parameters": {
                    "required_approving_review_count": 1,
                    "require_code_owner_review": True,
                },
            },
        ]
    )
    demo.tree(
        ["README.md", "CONTRIBUTING.md", "src/demo/__init__.py", ".github/workflows/tests.yml"]
    )
    demo.file("CONTRIBUTING.md", "# Contributing\n\nSign off each commit with git commit -s.\n")
    demo.runs(SINCE_DAY, [held_run(11, f"{5:040x}")])
    demo.checks("a" * 40, [{"name": "DCO", "app": {"slug": "dco"}, "conclusion": "success"}])
    demo.timeline(5, [api_commit("2026-05-20T09:00:00Z")])
    demo.timeline(
        3,
        [
            api_comment("maintainer", "2026-05-01T15:00:00Z"),
            api_action("merged", "maintainer", "2026-05-02T10:00:00Z"),
            api_action("closed", "maintainer", "2026-05-02T10:00:00Z"),
        ],
    )
    demo.timeline(2, [api_review("co-maintainer", "2026-04-20T11:00:00Z")])
    demo.timeline(1, [api_action("closed", "drive-by", "2026-04-03T10:00:00Z")])


# ------------------------------------------------------------- the whole run


def test_collect_reads_what_a_report_needs(gh, transport, demo):
    small_repo(demo)
    data = collect(gh, "octo", "demo", options(), NOW)

    assert data.full_name == "octo/demo"
    assert [pr.number for pr in data.pulls] == [5, 4, 3, 2, 1]
    assert data.wanted == {OUTSIDE: 3, INSIDE: 1}
    assert sorted(data.timelines) == [1, 2, 3, 5]  # the bot's pull request is not read
    assert data.timelines[5] == []  # commit events are dropped
    assert [e["event"] for e in data.timelines[3]] == ["commented", "merged", "closed"]
    assert data.branch == {
        "name": "main",
        "sha": demo.sha,
        "protected": True,
        "required_contexts": ["tests", "DCO"],
    }
    assert data.rules == [
        {
            "type": "pull_request",
            "required_approving_review_count": 1,
            "require_code_owner_review": True,
        }
    ]
    assert data.tree["candidates"] == [
        {"path": "CONTRIBUTING.md", "kind": policy.KIND_CONTRIBUTING, "size": 100}
    ]
    assert data.tree["files"] == 4
    (guide,) = data.files
    assert (guide.path, guide.kind, guide.scope) == (
        "CONTRIBUTING.md",
        policy.KIND_CONTRIBUTING,
        "repo",
    )
    assert guide.url == f"https://github.com/octo/demo/blob/{demo.sha}/CONTRIBUTING.md"
    assert guide.text.startswith("# Contributing")
    assert data.runs["total_count"] == 1 and data.runs["runs"][0]["head_sha"] == f"{5:040x}"
    # The checks of the newest merged outside pull request are the ones read.
    assert (data.checks["number"], data.checks["sha"]) == (3, "a" * 40)
    assert data.checks["check_runs"] == [
        {"name": "DCO", "app": "dco", "conclusion": "success", "html_url": None}
    ]
    assert data.unavailable == {}
    assert data.stopped_by is None


def test_what_one_run_costs(gh, transport, demo):
    small_repo(demo)
    collect(gh, "octo", "demo", options(), NOW)
    # repository, pull request count, list, branch, rules, file list, held runs,
    # check runs, statuses and four timelines.
    assert gh.api_requests == 13
    assert transport.count("/search/issues") == 1
    assert transport.count("/timeline") == 4
    # Files come from the raw host and are not API requests.
    assert gh.network_requests - gh.api_requests == transport.count("raw.githubusercontent.com")
    assert transport.count("raw.githubusercontent.com") >= 1


def test_a_second_run_reads_nothing_from_the_network(make_client, transport, demo):
    small_repo(demo)
    collect(make_client(), "octo", "demo", options(), NOW)
    asked = len(transport.calls)
    again = make_client()
    data = collect(again, "octo", "demo", options(), NOW)
    assert len(transport.calls) == asked
    assert again.network_requests == 0
    assert sorted(data.timelines) == [1, 2, 3, 5]


def test_the_stored_responses_hold_no_unused_fields(gh, transport, demo, tmp_path):
    small_repo(demo)
    collect(gh, "octo", "demo", options(), NOW)
    stored = "\n".join(p.read_text() for p in (tmp_path / "cache").rglob("*.json"))
    assert "person@example.invalid" not in stored  # commit authors
    assert "avatar_url" not in stored
    assert "A description that the tool never stores." not in stored
    assert "A comment." not in stored  # text of a person's comment


def test_the_name_github_returns_is_used_from_then_on(gh, transport, demo):
    small_repo(demo)
    transport.api("/repos/Octo/Demo-Old", {"full_name": "octo/demo", "default_branch": "main"})
    data = collect(gh, "Octo", "Demo-Old", options(sample=0, inside_sample=0), NOW)
    assert (data.owner, data.name) == ("octo", "demo")
    assert len(data.pulls) == 5


def test_a_missing_repository(gh):
    with pytest.raises(NotFound):
        collect(gh, "octo", "nothing-here", options(), NOW)


# ---------------------------------------------------------------- the window


def page(demo, pulls, number=None, next_page=None):
    """Register one page of the pull request list."""
    headers = {}
    if next_page:
        headers["link"] = f'<{API_URL}/repositories/7/pulls?page={next_page}>; rel="next"'
    if number is None:
        return demo.pulls(pulls, headers=headers)
    url = f"{API_URL}/repositories/7/pulls?page={number}"
    demo.transport.add(url, pulls, headers=headers)
    return url


def test_only_pull_requests_created_in_the_window_are_kept(gh, demo):
    page(
        demo,
        [
            api_pull(9, created="2026-06-01T12:00:00Z"),  # at "until", which is excluded
            api_pull(8, created="2026-06-01T11:59:59Z"),
            api_pull(7, created="2026-03-03T12:00:00Z"),  # at "since", which is included
            api_pull(6, created="2026-03-03T11:59:59Z"),
        ],
    )
    pulls = fetch_pulls(gh, "octo/demo", SINCE, NOW)
    assert [pr.number for pr in pulls] == [8, 7]


def test_listing_stops_at_the_first_page_that_reaches_past_the_window(gh, transport, demo):
    page(demo, [api_pull(3, created="2026-05-01T10:00:00Z")], next_page=2)
    page(
        demo,
        [api_pull(2, created="2026-04-01T10:00:00Z"), api_pull(1, created="2026-01-01T10:00:00Z")],
        number=2,
        next_page=3,
    )
    page(demo, [api_pull(0, created="2025-12-01T10:00:00Z")], number=3)
    pulls = fetch_pulls(gh, "octo/demo", SINCE, NOW)
    assert [pr.number for pr in pulls] == [3, 2]
    assert transport.count("/pulls") == 2


def test_an_empty_repository_lists_nothing(gh, demo):
    page(demo, [])
    assert fetch_pulls(gh, "octo/demo", SINCE, NOW) == []


def test_a_pull_request_that_moved_between_pages_is_counted_once(gh, demo):
    page(demo, [api_pull(3, created="2026-05-01T10:00:00Z")], next_page=2)
    page(
        demo,
        [api_pull(3, created="2026-05-01T10:00:00Z"), api_pull(2, created="2026-04-01T10:00:00Z")],
        number=2,
    )
    assert [pr.number for pr in fetch_pulls(gh, "octo/demo", SINCE, NOW)] == [3, 2]


def test_a_rate_limit_in_the_middle_of_the_list_says_how_far_it_got(gh, transport, demo):
    reset = NOW + timedelta(minutes=30)
    page(demo, [api_pull(3, created="2026-05-01T10:00:00Z")], next_page=2)
    transport.add(
        f"{API_URL}/repositories/7/pulls?page=2", {}, status=403, headers=rate_headers(0, reset)
    )
    with pytest.raises(ListingIncomplete) as caught:
        fetch_pulls(gh, "octo/demo", SINCE, NOW)
    assert caught.value.pages_read == 1
    assert caught.value.cause.reset_at == reset


# ------------------------------------------------------------- the pre-flight


def test_the_search_count_is_read_without_core_requests(gh, demo):
    demo.search_count(
        SINCE_DAY, 672, headers=rate_headers(9, NOW + timedelta(minutes=1), 10, "search")
    )
    assert estimate_pull_count(gh, "octo/demo", SINCE) == 672
    assert gh.remaining("core") is None
    assert gh.remaining("search") == 9


def test_no_estimate_when_search_fails(gh, transport, demo):
    reset = NOW + timedelta(minutes=1)
    demo.search_count(SINCE_DAY, 0, status=403, headers=rate_headers(0, reset, 10, "search"))
    assert estimate_pull_count(gh, "octo/demo", SINCE) is None


def test_a_window_too_large_for_the_rate_limit_is_refused_before_listing(gh, transport, demo):
    demo.repo(headers=rate_headers(12, NOW + timedelta(minutes=30)))
    demo.search_count(SINCE_DAY, 672)
    with pytest.raises(ListingTooLarge) as caught:
        collect(gh, "octo", "demo", options(), NOW)
    assert (caught.value.estimated, caught.value.pages, caught.value.remaining) == (672, 7, 12)
    assert transport.count("/pulls") == 0


def test_the_pre_flight_asks_for_the_budget_when_it_is_not_known(gh, transport, demo):
    demo.repo()
    demo.search_count(SINCE_DAY, 1500)
    reset = int((NOW + timedelta(minutes=30)).timestamp())
    transport.api(
        "/rate_limit", {"resources": {"core": {"limit": 60, "remaining": 20, "reset": reset}}}
    )
    with pytest.raises(ListingTooLarge) as caught:
        collect(gh, "octo", "demo", options(), NOW)
    assert (caught.value.pages, caught.value.remaining) == (15, 20)


def test_a_large_window_goes_ahead_when_the_budget_allows(gh, transport, demo):
    small_repo(demo)
    transport.replies[f"{API_URL}/repos/octo/demo"] = []
    demo.repo(headers=rate_headers(59, NOW + timedelta(minutes=30)))
    demo.search_count(SINCE_DAY, 672)
    data = collect(gh, "octo", "demo", options(sample=0, inside_sample=0), NOW)
    assert len(data.pulls) == 5


def test_with_a_token_there_is_no_pre_flight(make_client, transport, demo):
    small_repo(demo)
    demo.search_count(SINCE_DAY, 5000)
    client = make_client(token="t")
    collect(client, "octo", "demo", options(sample=0, inside_sample=0), NOW)
    assert transport.count("/search/issues") == 0


def test_a_cached_list_is_not_estimated_again(make_client, transport, demo):
    small_repo(demo)
    collect(make_client(), "octo", "demo", options(sample=0, inside_sample=0), NOW)
    transport.replies.pop(f"{API_URL}/repos/octo/demo")
    demo.repo()
    collect(make_client(refresh=False), "octo", "demo", options(sample=0, inside_sample=0), NOW)
    assert transport.count("/search/issues") == 1


# ------------------------------------------------------------------ timelines


def many_pulls(demo: DemoRepo, count: int) -> list[int]:
    demo.repo()
    numbers = list(range(count, 0, -1))
    demo.pulls([api_pull(n, f"author-{n}", created="2026-05-01T10:00:00Z") for n in numbers])
    return numbers


def test_the_sample_is_a_prefix_of_the_fixed_order(gh, transport, demo):
    numbers = many_pulls(demo, 30)
    for number in numbers:
        demo.timeline(number, [])
    data = collect(gh, "octo", "demo", options(sample=8, inside_sample=0), NOW)
    assert list(data.timelines) == sample_order(numbers)[:8]
    assert data.wanted == {OUTSIDE: 30, INSIDE: 0}
    assert data.stopped_by is None


def test_sample_zero_reads_no_timeline(gh, transport, demo):
    many_pulls(demo, 5)
    data = collect(gh, "octo", "demo", options(sample=0, inside_sample=0), NOW)
    assert data.timelines == {}
    assert transport.count("/timeline") == 0


def test_a_rate_limit_stops_the_reading_and_the_next_run_continues(
    make_client, transport, demo, clock
):
    numbers = many_pulls(demo, 12)
    order = sample_order(numbers)
    reset = NOW + timedelta(minutes=30)
    for number in order[:5]:
        demo.timeline(number, [])
    blocked = demo.timeline(order[5], {}, status=403, headers=rate_headers(0, reset))

    first = collect(make_client(), "octo", "demo", options(), NOW)
    assert first.stopped_by == "rate_limit"
    assert list(first.timelines) == order[:5]
    assert first.wanted[OUTSIDE] == 12

    # After the reset the limit is gone. What was read is not asked for again.
    clock.advance(minutes=31)
    transport.replies[blocked] = []
    for number in order[5:]:
        demo.timeline(number, [])
    asked_before = transport.count("/timeline")
    second = collect(make_client(), "octo", "demo", options(), clock())
    assert second.stopped_by is None
    assert list(second.timelines) == order
    assert transport.count("/timeline") - asked_before == 7


def test_a_rate_limit_during_the_gate_checks_skips_the_timelines(gh, transport, demo):
    many_pulls(demo, 3)
    reset = NOW + timedelta(minutes=30)
    demo.branch(status=403, headers=rate_headers(0, reset))
    data = collect(gh, "octo", "demo", options(), NOW)
    assert data.stopped_by == "rate_limit"
    assert data.unavailable["branch"] == "rate limit reached"
    assert data.unavailable["workflow runs"] == "rate limit reached"
    assert data.timelines == {}
    assert data.wanted == {OUTSIDE: 3, INSIDE: 0}
    assert transport.count("/timeline") == 0


def test_offline_reads_what_is_cached_and_says_so(make_client, transport, demo):
    numbers = many_pulls(demo, 6)
    for number in numbers:
        demo.timeline(number, [])
    collect(make_client(), "octo", "demo", options(sample=2, inside_sample=0), NOW)
    asked = len(transport.calls)
    data = collect(make_client(offline=True), "octo", "demo", options(), NOW)
    assert data.stopped_by == "offline"
    assert list(data.timelines) == sample_order(numbers)[:2]
    assert len(transport.calls) == asked


def test_a_timeline_that_is_gone_is_skipped(gh, transport, demo):
    numbers = many_pulls(demo, 3)
    order = sample_order(numbers)
    demo.timeline(order[0], [])
    demo.timeline(order[2], [])
    data = collect(gh, "octo", "demo", options(), NOW)
    assert list(data.timelines) == [order[0], order[2]]
    assert data.no_timeline == {order[1]}
    assert data.stopped_by is None


def test_a_long_thread_is_read_until_a_person_has_answered(gh, transport, demo):
    pull = pull_from_json(slim_pull(api_pull(1, "newcomer")))
    second = f"{API_URL}/repositories/7/issues/1/timeline?page=2"
    third = f"{API_URL}/repositories/7/issues/1/timeline?page=3"
    demo.timeline(
        1,
        [
            api_comment("newcomer", "2026-05-01T11:00:00Z"),
            api_comment("ci[bot]", "2026-05-01T11:01:00Z", account="Bot"),
        ],
        headers={"link": f'<{second}>; rel="next"'},
    )
    transport.add(
        second,
        [api_comment("maintainer", "2026-05-02T11:00:00Z")],
        headers={"link": f'<{third}>; rel="next"'},
    )
    transport.add(third, [api_comment("maintainer", "2026-05-03T11:00:00Z")])
    events, more = fetch_timeline(gh, "octo/demo", pull, NOW)
    assert [e["login"] for e in events] == ["newcomer", "ci[bot]", "maintainer"]
    assert more
    assert transport.count("/timeline") == 2


def test_a_thread_with_no_answer_is_read_for_five_pages_at_most(gh, transport, demo):
    pull = pull_from_json(slim_pull(api_pull(1, "newcomer")))
    base = f"{API_URL}/repositories/7/issues/1/timeline?page="
    demo.timeline(
        1,
        [api_comment("newcomer", "2026-05-01T11:00:00Z")],
        headers={"link": f'<{base}2>; rel="next"'},
    )
    for number in range(2, 9):
        transport.add(
            f"{base}{number}",
            [api_comment("newcomer", "2026-05-01T12:00:00Z")],
            headers={"link": f'<{base}{number + 1}>; rel="next"'},
        )
    events, more = fetch_timeline(gh, "octo/demo", pull, NOW)
    assert len(events) == 5
    assert more  # the caller has to say that the thread goes on
    assert transport.count("/timeline") == 5


def test_a_thread_of_exactly_five_pages_is_read_to_its_end(gh, transport, demo):
    pull = pull_from_json(slim_pull(api_pull(1, "newcomer")))
    demo.thread(1, [api_comment("newcomer", "2026-05-01T11:00:00Z")] * 5, size=1)
    events, more = fetch_timeline(gh, "octo/demo", pull, NOW)
    assert (len(events), more) == (5, False)
    assert transport.count("/timeline") == 5


def test_a_review_that_was_not_sent_does_not_end_the_reading(gh, transport, demo):
    # With a reviewer's own token GitHub also lists the review they have not sent yet.
    pull = pull_from_json(slim_pull(api_pull(1, "newcomer")))
    unsent = api_review("maintainer", "2026-05-01T11:00:00Z", state="PENDING")
    demo.thread(1, [unsent, api_comment("maintainer", "2026-05-02T11:00:00Z")], size=1)
    events, more = fetch_timeline(gh, "octo/demo", pull, NOW)
    assert [e["event"] for e in events] == ["reviewed", "commented"]
    assert not more


def test_timelines_that_go_on_are_remembered(gh, transport, demo):
    demo.repo()
    demo.pulls([api_pull(n) for n in (4, 3, 2, 1)])
    bot = api_comment("ci[bot]", "2026-05-01T11:00:00Z", account="Bot")
    person = api_comment("maintainer", "2026-05-01T12:00:00Z")
    demo.thread(1, [bot] * 6 + [person], size=1)  # cut after five pages
    demo.thread(2, [person, bot], size=1)  # answered on the first page
    demo.thread(3, [bot] * 5, size=1)
    demo.timeline(4, [])
    data = collect(gh, "octo", "demo", options(), NOW)
    assert set(data.timelines) == {1, 2, 3, 4}
    assert data.partial == {1, 2}


def test_the_pull_request_list_is_read_to_the_start_of_the_window(gh, transport, demo):
    # Every page of the window is read. A limit here would count the newest ones only.
    numbers = list(range(1200, 0, -1))
    for page in range(1, 13):
        url, after = (
            build_url(API_URL, demo.path("/pulls"), {**LIST_PARAMS, "page": n if n > 1 else None})
            for n in (page, page + 1)
        )
        items = [api_pull(n) for n in numbers[100 * (page - 1) : 100 * page]]
        transport.add(url, items, headers={"link": f'<{after}>; rel="next"'} if page < 12 else None)
    demo.repo()
    data = collect(gh, "octo", "demo", options(sample=0, inside_sample=0), NOW)
    assert [pr.number for pr in data.pulls] == numbers
    assert transport.count("/pulls") == 12


def test_a_comment_from_an_account_named_with_bot_does_not_end_the_reading(gh, transport, demo):
    pull = pull_from_json(slim_pull(api_pull(1, "newcomer")))
    second = f"{API_URL}/repositories/7/issues/1/timeline?page=2"
    third = f"{API_URL}/repositories/7/issues/1/timeline?page=3"
    demo.timeline(
        1,
        [
            api_comment("newcomer", "2026-05-01T11:00:00Z"),
            api_comment("triage-helper", "2026-05-01T11:01:00Z"),
        ],
        headers={"link": f'<{second}>; rel="next"'},
    )
    transport.add(
        second,
        [api_comment("maintainer", "2026-05-02T11:00:00Z")],
        headers={"link": f'<{third}>; rel="next"'},
    )
    transport.add(third, [api_comment("maintainer", "2026-05-03T11:00:00Z")])
    events, _ = fetch_timeline(gh, "octo/demo", pull, NOW, ["Triage-Helper"])
    assert [e["login"] for e in events] == ["newcomer", "triage-helper", "maintainer"]
    assert transport.count("/timeline") == 2


def test_without_the_bot_option_the_same_account_counts_as_a_person(gh, transport, demo):
    pull = pull_from_json(slim_pull(api_pull(1, "newcomer")))
    second = f"{API_URL}/repositories/7/issues/1/timeline?page=2"
    demo.timeline(
        1,
        [api_comment("triage-helper", "2026-05-01T11:01:00Z")],
        headers={"link": f'<{second}>; rel="next"'},
    )
    transport.add(second, [api_comment("maintainer", "2026-05-02T11:00:00Z")])
    events, _ = fetch_timeline(gh, "octo/demo", pull, NOW)
    assert [e["login"] for e in events] == ["triage-helper"]
    assert transport.count("/timeline") == 1


def test_a_settled_pull_request_keeps_its_timeline_for_a_month(make_client, transport, demo, clock):
    demo.repo()
    demo.pulls(
        [
            api_pull(2, created="2026-05-30T10:00:00Z"),
            api_pull(1, created="2026-05-01T10:00:00Z", closed="2026-05-02T10:00:00Z"),
        ]
    )
    demo.timeline(2, [])
    demo.timeline(1, [])
    collect(make_client(), "octo", "demo", options(), NOW)
    clock.advance(days=3)
    collect(make_client(), "octo", "demo", options(), clock())
    # The open pull request is read again after a day, the closed one is not.
    assert transport.count("/issues/2/timeline") == 2
    assert transport.count("/issues/1/timeline") == 1


def test_a_timeline_read_while_open_is_read_once_more_after_the_close(
    make_client, transport, demo, clock
):
    demo.repo()
    demo.pulls([api_pull(1, created="2026-05-30T10:00:00Z")])
    demo.pulls([api_pull(1, created="2026-05-30T10:00:00Z", closed="2026-06-02T10:00:00Z")])
    demo.timeline(1, [])
    demo.timeline(
        1,
        [
            api_comment("maintainer", "2026-06-02T09:00:00Z"),
            api_action("closed", "maintainer", "2026-06-02T10:00:00Z"),
        ],
    )
    first = collect(make_client(), "octo", "demo", options(), NOW)
    assert first.timelines[1] == []

    # Five days on the pull request has been closed for four days. The answer
    # in the cache is from before the close, so it is asked for again.
    clock.advance(days=5)
    second = collect(make_client(), "octo", "demo", options(until=clock()), clock())
    assert [e["event"] for e in second.timelines[1]] == ["commented", "closed"]
    assert transport.count("/issues/1/timeline") == 2

    # That answer is from after the close, and it is kept for a month.
    clock.advance(days=5)
    third = collect(make_client(), "octo", "demo", options(until=clock()), clock())
    assert third.timelines[1] == second.timelines[1]
    assert transport.count("/issues/1/timeline") == 2


def test_a_timeline_read_just_after_the_close_is_read_once_more(
    make_client, transport, demo, clock
):
    # Closed one day before the first reading: a comment can still follow.
    demo.repo()
    demo.pulls([api_pull(1, created="2026-05-20T10:00:00Z", closed="2026-05-31T12:00:00Z")])
    demo.timeline(1, [api_action("closed", "maintainer", "2026-05-31T12:00:00Z")])
    collect(make_client(), "octo", "demo", options(), NOW)
    clock.advance(days=4)
    collect(make_client(), "octo", "demo", options(until=clock()), clock())
    assert transport.count("/issues/1/timeline") == 2
    clock.advance(days=20)
    collect(make_client(), "octo", "demo", options(until=clock()), clock())
    assert transport.count("/issues/1/timeline") == 2


# ---------------------------------------------------------------------- files


def test_files_are_read_at_the_listed_commit_and_from_the_owners_github_repository(
    gh, transport, demo
):
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree(
        [
            "AGENTS.md",
            "docs/AI_POLICY.md",
            ".github/pull_request_template.md",
            "DCO",
            ".github/workflows/cla.yml",
            "tests/data/CONTRIBUTING.md",
            "src/demo/contributing.py",
        ]
    )
    demo.file("AGENTS.md", "Agent notes.")
    demo.file("docs/AI_POLICY.md", "Policy text.")
    demo.file(".github/pull_request_template.md", "- [ ] Tests added")
    demo.file("DCO", "Developer Certificate of Origin")
    demo.file(".github/workflows/cla.yml", "name: cla")
    demo.owner_file("CONTRIBUTING.md", "Organisation guide.")
    demo.owner_file(".github/AI_POLICY.md", "Organisation policy.")
    data = collect(gh, "octo", "demo", options(), NOW)

    found = {(f.scope, f.path): f for f in data.files}
    assert {key: f.kind for key, f in found.items()} == {
        ("repo", "AGENTS.md"): policy.KIND_AGENTS,
        ("repo", "DCO"): KIND_DCO_FILE,
        ("repo", "docs/AI_POLICY.md"): policy.KIND_AI_POLICY,
        ("repo", ".github/pull_request_template.md"): policy.KIND_PR_TEMPLATE,
        ("repo", ".github/workflows/cla.yml"): KIND_WORKFLOW,
        # The owner's CONTRIBUTING file and AI policy are written for all of the
        # owner's repositories, so both are read whatever the repository has.
        ("owner", "CONTRIBUTING.md"): policy.KIND_CONTRIBUTING,
        ("owner", ".github/AI_POLICY.md"): policy.KIND_AI_POLICY,
    }
    assert found[("owner", "CONTRIBUTING.md")].url == (
        "https://github.com/octo/.github/blob/HEAD/CONTRIBUTING.md"
    )
    # The owner's pull request template is not asked for: the repository has one.
    assert transport.count("octo/.github/HEAD/.github/PULL_REQUEST_TEMPLATE.md") == 0
    assert gh.api_requests == transport.count("api.github.com")


def test_the_owners_guide_is_read_even_when_the_repository_has_one(gh, transport, demo):
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree(["CONTRIBUTING.md"])
    demo.file("CONTRIBUTING.md", "Repository guide.")
    demo.owner_file("CONTRIBUTING.md", "Organisation guide.")
    data = collect(gh, "octo", "demo", options(), NOW)
    assert [(f.scope, f.path, f.text) for f in data.files] == [
        ("repo", "CONTRIBUTING.md", "Repository guide."),
        ("owner", "CONTRIBUTING.md", "Organisation guide."),
    ]
    # One file of the kind is enough: the other places are not asked for.
    assert transport.count("octo/.github/HEAD/.github/CONTRIBUTING.md") == 0


def owner_templates_asked(transport) -> list[str]:
    return [
        url.split("/.github/HEAD/", 1)[1]
        for url in transport.urls
        if "/.github/HEAD/" in url and "template" in url.lower()
    ]


@pytest.mark.parametrize("name", [".github/PULL_REQUEST_TEMPLATE", ".github/pull_request_template"])
def test_the_owners_template_without_an_extension_is_read(gh, transport, demo, name):
    # GitHub also takes a template file with no extension in the owner's
    # .github repository, and some owners keep theirs that way.
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree(["CONTRIBUTING.md"])
    demo.file("CONTRIBUTING.md", "Repository guide.")
    demo.owner_file(name, "- [ ] Tests added")
    data = collect(gh, "octo", "demo", options(), NOW)
    assert [(f.scope, f.path, f.kind) for f in data.files] == [
        ("repo", "CONTRIBUTING.md", policy.KIND_CONTRIBUTING),
        ("owner", name, policy.KIND_PR_TEMPLATE),
    ]
    assert data.files[1].url == f"https://github.com/octo/.github/blob/HEAD/{name}"
    # The names with ".md" are asked for first, and nothing after the one found.
    asked = owner_templates_asked(transport)
    assert asked[:2] == [".github/PULL_REQUEST_TEMPLATE.md", ".github/pull_request_template.md"]
    assert asked[-1] == name


def test_an_owners_template_with_md_is_preferred_and_a_repository_template_wins(
    gh, transport, demo
):
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree([])
    demo.owner_file(".github/PULL_REQUEST_TEMPLATE.md", "With an extension.")
    demo.owner_file(".github/PULL_REQUEST_TEMPLATE", "Without an extension.")
    data = collect(gh, "octo", "demo", options(), NOW)
    assert [(f.scope, f.path, f.text) for f in data.files] == [
        ("owner", ".github/PULL_REQUEST_TEMPLATE.md", "With an extension."),
    ]
    assert owner_templates_asked(transport) == [".github/PULL_REQUEST_TEMPLATE.md"]


def test_no_owner_template_is_asked_for_when_the_repository_has_one(gh, transport, demo):
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree([".github/PULL_REQUEST_TEMPLATE"])
    demo.file(".github/PULL_REQUEST_TEMPLATE", "- [ ] Tests added")
    demo.owner_file(".github/PULL_REQUEST_TEMPLATE", "Organisation template.")
    data = collect(gh, "octo", "demo", options(), NOW)
    assert [(f.scope, f.path) for f in data.files] == [("repo", ".github/PULL_REQUEST_TEMPLATE")]
    assert owner_templates_asked(transport) == []


def test_offline_a_file_missing_from_the_cache_does_not_stop_the_others(
    make_client, transport, demo, tmp_path
):
    # A cache written by a version that did not yet read one of the places.
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree(["CONTRIBUTING.md"])
    demo.file("CONTRIBUTING.md", "Repository guide.")
    demo.owner_file("AI_POLICY.md", "Organisation policy.")
    collect(make_client(), "octo", "demo", options(), NOW)
    (missing,) = (tmp_path / "cache").rglob("PULL_REQUEST_TEMPLATE__*.json")
    missing.unlink()
    asked = len(transport.calls)
    data = collect(make_client(offline=True), "octo", "demo", options(), NOW)
    assert [(f.scope, f.path) for f in data.files] == [
        ("repo", "CONTRIBUTING.md"),
        ("owner", "AI_POLICY.md"),
    ]
    assert data.unavailable == {"files": "not in the cache"}
    assert len(transport.calls) == asked


def test_a_cached_file_list_is_classified_again_when_it_is_read(gh, demo):
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree(["CONTRIBUTING.md", "docs/ai-docs.rst"])
    demo.file("CONTRIBUTING.md", "Repository guide.")
    demo.file("docs/ai-docs.rst", "Machine-readable documentation.")
    data = collect(gh, "octo", "demo", options(), NOW)
    # A file list cached by an older version may still name a file that is no
    # longer read as a policy.
    data.tree["candidates"].append(
        {"path": "docs/ai-docs.rst", "kind": policy.KIND_AI_POLICY, "size": 10}
    )
    data.files.clear()
    fetch_files(gh, data)
    assert [f.path for f in data.files] == ["CONTRIBUTING.md"]


def test_the_github_repository_does_not_fall_back_to_itself(gh, transport):
    demo = DemoRepo(transport, "octo/.github")
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree(["README.md"])
    data = collect(gh, "octo", ".github", options(), NOW)
    assert data.files == []
    assert transport.count("raw.githubusercontent.com") == 0


def test_very_large_files_are_not_downloaded(gh, transport, demo):
    demo.repo()
    demo.pulls([])
    demo.branch()
    demo.tree(["CONTRIBUTING.md"], sizes={"CONTRIBUTING.md": 500_000})
    demo.file("CONTRIBUTING.md", "x")
    data = collect(gh, "octo", "demo", options(), NOW)
    assert [f for f in data.files if f.scope == "repo"] == []
    assert transport.count(f"{demo.sha}/CONTRIBUTING.md") == 0


def test_no_more_than_sixteen_files_are_read(gh, transport, demo):
    demo.repo()
    demo.pulls([])
    demo.branch()
    paths = [f".github/PULL_REQUEST_TEMPLATE/form{n:02d}.md" for n in range(30)]
    demo.tree(paths)
    for path in paths:
        demo.file(path, "- [ ] Tests added")
    data = collect(gh, "octo", "demo", options(), NOW)
    assert len([f for f in data.files if f.scope == "repo"]) == 16
    # The 14 others are named, and every gate that reads files says so.
    assert data.left_out == paths[16:]
    assert data.unavailable == {"files": "14 past the first 16"}


def test_all_reasons_why_files_were_not_read_are_kept(gh, transport, demo):
    demo.repo()
    demo.pulls([])
    demo.branch()
    paths = [f".github/PULL_REQUEST_TEMPLATE/form{n:02d}.md" for n in range(17)]
    demo.tree(paths, sizes={paths[0]: 400_001, paths[1]: 400_000, paths[16]: 900_000})
    for path in paths:
        demo.file(path, "- [ ] Tests added")
    data = collect(gh, "octo", "demo", options(), NOW)
    assert data.left_out == [paths[0], paths[16]]
    assert data.unavailable == {
        "files": ".github/PULL_REQUEST_TEMPLATE/form00.md is above 400 KB; 1 past the first 16"
    }


def test_a_list_of_checks_that_is_longer_than_one_page_is_noted(gh, transport, demo):
    sha = "a" * 40
    demo.repo()
    demo.pulls([api_pull(1, merged="2026-05-02T10:00:00Z", sha=sha)])
    demo.branch()
    demo.rules([])
    demo.tree(["README.md"])
    demo.runs(SINCE_DAY, [])
    demo.timeline(1, [])
    checks = [{"name": f"job {n}", "conclusion": "success"} for n in range(100)]
    states = [{"context": f"ci/{n}", "state": "success"} for n in range(100)]
    page = {"per_page": 100}
    transport.api(
        demo.path(f"/commits/{sha}/check-runs"), {"total_count": 1240, "check_runs": checks}, page
    )
    transport.api(
        demo.path(f"/commits/{sha}/status"),
        {"state": "success", "total_count": 130, "statuses": states},
        page,
    )
    data = collect(gh, "octo", "demo", options(), NOW)
    assert data.unavailable == {
        "check runs": "all after the first 100 of 1,240",
        "commit statuses": "all after the first 100 of 130",
    }


def test_a_total_above_a_page_that_is_not_full_is_no_cut(gh, transport, demo):
    # GitHub's totals can be a little higher than what it lists.
    sha = "a" * 40
    demo.repo()
    demo.pulls([api_pull(1, merged="2026-05-02T10:00:00Z", sha=sha)])
    demo.branch()
    demo.rules([])
    demo.tree(["README.md"])
    demo.runs(SINCE_DAY, [])
    demo.timeline(1, [])
    transport.api(
        demo.path(f"/commits/{sha}/check-runs"),
        {"total_count": 3, "check_runs": [{"name": "tests", "conclusion": "success"}]},
        {"per_page": 100},
    )
    data = collect(gh, "octo", "demo", options(), NOW)
    assert data.unavailable == {}


# ------------------------------------------------------- sources that fail


def test_each_source_that_cannot_be_read_is_named(gh, transport, demo):
    demo.repo()
    demo.pulls([api_pull(1, merged="2026-05-02T10:00:00Z", sha="a" * 40)])
    demo.branch()
    demo.rules({"message": "Forbidden"}, status=403)
    demo.tree(["README.md"])
    demo.runs(SINCE_DAY, [], status=500)
    demo.timeline(1, [])
    data = collect(gh, "octo", "demo", options(), NOW)
    assert data.unavailable == {"branch rules": "HTTP 403", "workflow runs": "HTTP 500"}
    assert data.rules is None and data.runs is None
    assert data.branch is not None
    # Nothing is recorded about the checks: the commit simply has none.
    assert data.checks["check_runs"] == [] and data.checks["statuses"] == []
    assert data.stopped_by is None
    assert list(data.timelines) == [1]


def test_a_repository_without_a_readable_default_branch(gh, transport, demo):
    demo.repo()
    demo.pulls([])
    data = collect(gh, "octo", "demo", options(), NOW)
    assert data.branch is None and data.tree is None
    assert data.unavailable == {"file list": "the default branch has no commit"}
    assert data.runs is None
    assert data.checks is None


# ------------------------------------------------------------------- slimmers


def test_slim_repo():
    slim = slim_repo(
        {
            "id": 7,
            "full_name": "octo/demo",
            "default_branch": "main",
            "pull_request_creation_policy": "collaborators_only",
            "owner": api_user("octo", "Organization"),
            "permissions": {"admin": False},
        }
    )
    assert slim == {
        "full_name": "octo/demo",
        "default_branch": "main",
        "pull_request_creation_policy": "collaborators_only",
        "owner": {"login": "octo", "type": "Organization"},
    }


def test_slim_pull_and_back():
    raw = api_pull(
        12, "newcomer", "FIRST_TIME_CONTRIBUTOR", closed="2026-05-03T10:00:00Z", draft=True
    )
    raw["title"] = "t" * 500
    slim = slim_pull(raw)
    assert set(slim) == {
        "number",
        "title",
        "html_url",
        "state",
        "draft",
        "created_at",
        "closed_at",
        "merged_at",
        "user",
        "author_association",
        "head",
        "base",
    }
    assert len(slim["title"]) == 160
    assert slim["head"] == {"sha": f"{12:040x}", "repo": "newcomer/demo"}
    pull = pull_from_json(slim)
    assert (pull.number, pull.author, pull.association) == (
        12,
        "newcomer",
        "FIRST_TIME_CONTRIBUTOR",
    )
    assert pull.state == "closed" and pull.draft
    assert format_time(pull.created_at) == "2026-05-01T10:00:00Z"
    assert (pull.head_sha, pull.head_repo, pull.base_ref) == (f"{12:040x}", "newcomer/demo", "main")


def test_a_pull_request_from_a_deleted_account_or_fork():
    raw = api_pull(3)
    raw["user"] = None
    raw["head"]["repo"] = None
    raw["author_association"] = None
    pull = pull_from_json(slim_pull(raw))
    assert (pull.author, pull.author_type, pull.head_repo, pull.association) == (
        None,
        None,
        None,
        "NONE",
    )


def test_slim_timeline_keeps_who_and_when_and_drops_the_rest():
    events = slim_timeline(
        [
            api_commit("2026-05-01T09:00:00Z"),
            api_action("labeled", "maintainer", "2026-05-01T09:30:00Z", label={"name": "bug"}),
            api_comment("maintainer", "2026-05-01T10:00:00Z", body="Please add a test."),
            api_comment(
                "cla-bot[bot]",
                "2026-05-01T10:01:00Z",
                body="Please   sign\nthe CLA. " + "x" * 400,
                account="Bot",
            ),
            api_review("reviewer", "2026-05-01T11:00:00Z", state="CHANGES_REQUESTED"),
            {
                "event": "line-commented",
                "comments": [
                    {
                        "user": api_user("reviewer"),
                        "created_at": "2026-05-01T11:05:00Z",
                        "body": "nit",
                    }
                ],
            },
            api_action("closed", "maintainer", "2026-05-02T10:00:00Z", state_reason="not_planned"),
            api_action("reopened", None, "2026-05-03T10:00:00Z"),
        ]
    )
    assert [e["event"] for e in events] == [
        "commented",
        "commented",
        "reviewed",
        "line-commented",
        "closed",
        "reopened",
    ]
    person, bot, review, inline, closed, reopened = events
    assert person == {
        "event": "commented",
        "at": "2026-05-01T10:00:00Z",
        "login": "maintainer",
        "type": "User",
        "association": "NONE",
        "url": "https://github.com/octo/demo/pull/1#issuecomment-1",
    }
    assert bot["body"].startswith("Please sign the CLA. xxx") and len(bot["body"]) == 300
    assert (review["at"], review["state"]) == ("2026-05-01T11:00:00Z", "changes_requested")
    assert (inline["login"], inline["at"]) == ("reviewer", "2026-05-01T11:05:00Z")
    assert closed["state_reason"] == "not_planned"
    assert (reopened["login"], reopened["type"]) == (None, None)


def test_slim_branch_and_rules():
    assert slim_branch({"name": "main", "commit": {"sha": "abc"}, "protected": False}) == {
        "name": "main",
        "sha": "abc",
        "protected": False,
        "required_contexts": [],
    }
    rules = slim_rules(
        [
            {"type": "non_fast_forward"},
            {"type": "required_signatures"},
            {
                "type": "required_status_checks",
                "parameters": {
                    "required_status_checks": [
                        {"context": "tests", "integration_id": 1},
                        {"context": ""},
                    ]
                },
            },
        ]
    )
    assert rules == [
        {"type": "required_signatures"},
        {"type": "required_status_checks", "contexts": ["tests"]},
    ]


def test_slim_tree_keeps_only_the_files_that_can_hold_rules():
    tree = slim_tree(
        {
            "sha": "abc",
            "truncated": True,
            "tree": [
                {"path": "docs", "type": "tree"},
                {"path": "docs/contributing.rst", "type": "blob", "size": 10},
                {"path": "setup.py", "type": "blob", "size": 20},
            ],
        }
    )
    assert tree == {
        "sha": "abc",
        "truncated": True,
        "files": 2,
        "candidates": [
            {"path": "docs/contributing.rst", "kind": policy.KIND_CONTRIBUTING, "size": 10}
        ],
    }


def test_slim_runs_checks_statuses_and_search():
    runs = slim_runs({"total_count": 3, "workflow_runs": [held_run(11, "a" * 40)]})
    assert runs["total_count"] == 3
    assert runs["runs"] == [
        {
            "id": 11,
            "name": "tests",
            "event": "pull_request",
            "status": "completed",
            "conclusion": "action_required",
            "created_at": "2026-05-02T08:00:00Z",
            "actor": "newcomer",
            "head_sha": "a" * 40,
            "head_repository": "newcomer/demo",
            "html_url": "https://github.com/octo/demo/actions/runs/11",
        }
    ]
    checks = slim_check_runs(
        {
            "total_count": 1,
            "check_runs": [{"name": "license/cla", "app": None, "output": {"text": "x"}}],
        }
    )
    assert checks["check_runs"] == [
        {"name": "license/cla", "app": None, "conclusion": None, "html_url": None}
    ]
    status = slim_status(
        {"state": "pending", "statuses": [{"context": "DCO", "state": "pending", "creator": {}}]}
    )
    assert status["statuses"] == [
        {"context": "DCO", "state": "pending", "description": None, "target_url": None}
    ]
    assert slim_search_count({"total_count": 9, "incomplete_results": False, "items": [1]}) == {
        "total_count": 9,
        "incomplete_results": False,
    }


@pytest.mark.parametrize(
    ("slimmer", "answer", "message"),
    [
        (slim_pulls, {"message": "odd"}, "the pull request list is not a JSON list"),
        (slim_pulls, {}, "the pull request list is not a JSON list"),
        (slim_pulls, None, "the pull request list is not a JSON list"),
        (slim_pulls, [None], "a pull request is not a JSON object"),
        (slim_pulls, ["odd"], "a pull request is not a JSON object"),
        (slim_pulls, [{"number": 1}], "a pull request has no 'created_at'"),
        (slim_pulls, [{"created_at": "2026-05-01T10:00:00Z"}], "a pull request has no 'number'"),
        (slim_pulls, [{**api_pull(1), "created_at": "yesterday"}], "'created_at' .* is not a time"),
        (slim_pulls, [{**api_pull(1), "merged_at": "2026-05-01"}], "'merged_at' .* is not a time"),
        (slim_pulls, [{**api_pull(1), "number": True}], "'number' .* has an unexpected type"),
        (slim_pulls, [{**api_pull(1), "user": "newcomer"}], "'user' .* has an unexpected type"),
        (slim_pulls, [{**api_pull(1), "title": 5}], "'title' .* has an unexpected type"),
        (slim_pull, [], "a pull request is not a JSON object"),
        (pull_from_json, {"number": 1}, "a pull request has no 'created_at'"),
        (slim_repo, [], "the repository is not a JSON object"),
        (slim_repo, {"message": "odd"}, "the repository has no 'full_name'"),
        (slim_repo, {"full_name": "octo"}, "not of the form owner/name"),
        (slim_timeline, {"message": "odd"}, "the timeline is not a JSON list"),
        (slim_timeline, [None], "a timeline event is not a JSON object"),
        (slim_timeline, [api_comment("a", "soon")], "'created_at' .* is not a time"),
        (slim_branch, [], "the branch is not a JSON object"),
        (slim_branch, {"message": "odd"}, "'commit' of the branch has no 'sha'"),
        (slim_rules, {"message": "odd"}, "the list of branch rules is not a JSON list"),
        (slim_rules, [{}], "a branch rule has no 'type'"),
        (slim_tree, {"message": "odd"}, "the file list has no 'tree'"),
        (slim_tree, {"tree": [{"type": "blob"}]}, "a file has no 'path'"),
        (slim_runs, {"message": "odd"}, "the list of workflow runs has no 'workflow_runs'"),
        (slim_check_runs, {"check_runs": {}}, "'check_runs' .* has an unexpected type"),
        (slim_status, {"message": "odd"}, "the commit status has no 'statuses'"),
        (slim_search_count, {"total_count": "9"}, "'total_count' .* has an unexpected type"),
    ],
)
def test_an_answer_of_another_form_is_an_error_and_not_a_guess(slimmer, answer, message):
    with pytest.raises(GitHubError, match=message):
        slimmer(answer)


def test_a_gate_source_with_an_odd_answer_is_named_in_the_report(gh, transport, demo):
    small_repo(demo)
    transport.replies.pop(f"{API_URL}/repos/octo/demo/rules/branches/main")
    demo.rules({"message": "odd"})
    data = collect(gh, "octo", "demo", options(), NOW)
    assert data.rules is None
    assert data.unavailable == {"branch rules": "GitHub sent an unexpected answer"}


def test_a_branch_name_outside_ascii_is_encoded_in_the_address(gh, transport):
    demo = DemoRepo(transport, branch="d%C3%A9veloppement/v2")
    demo.repo(default_branch="développement/v2")
    demo.pulls([])
    demo.branch()
    data = collect(gh, "octo", "demo", options(), NOW)
    assert data.branch is not None and data.branch["sha"] == demo.sha
    assert all(url.isascii() for url in transport.urls)


@pytest.mark.parametrize(
    ("url", "slimmer"),
    [
        (f"{API_URL}/repos/octo/demo", slim_repo),
        (f"{API_URL}/repos/octo/demo/pulls?state=all", "slim_pulls"),
        (f"{API_URL}/repositories/7/pulls?page=2", "slim_pulls"),
        (f"{API_URL}/repos/octo/demo/issues/12/timeline?per_page=100", slim_timeline),
        (f"{API_URL}/repos/octo/demo/branches/release/1.x", slim_branch),
        (f"{API_URL}/repos/octo/demo/rules/branches/main", slim_rules),
        (f"{API_URL}/repos/octo/demo/git/trees/abc?recursive=1", slim_tree),
        (f"{API_URL}/repos/octo/demo/actions/runs?status=action_required", slim_runs),
        (f"{API_URL}/repos/octo/demo/commits/abc/check-runs", slim_check_runs),
        (f"{API_URL}/repos/octo/demo/commits/abc/status", slim_status),
        (f"{API_URL}/search/issues?q=x", slim_search_count),
        (f"{API_URL}/rate_limit", None),
    ],
)
def test_slimmer_for(url, slimmer):
    found = slimmer_for(url)
    if isinstance(slimmer, str):
        assert found is not None and found.__name__ == slimmer
    else:
        assert found is slimmer


# ---------------------------------------------------------------------- paths


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("CONTRIBUTING.md", policy.KIND_CONTRIBUTING),
        ("CONTRIBUTING", policy.KIND_CONTRIBUTING),
        (".github/CONTRIBUTING.rst", policy.KIND_CONTRIBUTING),
        ("docs/contributing.md", policy.KIND_CONTRIBUTING),
        # The less common name, as in curl's docs/CONTRIBUTE.md.
        ("docs/CONTRIBUTE.md", policy.KIND_CONTRIBUTING),
        ("CONTRIBUTE", policy.KIND_CONTRIBUTING),
        ("AGENTS.md", policy.KIND_AGENTS),
        ("CLAUDE.md", policy.KIND_AGENTS),
        (".github/copilot-instructions.md", policy.KIND_AGENTS),
        ("pull_request_template.md", policy.KIND_PR_TEMPLATE),
        (".github/PULL_REQUEST_TEMPLATE.md", policy.KIND_PR_TEMPLATE),
        (".github/PULL_REQUEST_TEMPLATE/bugfix.md", policy.KIND_PR_TEMPLATE),
        ("DCO", KIND_DCO_FILE),
        (".github/dco.yml", KIND_DCO_FILE),
        ("CLA.md", KIND_CLA_FILE),
        (".clabot", KIND_CLA_FILE),
        ("CONTRIBUTOR_LICENSE_AGREEMENT.md", KIND_CLA_FILE),
        (".github/workflows/cla.yml", KIND_WORKFLOW),
        (".github/workflows/dco-check.yaml", KIND_WORKFLOW),
        ("AI_POLICY.md", policy.KIND_AI_POLICY),
        ("AI_POLICY", policy.KIND_AI_POLICY),
        ("docs/ai-policy.rst", policy.KIND_AI_POLICY),
        (".github/AI_USAGE.md", policy.KIND_AI_POLICY),
        # Not read:
        ("README.md", None),
        ("CONTRIBUTORS.md", None),
        ("src/pkg/CONTRIBUTING.md", None),
        ("tests/fixtures/AI_POLICY.md", None),
        ("vendor/lib/docs/AI_POLICY.md", None),
        ("a/b/c/d/AI_POLICY.md", None),
        ("src/ai_policy.py", None),
        (".github/workflows/tests.yml", None),
        ("docs/declaration.md", None),
        ("docs/ai-docs.rst", None),
        ("llms.txt", None),
        ("docs/llms-full.txt", None),
        (".github/ISSUE_TEMPLATE/ai_usage.md", None),
        (".github/DISCUSSION_TEMPLATE/ai-tools.md", None),
    ],
)
def test_classify_path(path, kind):
    assert classify_path(path) == kind


def test_describe_window():
    window = describe_window(options())
    assert window == {
        "since": "2026-03-03T12:00:00Z",
        "until": "2026-06-01T12:00:00Z",
        "days": 90.0,
    }


def test_the_list_parameters_match_the_ones_collect_uses():
    from mergeodds.collect import _LIST_PARAMS

    assert LIST_PARAMS == _LIST_PARAMS
