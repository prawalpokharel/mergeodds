"""Who counts as outside, what counts as a response, and the arithmetic."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mergeodds.metrics import (
    BOT,
    INSIDE,
    OTHER,
    OUTSIDE,
    Detail,
    PullRequest,
    detail_from_timeline,
    group_of,
    group_stats,
    is_bot,
    percentile,
    sample_order,
)

OPENED = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)


def at(hours: float) -> datetime:
    return OPENED + timedelta(hours=hours)


def stamp(hours: float) -> str:
    return at(hours).strftime("%Y-%m-%dT%H:%M:%SZ")


def pull(
    number: int = 1,
    author: str = "newcomer",
    association: str = "NONE",
    merged: float | None = None,
    closed: float | None = None,
    author_type: str = "User",
    draft: bool = False,
) -> PullRequest:
    merged_at = at(merged) if merged is not None else None
    closed_at = merged_at or (at(closed) if closed is not None else None)
    return PullRequest(
        number=number,
        title=f"pull request {number}",
        url=f"https://github.com/octo/demo/pull/{number}",
        author=author,
        author_type=author_type,
        association=association,
        created_at=OPENED,
        closed_at=closed_at,
        merged_at=merged_at,
        draft=draft,
    )


def event(kind: str, hours: float, login: str | None, account: str = "User", **extra) -> dict:
    return {"event": kind, "at": stamp(hours), "login": login, "type": account, **extra}


# ---------------------------------------------------------------------- bots


@pytest.mark.parametrize(
    ("login", "account"),
    [
        ("anything", "Bot"),
        ("dependabot[bot]", "User"),
        ("renovate-bot", "User"),
        ("my_bot", "User"),
        ("k8s-ci-robot", "User"),
        ("CLAassistant", "User"),
        ("Codecov-Commenter", "User"),
        ("pre-commit-ci", None),
    ],
)
def test_automation_accounts_are_bots(login, account):
    assert is_bot(login, account)


@pytest.mark.parametrize(
    "login", ["alice", "abbot", "robotnik", "botanist", "bot-wrangler", None, ""]
)
def test_people_are_not_bots(login):
    assert not is_bot(login, "User")


def test_extra_bots_are_matched_without_case():
    assert not is_bot("ReleaseHelper", "User")
    assert is_bot("ReleaseHelper", "User", extra=["releasehelper"])


# -------------------------------------------------------------------- groups


@pytest.mark.parametrize(
    ("association", "group"),
    [
        ("NONE", OUTSIDE),
        ("FIRST_TIME_CONTRIBUTOR", OUTSIDE),
        ("FIRST_TIMER", OUTSIDE),
        ("CONTRIBUTOR", OUTSIDE),
        ("MEMBER", INSIDE),
        ("OWNER", INSIDE),
        ("COLLABORATOR", INSIDE),
        ("MANNEQUIN", OTHER),
    ],
)
def test_groups_follow_the_author_association(association, group):
    assert group_of(pull(association=association)) == group


def test_a_bot_is_a_bot_whatever_its_association():
    assert group_of(pull(author="dependabot[bot]", association="CONTRIBUTOR")) == BOT
    assert group_of(pull(author="app", author_type="Bot", association="MEMBER")) == BOT
    assert group_of(pull(author="helper", association="MEMBER"), extra_bots=("helper",)) == BOT


def test_state():
    assert pull().state == "open"
    assert pull(closed=5).state == "closed"
    assert pull(merged=5).state == "merged"


# -------------------------------------------------------------------- sample


def test_sample_order_is_a_fixed_shuffle():
    numbers = list(range(1, 201))
    order = sample_order(numbers)
    assert sorted(order) == numbers
    assert order == sample_order(reversed(numbers))
    assert order != numbers and order != numbers[::-1]


def test_sample_order_keeps_relative_order_when_pull_requests_are_added():
    # A later run with more pull requests continues the same sequence, so the
    # timelines already cached are still the ones that get read.
    small = sample_order(range(1, 101))
    large = sample_order(range(1, 201))
    assert [n for n in large if n <= 100] == small


def test_sample_order_does_not_follow_age():
    first_forty = sample_order(range(1, 401))[:40]
    old = sum(1 for n in first_forty if n <= 200)
    assert 8 <= old <= 32


# ------------------------------------------------------------------ timeline


def test_first_comment_by_another_person_is_the_first_response():
    detail = detail_from_timeline(
        pull(),
        [
            event("commented", 1, "newcomer"),
            event("commented", 2, "ci-helper[bot]", "Bot", body="Thanks for the pull request."),
            event("commented", 5, "maintainer"),
            event("reviewed", 9, "other-maintainer", state="approved"),
        ],
    )
    assert detail.first_response_at == at(5)
    assert detail.first_response_by == "maintainer"
    assert detail.first_response_kind == "comment"
    assert detail.human_feedback
    assert [e["login"] for e in detail.bot_comments] == ["ci-helper[bot]"]


def test_a_review_counts_and_the_earliest_event_wins_whatever_the_order():
    detail = detail_from_timeline(
        pull(),
        [
            event("commented", 8, "maintainer"),
            event("reviewed", 3, "reviewer", state="changes_requested"),
        ],
    )
    assert (detail.first_response_at, detail.first_response_kind) == (at(3), "review")
    assert detail.first_response_by == "reviewer"


def test_a_pending_review_is_not_a_response():
    detail = detail_from_timeline(pull(), [event("reviewed", 3, "reviewer", state="pending")])
    assert detail.first_response_at is None
    assert not detail.human_feedback


@pytest.mark.parametrize("kind", ["line-commented", "commit-commented"])
def test_comments_on_the_diff_count(kind):
    detail = detail_from_timeline(pull(), [event(kind, 4, "maintainer")])
    assert (detail.first_response_at, detail.first_response_kind) == (at(4), "comment")


def test_the_author_is_matched_without_case():
    detail = detail_from_timeline(
        pull(author="NewComer", closed=6),
        [event("commented", 1, "newcomer"), event("closed", 6, "newcomer")],
    )
    assert detail.first_response_at is None
    assert detail.closed_by_kind == "author"


def test_labels_and_other_events_are_not_a_response():
    detail = detail_from_timeline(
        pull(),
        [event("labeled", 1, "maintainer"), event("review_requested", 2, "maintainer")],
    )
    assert detail == Detail()


def test_a_merge_with_no_comment_is_the_response():
    # GitHub writes a "merged" and a "closed" event for the same second.
    detail = detail_from_timeline(
        pull(merged=7),
        [event("closed", 7, "maintainer"), event("merged", 7, "maintainer")],
    )
    assert detail.first_response_at == at(7)
    assert detail.first_response_kind == "merge"
    assert not detail.human_feedback


def test_a_close_by_a_maintainer_with_no_comment_is_the_response():
    detail = detail_from_timeline(pull(closed=30), [event("closed", 30, "maintainer")])
    assert (detail.first_response_at, detail.first_response_kind) == (at(30), "close")
    assert (detail.closed_by, detail.closed_by_kind) == ("maintainer", "other")
    assert not detail.human_feedback


def test_a_close_before_the_first_comment_is_the_response():
    detail = detail_from_timeline(
        pull(closed=2),
        [event("closed", 2, "maintainer"), event("commented", 3, "maintainer")],
    )
    assert (detail.first_response_at, detail.first_response_kind) == (at(2), "close")
    assert detail.human_feedback


def test_a_comment_before_the_merge_stays_the_response():
    detail = detail_from_timeline(
        pull(merged=9),
        [
            event("reviewed", 4, "maintainer", state="approved"),
            event("merged", 9, "maintainer"),
            event("closed", 9, "maintainer"),
        ],
    )
    assert (detail.first_response_at, detail.first_response_kind) == (at(4), "review")


def test_closed_by_the_author_is_no_response():
    detail = detail_from_timeline(pull(closed=1), [event("closed", 1, "newcomer")])
    assert detail.first_response_at is None
    assert detail.closed_by_kind == "author"


def test_closed_by_a_bot_is_no_response():
    detail = detail_from_timeline(
        pull(closed=1),
        [
            event("commented", 1, "github-actions[bot]", "Bot", body="Not assigned to an issue."),
            event("closed", 1, "github-actions[bot]", "Bot"),
        ],
    )
    assert detail.first_response_at is None
    assert (detail.closed_by, detail.closed_by_kind) == ("github-actions[bot]", "bot")
    assert detail.bot_comments[0]["body"] == "Not assigned to an issue."


def test_a_bot_named_with_the_bot_option_does_not_respond():
    events = [event("commented", 1, "triage-helper"), event("closed", 2, "triage-helper")]
    plain = detail_from_timeline(pull(closed=2), events)
    told = detail_from_timeline(pull(closed=2), events, extra_bots=("Triage-Helper",))
    assert plain.human_feedback and plain.closed_by_kind == "other"
    assert not told.human_feedback and told.closed_by_kind == "bot"
    assert told.first_response_at is None


def test_the_last_close_stands_after_a_reopen():
    detail = detail_from_timeline(
        pull(closed=20),
        [
            event("closed", 5, "maintainer"),
            event("reopened", 5.1, "maintainer"),
            event("closed", 20, "newcomer"),
        ],
    )
    assert detail.closed_by_kind == "author"
    # The maintainer took the close back six minutes later, so no person has responded.
    assert detail.first_response_at is None


def test_a_close_that_a_reopen_undid_seconds_later_is_no_response():
    # Closing and reopening at once is how some projects restart CI.
    detail = detail_from_timeline(
        pull(),
        [event("closed", 14.8, "maintainer"), event("reopened", 14.8 + 3 / 3600, "maintainer")],
    )
    assert detail.first_response_at is None


@pytest.mark.parametrize(("minutes", "is_response"), [(9, False), (10, False), (11, True)])
def test_a_reopen_takes_a_close_back_only_within_ten_minutes(minutes, is_response):
    events = [event("closed", 5, "maintainer"), event("reopened", 5 + minutes / 60, "maintainer")]
    detail = detail_from_timeline(pull(), events)
    assert (detail.first_response_at == at(5)) is is_response
    assert (detail.first_response_kind == "close") is is_response


@pytest.mark.parametrize(
    ("who", "is_response"),
    [
        ("newcomer", True),
        ("Newcomer", True),
        ("maintainer", False),
        ("another-maintainer", False),
        ("some-ci[bot]", True),
        (None, True),
    ],
)
def test_only_a_maintainer_takes_a_close_back(who, is_response):
    # The author who reopens the pull request has seen the close.
    events = [event("closed", 5, "maintainer"), event("reopened", 5.1, who)]
    detail = detail_from_timeline(pull(), events)
    assert (detail.first_response_kind == "close") is is_response
    assert (detail.first_response_by == "maintainer") is is_response


def test_a_close_stays_the_first_response_when_the_reopen_comes_days_later():
    # The author saw the close, answered it, and a maintainer reopened two days later.
    events = [
        event("closed", 5, "maintainer"),
        event("commented", 30, "newcomer"),
        event("reopened", 53, "maintainer"),
        event("merged", 80, "maintainer"),
    ]
    detail = detail_from_timeline(pull(merged=80), events)
    assert (detail.first_response_at, detail.first_response_kind) == (at(5), "close")


def test_a_reopen_before_the_close_does_not_undo_it():
    events = [event("reopened", 4.95, "maintainer"), event("closed", 5, "maintainer")]
    detail = detail_from_timeline(pull(closed=5), events)
    assert (detail.first_response_at, detail.first_response_kind) == (at(5), "close")


def test_a_close_after_a_reopen_counts_and_an_earlier_comment_still_wins():
    events = [
        event("closed", 5, "maintainer"),
        event("reopened", 5.1, "maintainer"),
        event("closed", 9, "maintainer"),
    ]
    detail = detail_from_timeline(pull(closed=9), events)
    assert (detail.first_response_at, detail.first_response_kind) == (at(9), "close")
    commented = detail_from_timeline(pull(closed=9), [event("commented", 2, "maintainer"), *events])
    assert (commented.first_response_at, commented.first_response_kind) == (at(2), "comment")


def test_a_closer_whose_account_is_gone_is_unknown():
    detail = detail_from_timeline(pull(closed=3), [event("closed", 3, None, None)])
    assert detail.closed_by_kind == "unknown"
    assert detail.first_response_at is None


def test_events_without_a_time_or_a_login_are_skipped():
    detail = detail_from_timeline(
        pull(),
        [
            {"event": "commented", "at": None, "login": "maintainer", "type": "User"},
            {"event": "commented", "at": "not a date", "login": "maintainer", "type": "User"},
            event("commented", 2, None, None),
        ],
    )
    assert detail.first_response_at is None


# ------------------------------------------- a timeline that was not read to its end


def test_silence_in_a_part_of_a_timeline_is_not_silence():
    events = [event("commented", n, "ci[bot]", "Bot") for n in range(1, 4)]
    whole = detail_from_timeline(pull(), events)
    part = detail_from_timeline(pull(), events, partial=True)
    assert whole.first_response_at is None and part.first_response_at is None
    assert (whole.cut, part.cut) == (False, True)


def test_a_part_that_holds_a_comment_of_a_person_is_enough():
    detail = detail_from_timeline(pull(), [event("commented", 2, "maintainer")], partial=True)
    assert detail.first_response_at == at(2)
    assert not detail.cut


def test_the_close_in_a_part_is_the_last_one_only_when_its_date_fits():
    closed = [event("closed", 3, "maintainer"), event("reopened", 9, "newcomer")]
    # GitHub says that the pull request was closed at 40 hours. That close was not read.
    early = detail_from_timeline(pull(closed=40), closed, partial=True)
    assert (early.closed_by, early.closed_by_kind) == (None, "unread")
    # GitHub can write the event a second after the date of the pull request.
    second = 1 / 3600
    late = event("closed", 40 + second, "stale[bot]", "Bot")
    found = detail_from_timeline(pull(closed=40), [*closed, late], partial=True)
    assert (found.closed_by, found.closed_by_kind) == ("stale[bot]", "bot")
    # A timeline that was read to its end needs no such check.
    whole = detail_from_timeline(pull(closed=40), closed)
    assert (whole.closed_by, whole.closed_by_kind) == ("maintainer", "other")


def test_an_open_or_merged_pull_request_has_no_close_that_is_missing():
    bot = [event("commented", 1, "ci[bot]", "Bot")]
    assert detail_from_timeline(pull(), bot, partial=True).closed_by_kind is None
    assert detail_from_timeline(pull(merged=9), bot, partial=True).closed_by_kind is None


def test_a_close_at_the_end_of_a_part_may_have_been_taken_back():
    minutes = 1 / 60
    close = event("closed", 5, "maintainer")
    # The reopen that would make it a slip could be the next event, which was not read.
    open_again = detail_from_timeline(pull(), [close], partial=True)
    assert open_again.first_response_at is None and open_again.cut
    # Something that happened 11 minutes later was read, and no reopen before it.
    stood = [close, event("commented", 5 + 11 * minutes, "ci[bot]", "Bot")]
    assert detail_from_timeline(pull(), stood, partial=True).first_response_at == at(5)
    # The close is the one that stands today.
    final = detail_from_timeline(pull(closed=5), [close], partial=True)
    assert (final.first_response_at, final.closed_by_kind) == (at(5), "other")


# --------------------------------------------------------------------- stats


def test_percentile():
    assert percentile([], 0.5) is None
    assert percentile([7.0], 0.9) == 7.0
    assert percentile([3.0, 1.0, 2.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([0.0, 10.0], 0.9) == pytest.approx(9.0)
    assert percentile([1.0, 2.0, 3.0, 4.0, 5.0], 1.0) == 5.0


def test_group_stats_counts_and_shares():
    pulls = [
        pull(1, "ann", merged=2),
        pull(2, "Ann", merged=4),
        pull(3, "bob", closed=10),
        pull(4, "cy", closed=50),
        pull(5, "dee", draft=True),
        pull(6, "eli"),
    ]
    details = {
        1: detail_from_timeline(pulls[0], [event("merged", 2, "maintainer")]),
        3: detail_from_timeline(pulls[2], [event("closed", 10, "bob")]),
        4: detail_from_timeline(
            pulls[3], [event("commented", 6, "maintainer"), event("closed", 50, "maintainer")]
        ),
        5: detail_from_timeline(pulls[4], []),
    }
    stats = group_stats(OUTSIDE, pulls, details)
    assert stats.prs == 6
    assert stats.authors == 5
    # "ann" and "Ann" are one author, and the only one with a merged pull request.
    assert (stats.authors_merged, stats.share_authors_merged) == (1, 0.2)
    assert (stats.merged, stats.closed_unmerged, stats.open, stats.open_draft) == (2, 2, 2, 1)
    assert stats.merge_rate == 0.3333
    assert stats.merge_rate_decided == 0.5
    assert stats.share_closed_unmerged == 0.3333
    assert stats.share_open == 0.3333
    assert stats.median_hours_to_merge == 3.0
    assert stats.p90_hours_to_merge == 3.8
    # From the four pull requests whose timeline was read.
    assert (stats.inspected, stats.responded, stats.no_response) == (4, 2, 2)
    assert stats.median_hours_to_first_response == 4.0
    assert stats.p90_hours_to_first_response == 5.6
    assert stats.closed_unmerged_inspected == 2
    assert stats.closed_no_human_comment == 1
    assert stats.closed_no_human_comment_by == {"author": 1}
    assert stats.share_closed_no_human_comment == 0.25


def test_group_stats_leave_open_what_a_cut_timeline_does_not_show():
    bot = event("commented", 1, "ci[bot]", "Bot")
    pulls = [pull(1, closed=9), pull(2, closed=9), pull(3), pull(4, merged=9), pull(5, closed=2)]
    details = {
        1: detail_from_timeline(pulls[0], [bot, event("closed", 9, "newcomer")]),
        2: detail_from_timeline(pulls[1], [bot], partial=True),
        3: detail_from_timeline(pulls[2], [bot], partial=True),
        4: detail_from_timeline(pulls[3], [event("commented", 3, "maintainer")], partial=True),
        # A person closed it. Whether somebody wrote a comment later is not known.
        5: detail_from_timeline(pulls[4], [event("closed", 2, "maintainer")], partial=True),
    }
    stats = group_stats(OUTSIDE, pulls, details)
    assert (stats.inspected, stats.responded, stats.no_response) == (5, 2, 1)
    assert stats.response_unknown == 2
    assert stats.median_hours_to_first_response == 2.5
    assert stats.closed_unmerged_inspected == 3
    assert stats.closed_no_human_comment == 1
    assert stats.closed_human_comment_unknown == 2
    assert stats.closed_no_human_comment_by == {"author": 1}
    # One of the three where it is known.
    assert stats.share_closed_no_human_comment == 0.3333


def test_a_share_of_nothing_known_is_no_share():
    only = pull(1, closed=9)
    detail = detail_from_timeline(only, [event("commented", 1, "ci[bot]", "Bot")], partial=True)
    stats = group_stats(OUTSIDE, [only], {1: detail})
    assert stats.share_closed_no_human_comment is None
    assert (stats.no_response, stats.response_unknown) == (0, 1)


def test_group_stats_of_nothing():
    stats = group_stats(INSIDE, [], {})
    assert stats.prs == 0
    assert (stats.authors, stats.authors_merged, stats.share_authors_merged) == (0, 0, None)
    assert stats.merge_rate is None
    assert stats.merge_rate_decided is None
    assert stats.median_hours_to_merge is None
    assert stats.share_closed_no_human_comment is None
    assert stats.closed_no_human_comment_by == {}


def test_only_open_pull_requests_have_no_decided_rate():
    stats = group_stats(OUTSIDE, [pull(1), pull(2)], {})
    assert stats.merge_rate == 0.0
    assert stats.merge_rate_decided is None
    assert stats.share_open == 1.0


def test_details_of_other_pull_requests_are_ignored():
    stranger = detail_from_timeline(pull(99), [event("commented", 1, "maintainer")])
    stats = group_stats(OUTSIDE, [pull(1)], {99: stranger})
    assert stats.inspected == 0


def test_a_response_dated_before_the_pull_request_counts_as_zero():
    early = Detail(first_response_at=at(-3), first_response_kind="comment", human_feedback=True)
    stats = group_stats(OUTSIDE, [pull(1)], {1: early})
    assert stats.median_hours_to_first_response == 0.0


def test_to_json_is_plain_data():
    data = group_stats(OUTSIDE, [pull(1, merged=1)], {}).to_json()
    assert data["group"] == "outside"
    assert data["merged"] == 1
    assert isinstance(data["closed_no_human_comment_by"], dict)
