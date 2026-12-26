"""Pure calculations: who counts as outside, what counts as a response, the numbers."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any

OUTSIDE = "outside"
INSIDE = "inside"
BOT = "bot"
OTHER = "other"

# GitHub's author_association values. An outside contributor has no write
# access and is not a member of the organisation that owns the repository.
OUTSIDE_ASSOCIATIONS = frozenset({"CONTRIBUTOR", "FIRST_TIME_CONTRIBUTOR", "FIRST_TIMER", "NONE"})
INSIDE_ASSOCIATIONS = frozenset({"MEMBER", "OWNER", "COLLABORATOR"})

# Automation that runs under an ordinary user account, so GitHub does not mark
# it as a bot. Lower case. Extend with --bot.
KNOWN_BOT_LOGINS = frozenset(
    {
        "allcontributors",
        "azure-pipelines",
        "bors",
        "claassistant",
        "codacy-production",
        "codeclimate",
        "codecov",
        "codecov-commenter",
        "codecov-io",
        "coveralls",
        "dependabot-preview",
        "facebook-github-bot",
        "gitguardian",
        "googlebot",
        "istio-testing",
        "k8s-ci-robot",
        "linux-foundation-easycla",
        "lumberbot-app",
        "meeseeksmachine",
        "mergify",
        "netlify",
        "openshift-ci-robot",
        "openshift-merge-robot",
        "patchback",
        "pre-commit-ci",
        "pytestbot",
        "rust-highfive",
        "rustbot",
        "sonarcloud",
        "stale",
        "ti-chi-bot",
        "vercel",
    }
)
_BOT_SUFFIX = re.compile(r"(?:\[bot\]|[-_](?:bot|robot))$")


def is_bot(login: str | None, account_type: str | None, extra: Iterable[str] = ()) -> bool:
    """True for GitHub Apps, accounts of type Bot and known automation accounts."""
    if account_type == "Bot":
        return True
    if not login:
        return False
    lowered = login.lower()
    if _BOT_SUFFIX.search(lowered) or lowered in KNOWN_BOT_LOGINS:
        return True
    return lowered in {name.lower() for name in extra}


@dataclass
class PullRequest:
    number: int
    title: str
    url: str
    author: str | None
    author_type: str | None
    association: str
    created_at: datetime
    closed_at: datetime | None
    merged_at: datetime | None
    draft: bool = False
    head_sha: str | None = None
    head_repo: str | None = None
    base_ref: str | None = None

    @property
    def state(self) -> str:
        if self.merged_at is not None:
            return "merged"
        return "open" if self.closed_at is None else "closed"


def group_of(pr: PullRequest, extra_bots: Iterable[str] = ()) -> str:
    if is_bot(pr.author, pr.author_type, extra_bots):
        return BOT
    if pr.association in OUTSIDE_ASSOCIATIONS:
        return OUTSIDE
    if pr.association in INSIDE_ASSOCIATIONS:
        return INSIDE
    return OTHER


def sample_order(numbers: Iterable[int]) -> list[int]:
    """A fixed pseudo-random order of pull request numbers.

    Inspecting a prefix of this order gives a sample that does not depend on
    age or outcome, and a later run continues the same sequence, so cached
    details are reused.
    """
    return sorted(numbers, key=lambda n: hashlib.sha256(f"mergeodds:{n}".encode()).hexdigest())


# ------------------------------------------------------------------ timeline

_RESPONSE_EVENTS = {"commented", "reviewed", "line-commented", "commit-commented"}
# A reopen this soon after a close takes the close back.
REOPEN_WINDOW = timedelta(minutes=10)
# GitHub can write the close in a timeline a second after the pull request's own close date.
_SAME_CLOSE = timedelta(minutes=1)


@dataclass
class Detail:
    """What one pull request's timeline says about how people reacted to it."""

    first_response_at: datetime | None = None
    first_response_by: str | None = None
    first_response_kind: str | None = None  # comment, review, merge or close
    human_feedback: bool = False  # a comment or review from a person other than the author
    closed_by: str | None = None
    closed_by_kind: str | None = None  # author, bot, other, unknown or unread
    bot_comments: list[dict[str, Any]] = field(default_factory=list)
    partial: bool = False  # the timeline goes on after the part that was read

    @property
    def cut(self) -> bool:
        """True when the reading ended at its limit and not because a person had commented."""
        return self.partial and not self.human_feedback


def _event_time(event: dict[str, Any]) -> datetime | None:
    value = event.get("at")
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def detail_from_timeline(
    pr: PullRequest,
    events: list[dict[str, Any]],
    extra_bots: Iterable[str] = (),
    partial: bool = False,
) -> Detail:
    """Read one slimmed timeline.

    A response is the earliest comment, review, merge or close by a person who
    is not the author and not a bot. A merge or a close counts because it is
    the first reaction the author sees when nobody wrote before it. A close that
    another person than the author reopens within REOPEN_WINDOW does not count:
    closing and reopening at once is how some maintainers restart CI. When the
    author reopens it, the author has seen the close. A close that stood for
    longer was seen as an answer too, and a later reopen does not change that.
    Labels, renames, assignments and review requests do not count.

    ``partial`` says that ``events`` are the first part of a longer timeline. What
    the rest could change is then left open: nobody is said to be silent, a close at
    the end of the part counts only when it is known to stand, and the last close
    has to be the one that GitHub gives as the date of the pull request.
    """
    detail = Detail(partial=partial)
    author = (pr.author or "").lower()
    decisions: list[tuple[datetime, str, str]] = []
    times = [when for event in events if (when := _event_time(event)) is not None]
    final_close_read = False

    def is_final(close: datetime | None) -> bool:
        """True for the close that stands today."""
        if close is None or pr.closed_at is None:
            return False
        return abs(close - pr.closed_at) <= _SAME_CLOSE

    def too_late_to_tell(close: datetime) -> bool:
        """True when a reopen that takes this close back could be in the part not read."""
        return partial and not is_final(close) and max(times) < close + REOPEN_WINDOW

    reopened = [
        when
        for event in events
        if event.get("event") == "reopened"
        and (login := event.get("login"))
        and login.lower() != author
        and not is_bot(login, event.get("type"), extra_bots)
        and (when := _event_time(event)) is not None
    ]
    for event in events:
        kind = event.get("event")
        login = event.get("login")
        when = _event_time(event)
        bot = is_bot(login, event.get("type"), extra_bots)
        by_author = bool(login) and login.lower() == author
        if kind in _RESPONSE_EVENTS:
            if bot:
                if event.get("body"):
                    detail.bot_comments.append(event)
                continue
            if by_author or not login or when is None:
                continue
            if kind == "reviewed" and (event.get("state") or "").lower() == "pending":
                continue
            detail.human_feedback = True
            if detail.first_response_at is None or when < detail.first_response_at:
                detail.first_response_at = when
                detail.first_response_by = login
                detail.first_response_kind = "review" if kind == "reviewed" else "comment"
        elif kind in ("closed", "merged"):
            if kind == "closed":
                # A reopened pull request can be closed again: the last close stands.
                final_close_read = is_final(when)
                detail.closed_by = login
                if not login:
                    detail.closed_by_kind = "unknown"
                elif by_author:
                    detail.closed_by_kind = "author"
                else:
                    detail.closed_by_kind = "bot" if bot else "other"
            if not login or when is None or bot or by_author:
                continue
            if kind == "closed" and any(when <= r <= when + REOPEN_WINDOW for r in reopened):
                continue
            if kind == "closed" and too_late_to_tell(when):
                continue
            decisions.append((when, login, "merge" if kind == "merged" else "close"))
    if decisions:
        # A merge writes a "merged" and a "closed" event at the same second.
        when, login, kind = min(decisions, key=lambda item: (item[0], item[2] != "merge"))
        if detail.first_response_at is None or when < detail.first_response_at:
            detail.first_response_at = when
            detail.first_response_by = login
            detail.first_response_kind = kind
    if partial and pr.state == "closed" and not final_close_read:
        detail.closed_by, detail.closed_by_kind = None, "unread"
    return detail


# --------------------------------------------------------------------- stats


def percentile(values: list[float], fraction: float) -> float | None:
    """Linear-interpolation percentile. ``fraction`` is between 0 and 1."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _hours(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds() / 3600.0


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


@dataclass
class GroupStats:
    group: str
    prs: int = 0
    authors: int = 0
    authors_merged: int = 0  # authors with at least one merged pull request
    share_authors_merged: float | None = None
    merged: int = 0
    closed_unmerged: int = 0
    open: int = 0
    open_draft: int = 0
    merge_rate: float | None = None
    merge_rate_decided: float | None = None
    share_closed_unmerged: float | None = None
    share_open: float | None = None
    median_hours_to_merge: float | None = None
    p90_hours_to_merge: float | None = None
    # The fields below come from the pull requests whose timeline was read.
    # The two "unknown" counts are timelines that were cut before they showed the answer.
    inspected: int = 0
    responded: int = 0
    no_response: int = 0
    response_unknown: int = 0
    median_hours_to_first_response: float | None = None
    p90_hours_to_first_response: float | None = None
    closed_unmerged_inspected: int = 0
    closed_no_human_comment: int = 0
    closed_no_human_comment_by: dict[str, int] = field(default_factory=dict)
    closed_human_comment_unknown: int = 0
    share_closed_no_human_comment: float | None = None  # of those where it is known

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def group_stats(group: str, pulls: list[PullRequest], details: dict[int, Detail]) -> GroupStats:
    """Numbers for one group. ``details`` holds the pull requests that were inspected."""
    stats = GroupStats(group=group, prs=len(pulls))
    stats.authors = len({(pr.author or "").lower() for pr in pulls})
    stats.authors_merged = len({(pr.author or "").lower() for pr in pulls if pr.merged_at})
    stats.share_authors_merged = _round(_share(stats.authors_merged, stats.authors), 4)
    merge_hours: list[float] = []
    response_hours: list[float] = []
    closers: dict[str, int] = {}
    for pr in pulls:
        if pr.merged_at is not None:
            stats.merged += 1
            merge_hours.append(_hours(pr.created_at, pr.merged_at))
        elif pr.closed_at is not None:
            stats.closed_unmerged += 1
        else:
            stats.open += 1
            stats.open_draft += int(pr.draft)
        detail = details.get(pr.number)
        if detail is None:
            continue
        stats.inspected += 1
        if detail.first_response_at is not None:
            stats.responded += 1
            response_hours.append(max(0.0, _hours(pr.created_at, detail.first_response_at)))
        elif detail.cut:
            stats.response_unknown += 1
        else:
            stats.no_response += 1
        if pr.state == "closed":
            stats.closed_unmerged_inspected += 1
            if detail.cut:
                stats.closed_human_comment_unknown += 1
            elif not detail.human_feedback:
                stats.closed_no_human_comment += 1
                key = detail.closed_by_kind or "unknown"
                closers[key] = closers.get(key, 0) + 1
    decided = stats.merged + stats.closed_unmerged
    stats.merge_rate = _round(_share(stats.merged, stats.prs), 4)
    stats.merge_rate_decided = _round(_share(stats.merged, decided), 4)
    stats.share_closed_unmerged = _round(_share(stats.closed_unmerged, stats.prs), 4)
    stats.share_open = _round(_share(stats.open, stats.prs), 4)
    stats.median_hours_to_merge = _round(percentile(merge_hours, 0.5))
    stats.p90_hours_to_merge = _round(percentile(merge_hours, 0.9))
    stats.median_hours_to_first_response = _round(percentile(response_hours, 0.5))
    stats.p90_hours_to_first_response = _round(percentile(response_hours, 0.9))
    stats.closed_no_human_comment_by = dict(sorted(closers.items()))
    known = stats.inspected - stats.closed_human_comment_unknown
    stats.share_closed_no_human_comment = _round(_share(stats.closed_no_human_comment, known), 4)
    return stats
