"""The merged shares behind the README section "Compared with an earlier count".

It reads only the cache (offline), for pull requests opened from 2026-07-15 to
2026-11-18. The states are those of 2026-11-17, the day of the earlier count,
rebuilt from the merge and close dates, so the result does not depend on the
day the cache was filled.
"""

from __future__ import annotations

from datetime import datetime, timezone

from mergeodds.collect import fetch_pulls
from mergeodds.github import GitHub, default_cache_dir
from mergeodds.metrics import BOT, OUTSIDE, PullRequest, group_of

SINCE = datetime(2026, 7, 15, tzinfo=timezone.utc)
UNTIL = datetime(2026, 11, 18, tzinfo=timezone.utc)
REPOS = [
    "marshmallow-code/marshmallow",
    "pytest-dev/pytest",
    "pdm-project/pdm",
    "python-humanize/humanize",
]


def state(pr: PullRequest) -> str:
    def by_then(when: datetime | None) -> bool:
        return when is not None and when < UNTIL

    if by_then(pr.merged_at):
        return "merged"
    return "closed" if by_then(pr.closed_at) else "open"


def share(merged: int, total: int) -> str:
    return f"{merged}/{total} = {merged / total:.0%}"


def main() -> None:
    gh = GitHub(cache_dir=default_cache_dir(), offline=True)
    for repo in REPOS:
        pulls = fetch_pulls(gh, repo, SINCE, UNTIL)
        outside = [pr for pr in pulls if group_of(pr) == OUTSIDE]
        with_bots = [pr for pr in pulls if group_of(pr) in (OUTSIDE, BOT)]
        states = [state(pr) for pr in outside]
        merged, closed = states.count("merged"), states.count("closed")
        bot_states = [state(pr) for pr in with_bots]
        bot_merged, bot_closed = bot_states.count("merged"), bot_states.count("closed")
        print(
            f"{repo:30} outside: merged {share(merged, len(outside))}, of decided "
            f"{share(merged, merged + closed)} | outside and bots, open left out: "
            f"{share(bot_merged, bot_merged + bot_closed)}"
        )


if __name__ == "__main__":
    main()
