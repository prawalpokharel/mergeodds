"""The report, built from the recorded responses in tests/fixtures/cache."""

from __future__ import annotations

import json
import re

import pytest

from helpers import (
    FIXTURE_NOW,
    FIXTURE_REPO,
    recorded_client,
    recorded_options,
)
from mergeodds import __version__
from mergeodds.collect import collect
from mergeodds.metrics import OUTSIDE, group_of
from mergeodds.report import (
    COMPARE_COLUMNS,
    build_report,
    compare_row,
    fmt_hours,
    fmt_share,
    render_compare,
    render_text,
)

# ------------------------------------------------------------- recorded run


def test_the_recorded_run_needs_no_network(recorded):
    data, report = recorded
    assert data.stopped_by is None
    assert data.unavailable == {}
    assert report["api"] == {
        "authenticated": False,
        "requests": 0,
        "file_requests": 0,
        "served_from_cache": 55,
        "served_stale": 0,
        "rate_limit_remaining": None,
        "rate_limit_resets_at": None,
        "stopped_by": None,
    }


def test_header_fields(recorded):
    _, report = recorded
    assert report["tool"]["name"] == "mergeodds"
    assert report["repo"] == "marshmallow-code/marshmallow"
    assert report["url"] == "https://github.com/marshmallow-code/marshmallow"
    assert report["generated_at"] == "2026-12-04T12:45:00Z"
    assert report["data_read_at"] == "2026-12-04T12:41:50Z"
    assert report["window"] == {
        "since": "2026-07-15T00:00:00Z",
        "until": "2026-12-04T12:45:00Z",
        "days": 142.5,
    }


def test_counts(recorded):
    _, report = recorded
    assert report["counts"] == {
        "listed": 123,
        "outside": 89,
        "inside": 15,
        "bots_excluded": 19,
        "other_excluded": 0,
    }


def test_outside_contributors(recorded):
    _, report = recorded
    assert report["groups"]["outside"] == {
        "group": "outside",
        "prs": 89,
        "authors": 65,
        "authors_merged": 3,
        "share_authors_merged": 0.0462,
        "merged": 3,
        "closed_unmerged": 63,
        "open": 23,
        "open_draft": 0,
        "merge_rate": 0.0337,
        "merge_rate_decided": 0.0455,
        "share_closed_unmerged": 0.7079,
        "share_open": 0.2584,
        "median_hours_to_merge": 68.22,
        "p90_hours_to_merge": 628.59,
        "inspected": 40,
        "responded": 27,
        "no_response": 13,
        "response_unknown": 0,
        "median_hours_to_first_response": 28.42,
        "p90_hours_to_first_response": 331.39,
        "closed_unmerged_inspected": 29,
        "closed_no_human_comment": 12,
        "closed_no_human_comment_by": {"author": 4, "bot": 2, "other": 6},
        "closed_human_comment_unknown": 0,
        "share_closed_no_human_comment": 0.3,
    }


def test_members(recorded):
    _, report = recorded
    inside = report["groups"]["inside"]
    assert (inside["prs"], inside["authors"]) == (15, 3)
    assert (inside["merged"], inside["closed_unmerged"], inside["open"]) == (10, 1, 4)
    assert (inside["merge_rate"], inside["merge_rate_decided"]) == (0.6667, 0.9091)
    assert inside["median_hours_to_merge"] == 20.26
    assert inside["inspected"] == 0
    assert inside["median_hours_to_first_response"] is None


def test_the_counts_add_up(recorded):
    _, report = recorded
    counts = report["counts"]
    assert counts["listed"] == sum(
        counts[key] for key in ("outside", "inside", "bots_excluded", "other_excluded")
    )
    for group in report["groups"].values():
        assert group["prs"] == group["merged"] + group["closed_unmerged"] + group["open"]
        answers = group["responded"] + group["no_response"] + group["response_unknown"]
        assert group["inspected"] == answers
        assert group["closed_no_human_comment"] == sum(group["closed_no_human_comment_by"].values())
        assert group["closed_no_human_comment"] <= group["closed_unmerged_inspected"]


def test_sampling(recorded):
    _, report = recorded
    assert report["sampling"] == {
        "outside": {
            "inspected": 40,
            "of": 89,
            "cap": 40,
            "no_timeline": 0,
            "cut_timelines": 0,
            "complete": False,
            "stopped_by": "sample_cap",
        },
        "inside": {
            "inspected": 0,
            "of": 15,
            "cap": 0,
            "no_timeline": 0,
            "cut_timelines": 0,
            "complete": False,
            "stopped_by": "not_requested",
        },
    }


def test_gates_of_the_recorded_run(recorded):
    _, report = recorded
    gates = report["gates"]
    assert {key: gate["status"] for key, gate in gates.items()} == {
        "pr_creation": "open",
        "bot_closures": "observed",
        "ci_approval": "observed",
        "dco": "not_found",
        "cla": "stated_not_required",
        "branch_rules": "found",
        "ai_policy": "allowed_with_human_review",
    }
    assert gates["bot_closures"]["extra"] == {
        "inspected": 40,
        "closed_by_bot": [3127, 3131],
        "bots": {"github-actions[bot]": 2},
        "close_not_read": 0,
    }
    assert gates["bot_closures"]["evidence"][1] == {
        "where": "comment by github-actions[bot] on pull request #3127",
        "quote": (
            "@… You do not have permission to open a PR without being assigned to the "
            "referenced issue (#2032)."
        ),
        "url": "https://github.com/marshmallow-code/marshmallow/pull/3127#issuecomment-7243678316",
        "rule": None,
    }
    assert gates["ci_approval"]["summary"] == (
        "11 workflow runs on 11 fork commits were held for maintainer approval. "
        "Outside PRs with such a run on their latest commit: 7 of 89"
    )
    assert gates["ci_approval"]["extra"]["held_runs"] == 12  # the total GitHub reports
    assert gates["ci_approval"]["extra"]["outside_prs_with_held_run"] == [
        3106,
        3107,
        3110,
        3111,
        3112,
        3114,
        3122,
    ]
    assert gates["branch_rules"]["extra"]["required_status_checks"] == [
        "mypy",
        "pre-commit.ci - pr",
        "Build package",
        "3.11",
        "3.15",
    ]
    assert gates["cla"]["evidence"][0]["quote"] == "We do not require a CLA."
    assert gates["dco"]["checked"] == [
        "repository field web_commit_signoff_required",
        "required status checks on the default branch",
        "checks and statuses of pull request #3051",
        "marshmallow-code/.github: CONTRIBUTING.md",
        "the first 300 characters of bot comments on 40 inspected pull requests",
    ]


def test_the_policy_evidence_points_at_the_matched_lines(recorded):
    _, report = recorded
    gate = report["gates"]["ai_policy"]
    assert gate["summary"] == "allowed with human review"
    # The deciding line first, then one line of every other kind, then the rest.
    assert [(e["rule"], e["where"]) for e in gate["evidence"]] == [
        ("review-understand", "marshmallow-code/.github: AI_POLICY.md line 8"),
        ("permit-we-allow", "marshmallow-code/.github: AI_POLICY.md line 8"),
        ("ban-do-not-submit", "marshmallow-code/.github: AI_POLICY.md line 13"),
        ("review-no-excuse", "marshmallow-code/.github: AI_POLICY.md line 11"),
    ]
    assert gate["evidence"][0]["url"] == (
        "https://github.com/marshmallow-code/.github/blob/HEAD/AI_POLICY.md?plain=1#L8-L9"
    )


def test_the_report_is_plain_json(recorded):
    _, report = recorded
    assert json.loads(json.dumps(report)) == report


def test_no_login_of_a_person_is_in_the_report(recorded):
    # The report counts people. It does not name them.
    _, report = recorded
    text = json.dumps(report) + render_text(report)
    assert not re.search(r"user-\d{3}", text)


# ------------------------------------------------------------ terminal view


def test_a_report_from_old_and_new_answers_names_both_dates(recorded):
    _, report = recorded
    mixed = {**report, "data_read_until": "2026-12-09T21:18:40Z"}
    text = " ".join(render_text(mixed).split())
    assert "GitHub data read between 2026-12-04 12:41 and 2026-12-09 21:18 UTC." in text
    # The answers of one run are minutes apart.
    soon = {**report, "data_read_until": "2026-12-04T13:20:00Z"}
    assert "GitHub data as of 2026-12-04 12:41 UTC." in render_text(soon)


def test_the_terminal_report(recorded):
    _, report = recorded
    lines = render_text(report, 100).splitlines()
    assert lines[0] == f"mergeodds {__version__}  marshmallow-code/marshmallow"
    assert lines[1] == (
        "Pull requests opened 2026-07-15 to 2026-12-04 (142.5 days). "
        "GitHub data as of 2026-12-04 12:41 UTC."
    )
    assert "  pull requests                         89                    15" in lines
    assert "  merged                                3 (3%)                10 (67%)" in lines
    assert "  closed without merge                  63 (71%)              1 (7%)" in lines
    assert "  still open                            23 (26%)              4 (27%)" in lines
    assert "  merged, of those decided              5%                    91%" in lines
    assert "  median time to merge                  2.8d                  20.3h" in lines
    assert "  authors with a merged pull request    3 of 65 (5%)          3 of 3 (100%)" in lines
    assert (
        "  from pull request timelines           outside (40 of 89)    inside (not read)" in lines
    )
    assert "  median time to first human response   28.4h (n=27)          –" in lines
    assert "  no human response so far              13 of 40              –" in lines
    assert "  closed with no human comment          12 of 40 (30%)        –" in lines
    assert (
        "    of these, closed                    4 by the author, 2 by a bot, 6 by someone else"
        in lines
    )
    assert "  Who can open pull requests    anyone" in lines
    assert "  Closed by a bot               2 of the 40 inspected outside PRs" in lines
    assert "  DCO sign-off                  not found" in lines
    assert "  CLA                           the project says it is not required" in lines
    assert "  Rules on branch dev           5 required status checks" in lines
    assert "  AI contribution policy        allowed with human review" in lines
    assert lines[-3] == "0 API requests and 0 file downloads, 55 answers from the cache, no token."
    assert lines[-2].startswith("These numbers describe the past")


def test_the_terminal_report_says_what_the_sample_is(recorded):
    _, report = recorded
    text = render_text(report, 100)
    assert "40 of 89 outside pull requests were read, in a fixed random order (--sample)." in text
    assert "Set GITHUB_TOKEN to read all of them." in text


@pytest.mark.parametrize("width", [80, 100, 110])
def test_lines_fit_the_width_except_links(recorded, width):
    _, report = recorded
    for line in render_text(report, width).splitlines():
        assert len(line) <= width or line.strip().startswith("https://"), line


def test_rendering_is_repeatable(recorded):
    _, report = recorded
    assert render_text(report, 100) == render_text(json.loads(json.dumps(report)), 100)
    assert render_text(report, 100).endswith("\n")


def test_at_most_three_quotes_per_gate_are_printed(recorded):
    _, report = recorded
    crowded = json.loads(json.dumps(report))
    gate = crowded["gates"]["ai_policy"]
    gate["evidence"] = [dict(gate["evidence"][0], where=f"file line {n}") for n in range(5)]
    text = render_text(crowded, 100)
    assert "file line 2" in text and "file line 3" not in text
    assert "and 2 more matched lines in --json" in text


# ------------------------------------------------- sampling notes and footer


def report_with(recorded, **changes):
    _, report = recorded
    copy = json.loads(json.dumps(report))
    for dotted, value in changes.items():
        target = copy
        *parents, last = dotted.split("__")
        for key in parents:
            target = target[key]
        target[last] = value
    return copy


def test_note_when_the_rate_limit_stopped_the_reading(recorded):
    text = render_text(report_with(recorded, sampling__outside__stopped_by="rate_limit"))
    assert "The rate limit stopped the reading after 40 of 89 outside pull requests." in text
    assert "Set GITHUB_TOKEN to read all of them." in text


def test_note_when_offline(recorded):
    text = render_text(report_with(recorded, sampling__outside__stopped_by="offline"))
    assert (
        "The reading stopped after 40 of 89 outside pull requests, at the first one that is not "
        "in the cache (--offline)."
    ) in " ".join(text.split())
    assert "GITHUB_TOKEN" not in text


def test_note_when_no_timeline_was_asked_for(recorded):
    text = render_text(report_with(recorded, sampling__outside__stopped_by="not_requested"))
    assert "Timelines were not read (--sample 0)." in text


def test_note_when_github_has_no_timeline_for_some(recorded):
    changed = report_with(
        recorded,
        sampling__outside__stopped_by="no_timeline",
        sampling__outside__inspected=87,
        sampling__outside__no_timeline=2,
    )
    text = " ".join(render_text(changed).split())
    assert "87 of 89 outside pull requests were read." in text
    assert "GitHub returned no timeline for 2 of the pull requests that were chosen." in text
    assert "rate limit" not in text
    assert "Set GITHUB_TOKEN" not in text


def test_note_for_a_sample_with_a_missing_timeline(recorded):
    text = " ".join(render_text(report_with(recorded, sampling__outside__no_timeline=1)).split())
    assert "40 of 89 outside pull requests were read, in a fixed random order (--sample)." in text
    assert "GitHub returned no timeline for 1 of the pull requests that were chosen." in text
    assert "Set GITHUB_TOKEN to read all of them." in text


def test_note_when_the_reading_ended_early_for_no_named_reason(recorded):
    text = render_text(report_with(recorded, sampling__outside__stopped_by="incomplete"))
    assert "40 of 89 outside pull requests were read." in " ".join(text.split())
    assert "in a fixed random order" not in text


def with_cut_timelines(recorded, response: int, comment: int, cut: int):
    """The recorded report as it would be if some of its 40 timelines had been cut."""
    _, report = recorded
    group = report["groups"]["outside"]
    return report_with(
        recorded,
        sampling__outside__cut_timelines=cut,
        groups__outside__no_response=group["no_response"] - response,
        groups__outside__response_unknown=response,
        groups__outside__closed_human_comment_unknown=comment,
    )


def test_a_cut_timeline_is_counted_and_never_called_silent(recorded):
    text = render_text(with_cut_timelines(recorded, response=2, comment=1, cut=2), 100)
    lines = text.splitlines()
    assert "outside (40 of 89, 2 cut)" in text
    unanswered = recorded[1]["groups"]["outside"]["no_response"]
    row = next(line for line in lines if "no human response so far" in line)
    assert f"{unanswered - 2} of 38, 2 not known" in row
    row = next(line for line in lines if "closed with no human comment" in line)
    assert " of 39 (" in row and "), 1 not known" in row
    assert (
        "2 timelines were cut after 500 events, the most that are read. No person had commented "
        "up to there, so whether somebody did later is not known."
    ) in " ".join(text.split())
    one = " ".join(render_text(with_cut_timelines(recorded, 1, 0, 1), 100).split())
    assert "1 timeline was cut after 500 events" in one


def test_nothing_is_said_about_cut_timelines_when_there_is_none(recorded):
    text = render_text(recorded[1])
    assert "not known" not in text and "cut after" not in text


def test_the_heading_says_how_many_of_all_timelines_were_cut(recorded):
    whole = {"inspected": 7, "of": 7, "cap": None, "no_timeline": 0}
    cut = {**whole, "cut_timelines": 2, "complete": False, "stopped_by": "timeline_cap"}
    text = render_text(report_with(recorded, sampling__outside=cut))
    assert "from pull request timelines           outside (all 7, 2 cut)" in text
    full = {**whole, "cut_timelines": 0, "complete": True, "stopped_by": None}
    assert "outside (all 7) " in render_text(report_with(recorded, sampling__outside=full))


def test_a_cut_timeline_of_a_member_is_counted_too(recorded):
    text = render_text(report_with(recorded, sampling__inside__cut_timelines=1))
    assert "1 timeline was cut after 500 events" in " ".join(text.split())


def test_when_every_timeline_was_cut_the_rows_say_not_known(recorded):
    changed = report_with(
        recorded,
        sampling__outside__cut_timelines=40,
        groups__outside__responded=0,
        groups__outside__no_response=0,
        groups__outside__response_unknown=40,
        groups__outside__closed_human_comment_unknown=40,
    )
    lines = [" ".join(line.split()) for line in render_text(changed).splitlines()]
    assert "no human response so far not known –" in lines
    assert "closed with no human comment not known –" in lines
    row = compare_row(changed)
    assert (row[5], row[6]) == ("not known", "not known")


def test_no_token_hint_for_someone_who_has_one(recorded):
    text = render_text(report_with(recorded, api__authenticated=True))
    assert "Set GITHUB_TOKEN" not in text
    assert "with a token." in text


def test_footer_shows_the_budget_and_stale_answers(recorded):
    text = render_text(
        report_with(
            recorded,
            api__requests=51,
            api__file_requests=3,
            api__rate_limit_remaining=9,
            api__rate_limit_resets_at="2026-12-04T13:20:11Z",
            api__served_stale=2,
        )
    )
    assert (
        "51 API requests and 3 file downloads, 55 answers from the cache, 9 requests left until "
        "13:20 UTC, no token." in text.replace("\n", " ")
    )
    assert "2 answers came from an expired cache entry" in text


def test_footer_counts_are_singular_for_one(recorded):
    text = render_text(
        report_with(
            recorded,
            api__requests=1,
            api__file_requests=1,
            api__served_from_cache=1,
            api__rate_limit_remaining=1,
            api__served_stale=1,
        )
    )
    flat = text.replace("\n", " ")
    assert "1 API request and 1 file download, 1 answer from the cache, 1 request left" in flat
    assert "1 answer came from an expired cache entry" in flat
    assert "4,999 requests left" in render_text(
        report_with(recorded, api__rate_limit_remaining=4999)
    )


def test_other_associations_are_mentioned_only_when_present(recorded):
    assert "another association" not in render_text(recorded[1])
    text = render_text(report_with(recorded, counts__other_excluded=2))
    assert "2 with another association (left out)" in text.replace("\n", " ")


# -------------------------------------------- sampling reasons from real data


def collected(**overrides):
    client = recorded_client()
    data = collect(client, *FIXTURE_REPO, recorded_options(**overrides), FIXTURE_NOW)
    return build_report(data, client, FIXTURE_NOW)


def test_asking_for_more_than_the_cache_holds_stops_as_offline():
    report = collected(sample=60)
    assert report["sampling"]["outside"] == {
        "inspected": 40,
        "of": 89,
        "cap": 60,
        "no_timeline": 0,
        "cut_timelines": 0,
        "complete": False,
        "stopped_by": "offline",
    }
    assert report["api"]["stopped_by"] == "offline"
    assert report["groups"]["outside"]["inspected"] == 40


def test_a_smaller_sample_is_a_prefix_of_the_larger_one():
    small = collected(sample=10)
    assert small["sampling"]["outside"]["inspected"] == 10
    assert small["sampling"]["outside"]["stopped_by"] == "sample_cap"
    # The list numbers do not depend on the sample.
    full = collected()
    for key in ("prs", "merged", "closed_unmerged", "open", "median_hours_to_merge"):
        assert small["groups"]["outside"][key] == full["groups"]["outside"][key]
    assert small["gates"]["bot_closures"]["extra"]["inspected"] == 10


def test_sample_zero_reads_no_timeline_and_says_so():
    report = collected(sample=0)
    outside = report["groups"]["outside"]
    assert outside["inspected"] == 0
    assert outside["median_hours_to_first_response"] is None
    assert report["sampling"]["outside"]["stopped_by"] == "not_requested"
    assert report["gates"]["bot_closures"]["status"] == "unknown"
    text = render_text(report)
    assert "from pull request timelines           outside (not read)" in text
    assert "Timelines were not read (--sample 0)." in text


def test_a_narrower_window_counts_fewer_pull_requests():
    from datetime import datetime, timezone

    report = collected(since=datetime(2026, 11, 1, tzinfo=timezone.utc), sample=0)
    assert report["counts"]["listed"] < 123
    assert report["window"]["since"] == "2026-11-01T00:00:00Z"
    until = datetime(2026, 11, 18, tzinfo=timezone.utc)
    earlier = collected(until=until, sample=0)
    assert earlier["window"]["until"] == "2026-11-18T00:00:00Z"
    assert earlier["counts"]["listed"] < 123


def test_extra_bots_move_pull_requests_out_of_the_groups():
    plain = collected(sample=0)
    client = recorded_client()
    data = collect(client, *FIXTURE_REPO, recorded_options(sample=0), FIXTURE_NOW)
    outside = [pr.author for pr in data.pulls if group_of(pr) == OUTSIDE]
    busiest = max(set(outside), key=outside.count)
    told = collected(sample=0, extra_bots=(busiest,))
    assert told["counts"]["bots_excluded"] == plain["counts"]["bots_excluded"] + outside.count(
        busiest
    )
    assert told["counts"]["outside"] == plain["counts"]["outside"] - outside.count(busiest)


# ------------------------------------------------------------------- formats


@pytest.mark.parametrize(
    ("hours", "text"),
    [
        (None, "–"),
        (0.0, "1m"),
        (0.25, "15m"),
        (0.99, "59m"),
        (1.0, "1.0h"),
        (20.26, "20.3h"),
        (47.9, "47.9h"),
        (48.0, "2.0d"),
        (68.22, "2.8d"),
        (628.59, "26.2d"),
    ],
)
def test_fmt_hours(hours, text):
    assert fmt_hours(hours) == text


@pytest.mark.parametrize(
    ("share", "text"), [(None, "–"), (0.0, "0%"), (0.0337, "3%"), (0.9091, "91%"), (1.0, "100%")]
)
def test_fmt_share(share, text):
    assert fmt_share(share) == text


# ------------------------------------------------------------------- compare


def test_compare_row(recorded):
    _, report = recorded
    assert compare_row(report) == [
        "marshmallow-code/marshmallow",
        "89",
        "3%",
        "5%",
        "2.8d",
        # 13 of the 40 read have no human response, so the median covers 27.
        "28.4h (27/40 answered)",
        "30% (n=40)",
        "26%",
        "allowed with human review",
        "not found",
        "says no",
        "held runs seen",
        "anyone",
    ]
    assert len(COMPARE_COLUMNS) == 13


@pytest.mark.parametrize(
    ("status", "word"),
    [
        ("found", "yes"),
        ("not_found", "not found"),
        ("stated_not_required", "says no"),
        ("mentioned", "mentioned"),
    ],
)
def test_compare_row_words_for_a_sign_off_or_an_agreement(recorded, status, word):
    row = compare_row(report_with(recorded, gates__dco__status=status, gates__cla__status=status))
    assert (row[9], row[10]) == (word, word)


def test_compare_row_without_timelines():
    row = compare_row(collected(sample=0))
    assert (row[5], row[6]) == ("–", "–")


def test_compare_row_with_a_cut_timeline(recorded):
    report = with_cut_timelines(recorded, response=1, comment=2, cut=2)
    group = report["groups"]["outside"]
    row = compare_row(report)
    assert row[5].endswith(f"({group['responded']}/39 answered, 1 not known)")
    assert row[6].endswith("(n=38, 2 not known)")
    lines = render_compare([report]).splitlines()
    assert lines[-1] == (
        "Not known: the timeline was cut after 500 events, the most that are read, before a "
        "person had commented."
    )
    assert "Not known:" not in render_compare([recorded[1]])


def test_compare_table(recorded):
    _, report = recorded
    failed = {
        "repo": "octo/missing",
        "error": "not found",
        "message": "octo/missing was not found.",
    }
    lines = render_compare([report, failed]).splitlines()
    assert lines[0].split("  ")[0] == "repository"
    assert set(lines[1].replace(" ", "")) == {"-"}
    assert lines[2].startswith("marshmallow-code/marshmallow  89           3%      5%")
    assert lines[3] == "octo/missing                  not found"
    assert lines[4] == ""
    assert lines[5] == (
        "Pull requests opened 2026-07-15 to 2026-12-04, bots left out. n is the number of pull "
        "requests a timeline cell is based on. The first-response median covers the answered "
        "ones."
    )
    # Every column starts at the same place in the header and the rows.
    for column in ("AI policy", "CI approval"):
        start = lines[0].index(column)
        assert lines[1][start - 1] == " " and lines[1][start] == "-"


def test_compare_table_as_markdown(recorded):
    _, report = recorded
    failed = {"repo": "octo/missing", "error": "rate limit reached", "message": "…"}
    lines = render_compare([report, failed], markdown=True).splitlines()
    assert lines[0] == "| " + " | ".join(COMPARE_COLUMNS) + " |"
    assert lines[1] == "|" + "---|" * 13
    assert lines[2].startswith("| marshmallow-code/marshmallow | 89 | 3% | 5% | 2.8d |")
    assert lines[3].startswith("| octo/missing | rate limit reached |")
    assert all(line.count("|") == 14 for line in lines)
    assert len(lines) == 4


def test_compare_with_only_failures_has_no_window_line():
    text = render_compare([{"repo": "octo/missing", "error": "not found", "message": "x"}])
    assert text.count("\n") == 3
    assert "Pull requests opened" not in text


def test_wide_cells_push_the_second_column_out(recorded):
    wide = report_with(
        recorded,
        sampling__outside__inspected=300,
        sampling__outside__of=12345,
        groups__outside__prs=12345,
    )
    lines = render_text(wide, 100).splitlines()
    header = next(line for line in lines if "from pull request timelines" in line)
    assert "outside (300 of 12,345)  inside (not read)" in header
    merged = next(line for line in lines if line.startswith("  merged   "))
    assert merged.index("10 (67%)") == header.index("inside (not read)")
