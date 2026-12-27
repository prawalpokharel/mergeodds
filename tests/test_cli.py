"""The command line: arguments, exit codes, messages and output formats."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from importlib import metadata
from pathlib import Path

import pytest

from helpers import (
    FIXTURE_CACHE,
    T0,
    Clock,
    DemoRepo,
    FakeTransport,
    api_action,
    api_comment,
    api_pull,
    held_run,
    rate_headers,
)
from mergeodds import __version__, cli
from mergeodds.cli import (
    EXIT_ERROR,
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_RATE_LIMIT,
    EXIT_USAGE,
    UsageError,
    explain,
    main,
    parse_repo,
    parse_sample,
    parse_since,
)
from mergeodds.collect import ListingIncomplete, ListingTooLarge
from mergeodds.github import (
    API_URL,
    RAW_URL,
    GitHub,
    GitHubError,
    NotFound,
    OfflineMiss,
    RateLimited,
)

RECORDED = [
    "marshmallow-code/marshmallow",
    "--since",
    "2026-07-15",
    "--until",
    "2026-12-04T12:45:00Z",
    "--offline",
    "--cache-dir",
    str(FIXTURE_CACHE),
]
WINDOW = ["--since", "2026-03-03", "--until", "2026-06-01T12:00:00Z"]


@pytest.fixture(autouse=True)
def plain_environment(monkeypatch):
    """No token from the machine running the tests, and a fixed terminal width."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setenv("COLUMNS", "100")


@pytest.fixture
def fake_network(monkeypatch, make_client, transport):
    """Make the command line talk to the fake network."""
    built = []

    def client(args, log):
        import os

        made = make_client(
            token=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
            offline=args.offline,
            refresh=args.refresh,
            wait=args.wait,
            max_age=timedelta(hours=args.max_age),
            log=log,
        )
        built.append(made)
        return made

    monkeypatch.setattr(cli, "_client", client)
    return built


# ----------------------------------------------------------------- arguments


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("octo/demo", ("octo", "demo")),
        ("  octo/demo\n", ("octo", "demo")),
        ("octo/demo.js", ("octo", "demo.js")),
        ("octo/.github", ("octo", ".github")),
        ("https://github.com/octo/demo", ("octo", "demo")),
        ("https://github.com/octo/demo/", ("octo", "demo")),
        ("http://www.github.com/octo/demo.git", ("octo", "demo")),
        ("github.com/octo/demo/pulls?q=is%3Aopen", ("octo", "demo")),
        ("https://github.com/Octo-Org/Demo_1/pull/12", ("Octo-Org", "Demo_1")),
    ],
)
def test_parse_repo(text, expected):
    assert parse_repo(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "octo",
        "octo/",
        "/demo",
        "octo demo",
        "-octo/demo",
        "https://gitlab.com/octo/demo",
        # "octo/.." would be the address of something else.
        "octo/.",
        "octo/..",
        "octo/...",
        "octo/..git",
        "https://github.com/octo/../demo",
    ],
)
def test_parse_repo_refuses_what_is_not_a_repository(text):
    with pytest.raises(UsageError, match="owner/name"):
        parse_repo(text)


def test_parse_since():
    now = datetime(2026, 12, 4, 12, 45, tzinfo=timezone.utc)
    assert parse_since("180d", now) == now - timedelta(days=180)
    assert parse_since(" 26W ", now) == now - timedelta(days=182)
    assert parse_since("2026-07-15", now) == datetime(2026, 7, 15, tzinfo=timezone.utc)
    assert parse_since("2026-07-15T10:30:00Z", now) == datetime(
        2026, 7, 15, 10, 30, tzinfo=timezone.utc
    )
    assert parse_since("2026-07-15T10:30:00+02:00", now) == datetime(
        2026, 7, 15, 8, 30, tzinfo=timezone.utc
    )


@pytest.mark.parametrize("text", ["soon", "180", "d180", "6m", "2026-13-01", ""])
def test_parse_since_refuses_other_forms(text):
    with pytest.raises(UsageError, match="180d, 26w or 2026-07-15"):
        parse_since(text, T0)


def test_parse_sample():
    assert parse_sample(None, 40) == 40
    assert parse_sample("12", 40) == 12
    assert parse_sample("0", 40) == 0
    assert parse_sample("ALL", 40) is None
    with pytest.raises(UsageError, match="sample size"):
        parse_sample("many", 40)
    with pytest.raises(UsageError, match="negative"):
        parse_sample("-3", 40)


def options_for(arguments, authenticated=False):
    report_parser, _ = cli.build_parsers()
    args = report_parser.parse_args(["octo/demo", *arguments])
    return cli._options(args, T0, authenticated)


def test_the_default_window_and_samples():
    options = options_for([])
    assert options.until == T0
    assert options.since == T0 - timedelta(days=180)
    assert (options.sample, options.inside_sample) == (40, 0)
    assert options.extra_bots == ()


def test_a_token_raises_the_default_samples():
    options = options_for([], authenticated=True)
    assert (options.sample, options.inside_sample) == (300, 100)


def test_samples_and_bots_from_the_command_line():
    options = options_for(
        ["--sample", "all", "--inside-sample", "5", "--bot", "helper", "--bot", "other"],
        authenticated=True,
    )
    assert (options.sample, options.inside_sample) == (None, 5)
    assert options.extra_bots == ("helper", "other")


def test_the_token_is_read_from_the_environment_only(monkeypatch, tmp_path):
    report_parser, _ = cli.build_parsers()
    args = report_parser.parse_args(["octo/demo", "--cache-dir", str(tmp_path)])
    assert cli._client(args, print).token is None
    monkeypatch.setenv("GH_TOKEN", "from-gh")
    assert cli._client(args, print).token == "from-gh"
    monkeypatch.setenv("GITHUB_TOKEN", "from-github")
    assert cli._client(args, print).token == "from-github"
    assert cli._client(args, print).cache_dir == tmp_path


# ------------------------------------------------------- the recorded report


def test_the_report_from_the_recorded_responses(capsys, recorded):
    assert main([*RECORDED]) == EXIT_OK
    captured = capsys.readouterr()
    from mergeodds.report import render_text

    assert captured.out == render_text(recorded[1], 100)
    assert captured.err == ""
    assert "  merged                                3 (3%)                10 (67%)" in captured.out


def test_the_recorded_report_of_the_readme_prints_from_a_checkout(capsys, monkeypatch):
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    (command,) = [line for line in readme.splitlines() if "--cache-dir tests/fixtures" in line]
    monkeypatch.chdir(root)
    assert main(command.split()[1:]) == EXIT_OK
    printed = capsys.readouterr().out
    shown = readme.split(f"{command}\n```\n\n```text\n")[1].split("```")[0]
    # The first line has the version.
    assert shown.splitlines()[1:] == printed.splitlines()[1:4]
    records = (root / "docs/records").glob("reprint-*.txt")
    assert any(printed.split("\n", 1)[1] in record.read_text("utf-8") for record in records)


def test_json_output(capsys, recorded):
    assert main([*RECORDED, "--json"]) == EXIT_OK
    document = json.loads(capsys.readouterr().out)
    expected = dict(recorded[1])
    # The run time is the only field that differs from a report built at the fixture time.
    assert document.pop("generated_at") != ""
    expected.pop("generated_at")
    assert document == expected


def test_output_to_a_file(capsys, tmp_path):
    target = tmp_path / "report.json"
    assert main([*RECORDED, "--json", "-o", str(target)]) == EXIT_OK
    assert capsys.readouterr().out == ""
    assert json.loads(target.read_text(encoding="utf-8"))["counts"]["outside"] == 89


def test_a_github_url_works_as_the_repository(capsys):
    arguments = ["https://github.com/marshmallow-code/marshmallow/pulls", *RECORDED[1:]]
    assert main(arguments) == EXIT_OK
    assert "marshmallow-code/marshmallow" in capsys.readouterr().out.splitlines()[0]


def test_a_token_asks_for_more_than_the_recorded_cache_holds(capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "not-a-real-token")
    assert main([*RECORDED]) == EXIT_OK
    out = capsys.readouterr().out
    assert "stopped after 40 of 89 outside pull requests, at the first one that is not in the" in (
        " ".join(out.split())
    )
    assert "with a token." in out
    assert "not-a-real-token" not in out


def test_sample_zero_from_the_command_line(capsys):
    assert main([*RECORDED, "--sample", "0"]) == EXIT_OK
    assert "Timelines were not read (--sample 0)." in capsys.readouterr().out


def test_offline_and_not_cached(capsys):
    code = main(["octo/unknown", "--offline", "--cache-dir", str(FIXTURE_CACHE)])
    assert code == EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("mergeodds: octo/unknown: --offline was given and this is not")


# -------------------------------------------------------------------- compare


def test_compare_prints_one_table(capsys):
    arguments = ["compare", RECORDED[0], "octo/unknown", *RECORDED[1:], "--sample", "0"]
    assert main(arguments) == EXIT_OK
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert lines[0].startswith("repository")
    assert lines[2].startswith("marshmallow-code/marshmallow  89           3%")
    assert lines[3] == "octo/unknown                  not read"
    assert "octo/unknown: --offline was given" in captured.err


def test_compare_as_markdown_and_as_json(capsys):
    assert main(["compare", *RECORDED, "--markdown"]) == EXIT_OK
    table = capsys.readouterr().out.splitlines()
    assert table[0].startswith("| repository | outside PRs | merged |")
    assert table[2].startswith(
        "| marshmallow-code/marshmallow | 89 | 3% | 5% | 2.8d | 28.4h (27/40 answered) |"
    )

    assert main(["compare", *RECORDED, "octo/unknown", "--json"]) == EXIT_OK
    document = json.loads(capsys.readouterr().out)
    assert document["tool"] == {"name": "mergeodds", "version": __version__}
    assert [entry["repo"] for entry in document["repos"]] == [RECORDED[0], "octo/unknown"]
    assert document["repos"][0]["counts"]["outside"] == 89
    assert document["repos"][1]["error"] == "not read"


def test_compare_fails_only_when_every_repository_failed(capsys):
    arguments = ["compare", "octo/one", "octo/two", "--offline", "--cache-dir", str(FIXTURE_CACHE)]
    assert main(arguments) == EXIT_ERROR
    out = capsys.readouterr().out
    assert out.splitlines()[2:] == ["octo/one    not read", "octo/two    not read"]


# ---------------------------------------------------------------- usage errors


def test_an_empty_window_is_a_usage_error(capsys):
    code = main(["octo/demo", "--since", "2026-07-15", "--until", "2026-07-01", "--offline"])
    assert code == EXIT_USAGE
    assert capsys.readouterr().err == (
        "mergeodds: The window is empty: --since is not before --until.\n"
    )


def test_a_bad_repository_is_a_usage_error(capsys):
    assert main(["not-a-repository", "--offline"]) == EXIT_USAGE
    assert "is not a repository" in capsys.readouterr().err
    assert main(["compare", "octo/demo", "nope", "--offline"]) == EXIT_USAGE


def test_argparse_errors_exit_with_two(capsys):
    with pytest.raises(SystemExit) as stopped:
        main([])
    assert stopped.value.code == 2
    with pytest.raises(SystemExit) as stopped:
        main(["compare"])
    assert stopped.value.code == 2
    assert "usage: mergeodds compare" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out == f"mergeodds {__version__}\n"


def test_help_mentions_the_token_and_compare(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "GITHUB_TOKEN" in text
    assert "mergeodds compare REPO REPO" in text
    assert "--since WHEN" in text


def test_ctrl_c_stops_quietly(capsys, monkeypatch):
    def interrupted(_args, _now):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_report", interrupted)
    assert main(["octo/demo"]) == 130
    assert "stopped" in capsys.readouterr().err


# ------------------------------------------------------ on the fake network


def small_repo(transport) -> DemoRepo:
    demo = DemoRepo(transport)
    demo.repo()
    demo.pulls(
        [
            api_pull(
                2,
                "regular",
                "CONTRIBUTOR",
                created="2026-05-01T10:00:00Z",
                merged="2026-05-01T22:00:00Z",
            ),
            api_pull(1, "newcomer", "NONE", created="2026-04-01T10:00:00Z"),
        ]
    )
    demo.branch()
    demo.rules([])
    demo.tree(["CONTRIBUTING.md"])
    demo.file("CONTRIBUTING.md", "You must disclose any use of AI tools in the pull request.\n")
    demo.runs("2026-03-03", [])
    demo.timeline(
        2,
        [
            api_comment("maintainer", "2026-05-01T13:00:00Z"),
            api_action("merged", "maintainer", "2026-05-01T22:00:00Z"),
        ],
    )
    demo.timeline(1, [])
    return demo


def test_a_whole_run_through_the_command_line(capsys, fake_network, transport):
    small_repo(transport)
    assert main(["octo/demo", *WINDOW]) == EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith(f"mergeodds {__version__}  octo/demo\n")
    assert "2 listed: 2 from outside contributors, 0 from members, owners and collaborators" in out
    assert "  merged                                1 (50%)               0" in out
    assert "  median time to merge                  12.0h                 –" in out
    assert "  authors with a merged pull request    1 of 2 (50%)          –" in out
    assert "  from pull request timelines           outside (all 2)       inside (not read)" in out
    assert "  median time to first human response   3.0h (n=1)            –" in out
    assert "  AI contribution policy        disclosure required" in out
    assert (
        "CONTRIBUTING.md line 1: You must disclose any use of AI tools in the pull request." in out
    )
    assert (
        f"https://github.com/octo/demo/blob/{'c0ffee' + '0' * 34}/CONTRIBUTING.md?plain=1#L1" in out
    )
    (client,) = fake_network
    assert f"{client.api_requests} API requests and" in out


def test_a_second_run_is_served_from_the_cache(capsys, fake_network, transport):
    small_repo(transport)
    main(["octo/demo", *WINDOW])
    first = capsys.readouterr().out
    asked = len(transport.calls)
    main(["octo/demo", *WINDOW])
    second = capsys.readouterr().out
    assert len(transport.calls) == asked
    assert "0 API requests and 0 file downloads" in second
    assert first.splitlines()[2:20] == second.splitlines()[2:20]


def test_a_missing_repository_exits_with_four(capsys, fake_network):
    assert main(["octo/nothing-here", *WINDOW]) == EXIT_NOT_FOUND
    assert capsys.readouterr().err == (
        "mergeodds: octo/nothing-here was not found. It may be private, renamed or misspelled.\n"
    )


def test_a_used_up_rate_limit_exits_with_three(capsys, fake_network, transport):
    reset = T0 + timedelta(minutes=25)
    DemoRepo(transport).repo(headers=rate_headers(0, reset))
    transport.replies = {
        url: [(403, headers, body) for _status, headers, body in replies]
        for url, replies in transport.replies.items()
    }
    assert main(["octo/demo", *WINDOW]) == EXIT_RATE_LIMIT
    error = capsys.readouterr().err
    assert "GitHub's rate limit is used up until" in error
    assert "octo/demo could not be read" in error
    assert "Set GITHUB_TOKEN to get 5,000 requests an hour instead of 60." in error


def test_a_window_that_cannot_be_listed_exits_with_three(capsys, fake_network, transport):
    demo = DemoRepo(transport)
    demo.repo(headers=rate_headers(12, T0 + timedelta(minutes=25)))
    demo.search_count("2026-03-03", 672)
    assert main(["octo/demo", *WINDOW]) == EXIT_RATE_LIMIT
    error = capsys.readouterr().err
    assert "octo/demo has about 672 pull requests in this window." in error
    assert "takes 7 API requests and 12 are left this hour" in error
    assert "--since 30d" in error


def test_compare_keeps_going_after_a_failure(capsys, fake_network, transport):
    small_repo(transport)
    assert main(["compare", "octo/gone", "octo/demo", *WINDOW, "--sample", "0"]) == EXIT_OK
    captured = capsys.readouterr()
    rows = captured.out.splitlines()
    assert rows[2] == "octo/gone   not found"
    assert rows[3].startswith("octo/demo   2            50%     100%")
    assert "octo/gone was not found" in captured.err


def test_compare_as_json_gives_each_repository_its_own_counters(
    capsys, fake_network, transport, clock
):
    small_repo(transport)
    other = DemoRepo(transport, "acme/other")
    other.repo()
    other.pulls([api_pull(1, created="2026-04-01T10:00:00Z", repo="acme/other")])
    other.timeline(1, [])
    assert main(["octo/demo", *WINDOW]) == EXIT_OK
    capsys.readouterr()
    asked = len(transport.calls)

    clock.advance(hours=2)
    assert main(["compare", "octo/demo", "acme/other", *WINDOW, "--json"]) == EXIT_OK
    first, second = json.loads(capsys.readouterr().out)["repos"]
    # The first repository comes from the cache of the run two hours earlier.
    assert (first["api"]["requests"], first["api"]["file_requests"]) == (0, 0)
    assert first["api"]["served_from_cache"] > 0
    assert first["data_read_at"] == "2026-06-01T12:00:00Z"
    # The second one is read now, and none of the first one's numbers are added to it.
    new = transport.urls[asked:]
    assert all("acme" in url for url in new)
    assert second["api"]["requests"] == sum(1 for url in new if url.startswith(API_URL))
    assert second["api"]["file_requests"] == sum(1 for url in new if url.startswith(RAW_URL))
    assert second["api"]["requests"] > 0 and second["api"]["file_requests"] > 0
    assert second["api"]["served_from_cache"] == 0
    assert second["data_read_at"] == "2026-06-01T14:00:00Z"


def test_a_pull_request_without_a_timeline_is_not_called_a_rate_limit_stop(
    capsys, fake_network, transport
):
    demo = small_repo(transport)
    transport.replies[demo.timeline(1, [])] = []  # GitHub answers 404 for this one
    assert main(["octo/demo", *WINDOW, "--json"]) == EXIT_OK
    report = json.loads(capsys.readouterr().out)
    assert report["sampling"]["outside"] == {
        "inspected": 1,
        "of": 2,
        "cap": 40,
        "no_timeline": 1,
        "cut_timelines": 0,
        "complete": False,
        "stopped_by": "no_timeline",
    }
    assert report["api"]["stopped_by"] is None

    assert main(["octo/demo", *WINDOW]) == EXIT_OK
    text = " ".join(capsys.readouterr().out.split())
    assert "1 of 2 outside pull requests were read." in text
    assert "GitHub returned no timeline for 1 of the pull requests that were chosen." in text
    assert "The rate limit stopped" not in text
    assert "Set GITHUB_TOKEN" not in text


def test_an_answer_after_the_part_that_is_read_is_not_reported_as_silence(
    capsys, fake_network, transport
):
    demo = small_repo(transport)
    demo.repo()
    transport.replies = {url: r for url, r in transport.replies.items() if "/pulls" not in url}
    demo.pulls([api_pull(9, closed="2026-05-20T10:00:00Z")])
    bot = [api_comment("ci[bot]", "2026-05-01T11:00:00Z", account="Bot")] * 550
    answer = api_comment("maintainer", "2026-05-20T09:00:00Z")
    close = api_action("closed", "stale[bot]", "2026-05-20T10:00:00Z", "Bot")
    demo.thread(9, [*bot, answer, close])

    assert main(["octo/demo", *WINDOW]) == EXIT_OK
    lines = [" ".join(line.split()) for line in capsys.readouterr().out.splitlines()]
    assert "from pull request timelines outside (all 1, 1 cut) inside (not read)" in lines
    assert "no human response so far not known –" in lines
    assert "closed with no human comment not known –" in lines
    text = " ".join(lines)
    assert "1 timeline was cut after 500 events, the most that are read." in text
    assert (
        "Closed by a bot not known 1 of the inspected pull requests was closed after the " in text
    )
    assert transport.count("/timeline") == 5

    assert main(["octo/demo", *WINDOW, "--json"]) == EXIT_OK
    report = json.loads(capsys.readouterr().out)
    group = report["groups"]["outside"]
    assert (group["inspected"], group["responded"], group["no_response"]) == (1, 0, 0)
    assert (group["response_unknown"], group["closed_human_comment_unknown"]) == (1, 1)
    assert group["closed_no_human_comment"] == 0
    assert group["share_closed_no_human_comment"] is None
    assert report["sampling"]["outside"] == {
        "inspected": 1,
        "of": 1,
        "cap": 40,
        "no_timeline": 0,
        "cut_timelines": 1,
        "complete": False,
        "stopped_by": "timeline_cap",
    }

    assert main(["compare", "octo/demo", *WINDOW, "--markdown"]) == EXIT_OK
    row = capsys.readouterr().out.splitlines()[2].split(" | ")
    assert (row[5], row[6]) == ("not known", "not known")


def test_an_ai_policy_above_the_size_limit_is_not_reported_as_none_found(
    capsys, fake_network, transport
):
    demo = small_repo(transport)
    demo.repo()
    transport.replies = {u: r for u, r in transport.replies.items() if "/git/trees/" not in u}
    demo.tree(["AI_POLICY.md"], sizes={"AI_POLICY.md": 400_001})
    demo.file("AI_POLICY.md", "Do not use AI tools.")

    assert main(["octo/demo", *WINDOW]) == EXIT_OK
    text = " ".join(capsys.readouterr().out.split())
    assert "AI contribution policy unclear, AI_POLICY.md was not read" in text
    assert "Some of the files were not read (AI_POLICY.md is above 400 KB)." in text
    assert "none found" not in text
    assert transport.count(f"/octo/demo/{demo.sha}/AI_POLICY.md") == 0

    assert main(["octo/demo", *WINDOW, "--json"]) == EXIT_OK
    gate = json.loads(capsys.readouterr().out)["gates"]["ai_policy"]
    assert (gate["status"], gate["evidence"]) == ("unclear", [])
    assert gate["extra"]["files_left_out"] == ["AI_POLICY.md"]
    assert gate["extra"]["reason"] == (
        "AI_POLICY.md may be an AI policy by its name, and it was not read"
    )

    assert main(["compare", "octo/demo", *WINDOW, "--markdown"]) == EXIT_OK
    assert " | unclear | " in capsys.readouterr().out.splitlines()[2]


def test_progress_is_silent_when_stderr_is_not_a_terminal(capsys, fake_network, transport):
    small_repo(transport)
    main(["octo/demo", *WINDOW])
    assert capsys.readouterr().err == ""


# ------------------------------------------------------------------- messages


class _Client:
    def __init__(self, authenticated: bool):
        self.authenticated = authenticated


def test_explain_rate_limit_with_and_without_a_token():
    reset = datetime.now(timezone.utc) + timedelta(minutes=10)
    message, code = explain(RateLimited("core", reset, False), "octo/demo", _Client(False))
    assert code == EXIT_RATE_LIMIT
    assert reset.astimezone().strftime("%H:%M") in message
    assert "GITHUB_TOKEN" in message
    message, _ = explain(RateLimited("core", None, True), "octo/demo", _Client(True))
    assert "until the next hour" in message
    assert "GITHUB_TOKEN" not in message


def test_explain_an_incomplete_listing():
    cause = RateLimited("core", None, False)
    message, code = explain(ListingIncomplete(4, cause), "octo/demo", _Client(False))
    assert code == EXIT_RATE_LIMIT
    assert "after 4 pages of the pull request list of octo/demo" in message
    assert "a second run continues from there" in message


def test_explain_a_listing_that_is_too_large():
    message, code = explain(ListingTooLarge(12345, 124, None), "octo/demo", _Client(False))
    assert code == EXIT_RATE_LIMIT
    assert "about 12,345 pull requests" in message
    assert "124 API requests and an unknown number are left" in message


def test_explain_other_errors():
    client = _Client(False)
    missing = NotFound("x", status=404, url="u")
    assert explain(missing, "octo/demo", client)[1] == EXIT_NOT_FOUND
    offline = OfflineMiss("x", url="https://api.github.com/repos/octo/demo")
    message, code = explain(offline, "octo/demo", client)
    assert code == EXIT_ERROR and "https://api.github.com/repos/octo/demo" in message
    message, code = explain(
        GitHubError("GitHub answered HTTP 502", status=502), "octo/demo", client
    )
    assert (message, code) == ("octo/demo: GitHub answered HTTP 502", EXIT_ERROR)


# ---------------------------------------------------------------- entry points


def test_python_dash_m_runs_the_command_line():
    done = subprocess.run(
        [sys.executable, "-m", "mergeodds", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode, done.stdout) == (0, f"mergeodds {__version__}\n")


def test_a_stream_that_cannot_encode_a_character_gets_a_question_mark():
    done = subprocess.run(
        [sys.executable, "-m", "mergeodds", *RECORDED],
        capture_output=True,
        check=False,
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
    )
    assert done.returncode == 0, done.stderr.decode("ascii", "replace")
    text = done.stdout.decode("ascii")
    assert "  median time to first human response   28.4h (n=27)          ?" in text
    assert "UnicodeEncodeError" not in done.stderr.decode("ascii", "replace")


def test_the_console_script_is_declared():
    scripts = metadata.entry_points(group="console_scripts")
    (script,) = [entry for entry in scripts if entry.name == "mergeodds"]
    assert script.value == "mergeodds.cli:main"
    assert metadata.version("mergeodds") == __version__


# ------------------------------------------- independent review, 2026-12-09


def test_a_span_that_reaches_before_the_year_one_is_a_usage_error(capsys):
    assert main(["octo/demo", "--since", "99999999d", "--offline"]) == EXIT_USAGE
    assert capsys.readouterr().err == "mergeodds: '99999999d' reaches back before the year 1.\n"


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-5", "1e300", "soon"])
def test_a_max_age_that_is_not_a_number_of_hours_is_a_usage_error(capsys, value):
    with pytest.raises(SystemExit) as stopped:
        main(["octo/demo", "--max-age", value, "--offline"])
    assert stopped.value.code == EXIT_USAGE
    assert "argument --max-age" in capsys.readouterr().err


def test_max_age_zero_is_allowed():
    assert cli.parse_hours("0") == 0.0


def test_output_into_a_missing_folder_is_refused_before_any_request(
    capsys, fake_network, transport, tmp_path
):
    target = tmp_path / "missing" / "report.txt"
    assert main(["octo/demo", *WINDOW, "-o", str(target)]) == EXIT_USAGE
    assert capsys.readouterr().err == f"mergeodds: The folder for '{target}' does not exist.\n"
    assert transport.calls == []
    assert main(["compare", "octo/demo", *WINDOW, "-o", str(tmp_path)]) == EXIT_USAGE
    assert "is a folder" in capsys.readouterr().err


def test_a_file_that_cannot_be_written_is_an_error_without_a_traceback(
    capsys, monkeypatch, tmp_path
):
    def refuse(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("builtins.open", refuse)
    assert main([*RECORDED, "-o", str(tmp_path / "report.txt")]) == cli.EXIT_ERROR
    assert capsys.readouterr().err.endswith("Permission denied\n")


def test_a_200_answer_that_is_not_json_ends_the_run_with_a_message(capsys, fake_network, transport):
    transport.add(f"{API_URL}/repos/octo/demo", "<html>maintenance</html>")
    assert main(["octo/demo", *WINDOW]) == cli.EXIT_ERROR
    assert "the body is not JSON" in capsys.readouterr().err


def test_a_list_that_names_a_page_twice_ends_the_run_with_a_message(
    capsys, fake_network, transport
):
    # That page comes from the cache each time, so the run would never end.
    demo = small_repo(transport)
    again = f"{API_URL}/repositories/7/pulls?page=2"
    pull = api_pull(3, "newcomer", "NONE", created="2026-05-02T10:00:00Z")
    first = demo.pulls([pull], headers={"link": f'<{again}>; rel="next"'})
    transport.replies[first] = transport.replies[first][-1:]
    transport.add(again, [pull], headers={"link": f'<{again}>; rel="next"'})
    assert main(["octo/demo", *WINDOW]) == EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("mergeodds: octo/demo: page 2 of the list at ")
    assert captured.err.endswith(f"that was already read: {again}\n")
    assert captured.err.count("\n") == 1
    assert transport.urls.count(again) == 1


def busy_repo(transport) -> None:
    """A made-up repository for which a report reads every kind of answer once."""
    demo = DemoRepo(transport)
    demo.repo()
    demo.pulls(
        [
            api_pull(
                2,
                "regular",
                "CONTRIBUTOR",
                created="2026-05-01T10:00:00Z",
                merged="2026-05-01T22:00:00Z",
            )
        ]
    )
    demo.branch(("DCO",))
    demo.rules([{"type": "required_signatures"}])
    demo.tree(["CONTRIBUTING.md"])
    demo.file("CONTRIBUTING.md", "You must disclose any use of AI tools in the pull request.\n")
    demo.runs("2026-03-03", [held_run(9, f"{2:040x}")])
    demo.checks(f"{2:040x}", [{"name": "DCO"}], [{"context": "license/cla"}])
    demo.timeline(2, [api_action("merged", "maintainer", "2026-05-01T22:00:00Z")])
    demo.search_count("2026-03-03", 1)


@pytest.mark.parametrize("body", [None, 5, "odd", [], ["odd"], [None], {}, {"message": "odd"}])
def test_no_answer_of_another_form_ends_in_a_traceback(capsys, monkeypatch, tmp_path, body):
    # Each address of a report in turn answers with the odd body.
    answers = FakeTransport()
    busy_repo(answers)
    addresses = [url for url in answers.replies if url.startswith(API_URL)]
    assert len(addresses) == 10
    for number, odd in enumerate(addresses):
        network = FakeTransport()
        busy_repo(network)
        network.replies[odd] = []
        network.add(odd, json.dumps(body))
        client = GitHub(cache_dir=tmp_path / str(number), transport=network, now=Clock())
        monkeypatch.setattr(cli, "_client", lambda args, log, made=client: made)
        code = main(["octo/demo", *WINDOW])
        said = capsys.readouterr()
        assert odd in network.urls
        assert (code, bool(said.out)) in ((EXIT_OK, True), (EXIT_ERROR, False))
        assert bool(said.err) is (code == EXIT_ERROR)


def test_a_connection_that_breaks_off_ends_the_run_with_a_message(capsys, fake_network, transport):
    transport.fail(f"{API_URL}/repos/octo/demo", http.client.IncompleteRead(b"x" * 13, 5000))
    assert main(["octo/demo", *WINDOW]) == EXIT_ERROR
    said = capsys.readouterr().err
    assert said.startswith("mergeodds: octo/demo: network error for ")
    assert "IncompleteRead" in said and "Traceback" not in said


def test_compare_takes_one_repository_too(capsys):
    assert main(["compare", *RECORDED]) == EXIT_OK
    assert "marshmallow-code/marshmallow" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["compare", "--help"])
    assert "owner/name, one or more" in capsys.readouterr().out


def test_the_build_asks_for_a_hatchling_that_reads_license_files():
    # hatchling 1.24 and 1.25 stop with "Field `project.license-files` must be a
    # table" on the list form that pyproject.toml uses.
    from pathlib import Path

    text = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires = ["hatchling>=1.27"]' in text
    assert 'license-files = ["LICENSE"]' in text
