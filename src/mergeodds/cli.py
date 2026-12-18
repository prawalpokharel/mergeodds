"""Command line: ``mergeodds owner/repo`` and ``mergeodds compare owner/repo owner/repo``."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .collect import ListingIncomplete, ListingTooLarge, Options, collect
from .github import GitHub, GitHubError, NotFound, OfflineMiss, RateLimited, default_cache_dir
from .report import build_report, render_compare, render_text

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_RATE_LIMIT = 3
EXIT_NOT_FOUND = 4

# Timelines read per run. Without a token GitHub allows 60 requests an hour, so
# the default leaves room for the pull request list and the gate checks.
SAMPLE_WITHOUT_TOKEN = 40
SAMPLE_WITH_TOKEN = 300
INSIDE_SAMPLE_WITH_TOKEN = 100

_REPO = re.compile(
    r"^(?:https?://)?(?:www\.)?(?:github\.com/)?(?P<owner>[A-Za-z0-9][A-Za-z0-9-]*)/"
    r"(?P<name>[A-Za-z0-9._-]+?)(?:\.git)?(?:/.*)?$"
)
_RELATIVE = re.compile(r"^(\d+)\s*([dw])$", re.IGNORECASE)


class UsageError(Exception):
    pass


class OutputError(Exception):
    """The report was made but could not be written to the file named with ``-o``."""


def parse_repo(text: str) -> tuple[str, str]:
    """``owner/name`` or a github.com URL."""
    match = _REPO.match(text.strip())
    # GitHub does not allow a name made of dots, and "foo/.." would be another address.
    if not match or not match.group("name").strip("."):
        raise UsageError(f"'{text}' is not a repository. Write it as owner/name.")
    return match.group("owner"), match.group("name")


def parse_since(text: str, now: datetime) -> datetime:
    """``180d``, ``26w`` or a date such as ``2026-07-15``."""
    relative = _RELATIVE.match(text.strip())
    if relative:
        amount = int(relative.group(1))
        days = amount * (7 if relative.group(2).lower() == "w" else 1)
        try:
            return now - timedelta(days=days)
        except OverflowError as err:
            raise UsageError(f"'{text}' reaches back before the year 1.") from err
    return parse_date(text)


def parse_date(text: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError as err:
        raise UsageError(
            f"'{text}' is not a date. Use a form like 180d, 26w or 2026-07-15."
        ) from err
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def parse_hours(text: str) -> float:
    """``--max-age``: a number of hours, zero or more."""
    try:
        hours = float(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number of hours") from err
    if not math.isfinite(hours) or hours < 0:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number of hours, zero or more")
    try:
        timedelta(hours=hours)
    except OverflowError as err:
        raise argparse.ArgumentTypeError(f"'{text}' hours is too long") from err
    return hours


def check_output(path: str | None) -> None:
    """Refuse ``-o`` into a folder that does not exist before any request is made."""
    if not path:
        return
    target = Path(path)
    if target.is_dir():
        raise UsageError(f"'{path}' is a folder. Give a file name for -o.")
    if not target.parent.is_dir():
        raise UsageError(f"The folder for '{path}' does not exist.")


def parse_sample(text: str | None, default: int | None) -> int | None:
    if text is None:
        return default
    if text.strip().lower() == "all":
        return None
    try:
        value = int(text)
    except ValueError as err:
        raise UsageError(f"'{text}' is not a sample size. Use a number or 'all'.") from err
    if value < 0:
        raise UsageError("A sample size cannot be negative.")
    return value


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--since",
        default="180d",
        metavar="WHEN",
        help="start of the window: 180d, 26w or a date like 2026-07-15 (default: 180d)",
    )
    parser.add_argument("--until", metavar="DATE", help="end of the window (default: now)")
    parser.add_argument(
        "--sample",
        metavar="N",
        help="outside pull requests whose timeline is read: a number or 'all' "
        f"(default: {SAMPLE_WITHOUT_TOKEN} without a token, {SAMPLE_WITH_TOKEN} with one)",
    )
    parser.add_argument(
        "--inside-sample",
        metavar="N",
        help="member pull requests whose timeline is read "
        f"(default: 0 without a token, {INSIDE_SAMPLE_WITH_TOKEN} with one)",
    )
    parser.add_argument(
        "--bot",
        action="append",
        default=[],
        metavar="LOGIN",
        help="treat this account as a bot as well (repeatable)",
    )
    parser.add_argument("--json", action="store_true", help="print JSON instead of the report")
    parser.add_argument("-o", "--output", metavar="FILE", help="write the output to a file")
    parser.add_argument(
        "--cache-dir",
        metavar="DIR",
        help=f"where responses are kept (default: {default_cache_dir()})",
    )
    parser.add_argument(
        "--max-age",
        type=parse_hours,
        default=24.0,
        metavar="HOURS",
        help="reuse cached responses younger than this (default: 24)",
    )
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and fetch again")
    parser.add_argument(
        "--offline", action="store_true", help="use only the cache, never the network"
    )
    parser.add_argument(
        "--wait", action="store_true", help="when the rate limit is reached, sleep until it resets"
    )
    parser.add_argument("--quiet", action="store_true", help="no progress on stderr")


def build_parsers() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    epilog = (
        "Set GITHUB_TOKEN for 5,000 API requests an hour. Without it GitHub allows 60, "
        "which is enough for one small report."
    )
    report = argparse.ArgumentParser(
        prog="mergeodds",
        description="How a GitHub repository treats pull requests from outside contributors, "
        "with the rules a newcomer has to meet. Compare several: mergeodds compare REPO REPO ...",
        epilog=epilog,
    )
    report.add_argument("repo", help="owner/name or a github.com URL")
    report.add_argument("--version", action="version", version=f"mergeodds {__version__}")
    _add_common(report)

    compare = argparse.ArgumentParser(
        prog="mergeodds compare",
        description="One table for several repositories.",
        epilog=epilog,
    )
    compare.add_argument("repos", nargs="+", metavar="repo", help="owner/name, one or more")
    compare.add_argument("--markdown", action="store_true", help="print the table as Markdown")
    _add_common(compare)
    return report, compare


class _Progress:
    def __init__(self, enabled: bool):
        self.enabled = enabled and sys.stderr.isatty()

    def __call__(self, message: str) -> None:
        if self.enabled:
            sys.stderr.write(f"\r\x1b[K{message[:78]}")
            sys.stderr.flush()

    def clear(self) -> None:
        if self.enabled:
            sys.stderr.write("\r\x1b[K")
            sys.stderr.flush()


def _client(args: argparse.Namespace, log) -> GitHub:
    return GitHub(
        token=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"),
        cache_dir=args.cache_dir,
        max_age=timedelta(hours=args.max_age),
        offline=args.offline,
        refresh=args.refresh,
        wait=args.wait,
        log=log,
    )


def _options(args: argparse.Namespace, now: datetime, authenticated: bool) -> Options:
    until = parse_date(args.until) if args.until else now
    since = parse_since(args.since, now)
    if since >= until:
        raise UsageError("The window is empty: --since is not before --until.")
    default_outside = SAMPLE_WITH_TOKEN if authenticated else SAMPLE_WITHOUT_TOKEN
    default_inside = INSIDE_SAMPLE_WITH_TOKEN if authenticated else 0
    return Options(
        since=since,
        until=until,
        sample=parse_sample(args.sample, default_outside),
        inside_sample=parse_sample(args.inside_sample, default_inside),
        extra_bots=tuple(args.bot),
    )


def _clock(stamp: datetime | None) -> str:
    return stamp.astimezone().strftime("%H:%M") if stamp else "the next hour"


def explain(error: Exception, repo: str, gh: GitHub) -> tuple[str, int]:
    """A message for the person at the terminal, and the exit code."""
    token_hint = (
        "" if gh.authenticated else " Set GITHUB_TOKEN to get 5,000 requests an hour instead of 60."
    )
    if isinstance(error, ListingTooLarge):
        left = "an unknown number" if error.remaining is None else str(error.remaining)
        return (
            f"{repo} has about {error.estimated:,} pull requests in this window. Listing them "
            f"takes {error.pages} API requests and {left} are left this hour. Try a shorter "
            f"window such as --since 30d.{token_hint}",
            EXIT_RATE_LIMIT,
        )
    if isinstance(error, ListingIncomplete):
        return (
            f"GitHub's rate limit ran out after {error.pages_read} pages of the pull request "
            f"list of {repo}. It resets at {_clock(error.cause.reset_at)}. The pages read so far "
            f"are cached, so a second run continues from there.{token_hint}",
            EXIT_RATE_LIMIT,
        )
    if isinstance(error, RateLimited):
        return (
            f"GitHub's rate limit is used up until {_clock(error.reset_at)}, so {repo} could "
            f"not be read.{token_hint}",
            EXIT_RATE_LIMIT,
        )
    if isinstance(error, OfflineMiss):
        return (
            f"{repo}: --offline was given and this is not in the cache ({error.url}).",
            EXIT_ERROR,
        )
    if isinstance(error, NotFound):
        return (
            f"{repo} was not found. It may be private, renamed or misspelled.",
            EXIT_NOT_FOUND,
        )
    return (f"{repo}: {error}", EXIT_ERROR)


def _emit(text: str, output: str | None) -> None:
    if output:
        try:
            with open(output, "w", encoding="utf-8") as handle:
                handle.write(text)
        except OSError as err:
            raise OutputError(f"could not write '{output}': {err.strerror or err}") from err
    else:
        sys.stdout.write(text)


def _width() -> int:
    return min(110, max(80, shutil.get_terminal_size((100, 24)).columns))


def run_report(args: argparse.Namespace, now: datetime) -> int:
    check_output(args.output)
    progress = _Progress(not args.quiet)
    gh = _client(args, lambda message: print(message, file=sys.stderr))
    owner, name = parse_repo(args.repo)
    options = _options(args, now, gh.authenticated)
    try:
        data = collect(gh, owner, name, options, now, progress)
    except GitHubError as error:
        progress.clear()
        message, code = explain(error, f"{owner}/{name}", gh)
        print(f"mergeodds: {message}", file=sys.stderr)
        return code
    progress.clear()
    report = build_report(data, gh, now)
    if args.json:
        _emit(json.dumps(report, indent=2, ensure_ascii=False) + "\n", args.output)
    else:
        _emit(render_text(report, _width()), args.output)
    return EXIT_OK


def run_compare(args: argparse.Namespace, now: datetime) -> int:
    check_output(args.output)
    progress = _Progress(not args.quiet)
    gh = _client(args, lambda message: print(message, file=sys.stderr))
    options = _options(args, now, gh.authenticated)
    reports: list[dict[str, Any]] = []
    worst = EXIT_OK
    for text in args.repos:
        owner, name = parse_repo(text)
        # Each report shows its own requests and the age of its own data.
        gh.reset_counters()
        try:
            data = collect(gh, owner, name, options, now, progress)
        except GitHubError as error:
            message, code = explain(error, f"{owner}/{name}", gh)
            progress.clear()
            print(f"mergeodds: {message}", file=sys.stderr)
            short = "rate limit reached" if code == EXIT_RATE_LIMIT else "not read"
            if code == EXIT_NOT_FOUND:
                short = "not found"
            reports.append({"repo": f"{owner}/{name}", "error": short, "message": message})
            worst = max(worst, code)
            continue
        reports.append(build_report(data, gh, now))
    progress.clear()
    if args.json:
        document = {
            "tool": {"name": "mergeodds", "version": __version__},
            "repos": reports,
        }
        _emit(json.dumps(document, indent=2, ensure_ascii=False) + "\n", args.output)
    else:
        _emit(render_compare(reports, markdown=args.markdown), args.output)
    return worst if all(r.get("error") for r in reports) else EXIT_OK


def _never_fail_on_a_character(stream: Any) -> None:
    """Print "?" for a character the terminal or pipe cannot encode, and carry on.

    Reports contain dashes and quoted text from project files. Without this a
    stream with a narrow encoding, such as a redirected Windows console, ends
    the run with an encoding error.
    """
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is None:
        return
    with contextlib.suppress(ValueError, OSError):
        reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _never_fail_on_a_character(sys.stdout)
    _never_fail_on_a_character(sys.stderr)
    report_parser, compare_parser = build_parsers()
    now = datetime.now(timezone.utc)
    try:
        if argv and argv[0] == "compare":
            # Intermixed, so that "compare a/b --since 90d c/d" works too.
            return run_compare(compare_parser.parse_intermixed_args(argv[1:]), now)
        return run_report(report_parser.parse_args(argv), now)
    except UsageError as error:
        print(f"mergeodds: {error}", file=sys.stderr)
        return EXIT_USAGE
    except OutputError as error:
        print(f"mergeodds: {error}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        print("\nmergeodds: stopped", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
