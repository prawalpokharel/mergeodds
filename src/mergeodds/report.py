"""Turn collected data into a report: a JSON document and a terminal rendering of it."""

from __future__ import annotations

import textwrap
from datetime import datetime, timedelta
from typing import Any

from . import __version__, policy
from .collect import TIMELINE_EVENTS, RepoData, describe_window
from .gates import FOUND, MENTIONED, NOT_FOUND, NOT_REQUIRED, evaluate
from .github import GitHub, format_time, parse_time
from .metrics import (
    BOT,
    INSIDE,
    OTHER,
    OUTSIDE,
    Detail,
    detail_from_timeline,
    group_of,
    group_stats,
)

GROUP_LABELS = {OUTSIDE: "outside", INSIDE: "inside"}
# Quoted sources shown per gate in the terminal. The JSON output has all of them.
TEXT_EVIDENCE = 3


def build_report(data: RepoData, gh: GitHub, now: datetime) -> dict[str, Any]:
    """The whole report as plain data. The terminal view is rendered from this."""
    options = data.options
    groups: dict[str, list] = {OUTSIDE: [], INSIDE: [], BOT: [], OTHER: []}
    for pr in data.pulls:
        groups[group_of(pr, options.extra_bots)].append(pr)
    by_number = {pr.number: pr for pr in data.pulls}
    details: dict[int, Detail] = {
        number: detail_from_timeline(
            by_number[number], events, options.extra_bots, partial=number in data.partial
        )
        for number, events in data.timelines.items()
        if number in by_number
    }
    stats = {name: group_stats(name, groups[name], details) for name in (OUTSIDE, INSIDE)}
    caps = {OUTSIDE: options.sample, INSIDE: options.inside_sample}
    sampling = {}
    for name in (OUTSIDE, INSIDE):
        total = len(groups[name])
        inspected = stats[name].inspected
        cap = caps[name]
        target = total if cap is None else min(total, max(0, cap))
        # Chosen pull requests for which GitHub has no timeline. They were tried.
        missing = sum(1 for pr in groups[name] if pr.number in data.no_timeline)
        # Read up to the limit of events, and the thread goes on without a person's comment so far.
        cut = sum(1 for pr in groups[name] if pr.number in details and details[pr.number].cut)
        if inspected >= total:
            reason = "timeline_cap" if cut else None
        elif inspected + missing < target:
            reason = data.stopped_by or "incomplete"
        elif cap == 0:
            reason = "not_requested"
        elif target < total:
            reason = "sample_cap"
        else:
            reason = "no_timeline"
        sampling[name] = {
            "inspected": inspected,
            "of": total,
            "cap": cap,
            "no_timeline": missing,
            "cut_timelines": cut,
            "complete": inspected >= total and not cut,
            "stopped_by": reason,
        }
    gates = evaluate(data, details)
    reset = gh.reset_at()
    return {
        "tool": {"name": "mergeodds", "version": __version__},
        "repo": data.full_name,
        "url": data.repo.get("html_url") or f"https://github.com/{data.full_name}",
        "generated_at": format_time(now),
        "data_read_at": format_time(gh.oldest_data) if gh.oldest_data else None,
        "data_read_until": format_time(gh.newest_data) if gh.newest_data else None,
        "window": describe_window(options),
        "counts": {
            "listed": len(data.pulls),
            "outside": len(groups[OUTSIDE]),
            "inside": len(groups[INSIDE]),
            "bots_excluded": len(groups[BOT]),
            "other_excluded": len(groups[OTHER]),
        },
        "groups": {name: stats[name].to_json() for name in (OUTSIDE, INSIDE)},
        "sampling": sampling,
        "gates": {key: gate.to_json() for key, gate in gates.items()},
        "api": {
            "authenticated": gh.authenticated,
            "requests": gh.api_requests,
            "file_requests": gh.network_requests - gh.api_requests,
            "served_from_cache": gh.cache_hits,
            "served_stale": gh.stale_served,
            "rate_limit_remaining": gh.remaining(),
            "rate_limit_resets_at": format_time(reset) if reset else None,
            "stopped_by": data.stopped_by,
        },
        "unavailable": dict(data.unavailable),
    }


# ----------------------------------------------------------------- formatting


def fmt_hours(hours: float | None) -> str:
    if hours is None:
        return "–"
    if hours < 1:
        return f"{max(1, round(hours * 60))}m"
    if hours < 48:
        return f"{hours:.1f}h"
    return f"{hours / 24:.1f}d"


def fmt_share(value: float | None) -> str:
    return "–" if value is None else f"{round(value * 100)}%"


def _count_share(count: int, share: float | None) -> str:
    return f"{count:,}" if share is None else f"{count:,} ({fmt_share(share)})"


def _of_known(count: int, inspected: int, unknown: int, share: str = "") -> str:
    """``2 of 40``, and with a timeline that was cut ``2 of 39, 1 not known``."""
    if not inspected:
        return "–"
    if not unknown:
        return f"{count} of {inspected}{share}"
    if unknown == inspected:
        return "not known"
    return f"{count} of {inspected - unknown}{share}, {unknown} not known"


def _count(number: int, noun: str) -> str:
    """``1 request``, ``2 requests``, ``1,200 requests``."""
    return f"{number:,} {noun}" if number == 1 else f"{number:,} {noun}s"


def _day(stamp: str | None) -> str:
    return (stamp or "")[:10]


_CLOSER_WORDS = {
    "author": "by the author",
    "bot": "by a bot",
    "other": "by someone else",
    "unknown": "closer unknown",
}


def _wrap(text: str, indent: str, width: int) -> list[str]:
    return textwrap.wrap(
        text,
        width=max(40, width),
        initial_indent=indent,
        subsequent_indent=indent,
        break_long_words=False,
        break_on_hyphens=False,
    ) or [indent]


def _inspected_header(name: str, sampling: dict[str, Any]) -> str:
    info = sampling[name]
    if info["inspected"] == 0:
        return f"{GROUP_LABELS[name]} (not read)"
    read = f"{info['inspected']:,} of {info['of']:,}"
    if info["inspected"] >= info["of"]:
        read = f"all {info['of']:,}"
    if info["cut_timelines"]:
        read += f", {info['cut_timelines']:,} cut"
    return f"{GROUP_LABELS[name]} ({read})"


def _data_dates(report: dict[str, Any]) -> str:
    """When the answers in use were read. A report from the cache can mix old and new ones."""
    first, last = report["data_read_at"], report.get("data_read_until") or report["data_read_at"]
    start, end = (f"{when[:10]} {when[11:16]}" for when in (first, last))
    if parse_time(last) - parse_time(first) <= timedelta(hours=1):
        return f"GitHub data as of {start} UTC."
    return f"GitHub data read between {start} and {end} UTC."


def render_text(report: dict[str, Any], width: int = 100) -> str:
    """The terminal report."""
    out: list[str] = []
    window = report["window"]
    counts = report["counts"]
    outside = report["groups"][OUTSIDE]
    inside = report["groups"][INSIDE]
    sampling = report["sampling"]

    out.append(f"mergeodds {report['tool']['version']}  {report['repo']}")
    line = (
        f"Pull requests opened {_day(window['since'])} to {_day(window['until'])} "
        f"({window['days']:g} days)."
    )
    if report.get("data_read_at"):
        line += f" {_data_dates(report)}"
    out.extend(_wrap(line, "", width))
    listed = (
        f"{counts['listed']:,} listed: {counts['outside']:,} from outside contributors, "
        f"{counts['inside']:,} from members, owners and collaborators, "
        f"{counts['bots_excluded']:,} from bots (left out)"
    )
    if counts["other_excluded"]:
        listed += f", {counts['other_excluded']:,} with another association (left out)"
    out.extend(_wrap(listed + ".", "", width))
    out.append("")

    def response(stats: dict[str, Any]) -> str:
        if not stats["inspected"]:
            return "–"
        return f"{fmt_hours(stats['median_hours_to_first_response'])} (n={stats['responded']})"

    def unanswered(stats: dict[str, Any]) -> str:
        return _of_known(stats["no_response"], stats["inspected"], stats["response_unknown"])

    def silent(stats: dict[str, Any]) -> str:
        return _of_known(
            stats["closed_no_human_comment"],
            stats["inspected"],
            stats["closed_human_comment_unknown"],
            f" ({fmt_share(stats['share_closed_no_human_comment'])})",
        )

    def authors_merged(stats: dict[str, Any]) -> str:
        if not stats["authors"]:
            return "–"
        share = fmt_share(stats["share_authors_merged"])
        return f"{stats['authors_merged']:,} of {stats['authors']:,} ({share})"

    def both(make: Any) -> tuple[str, str]:
        return make(outside), make(inside)

    list_rows = [
        ("", "outside", "inside"),
        ("pull requests", *both(lambda g: f"{g['prs']:,}")),
        ("distinct authors", *both(lambda g: f"{g['authors']:,}")),
        ("merged", *both(lambda g: _count_share(g["merged"], g["merge_rate"]))),
        (
            "closed without merge",
            *both(lambda g: _count_share(g["closed_unmerged"], g["share_closed_unmerged"])),
        ),
        ("still open", *both(lambda g: _count_share(g["open"], g["share_open"]))),
        ("merged, of those decided", *both(lambda g: fmt_share(g["merge_rate_decided"]))),
        ("median time to merge", *both(lambda g: fmt_hours(g["median_hours_to_merge"]))),
        ("authors with a merged pull request", *both(authors_merged)),
    ]
    timeline_rows = [
        (
            "from pull request timelines",
            _inspected_header(OUTSIDE, sampling),
            _inspected_header(INSIDE, sampling),
        ),
        ("median time to first human response", *both(response)),
        ("no human response so far", *both(unanswered)),
        ("closed with no human comment", *both(silent)),
    ]
    label_width = 38
    column = max(22, 2 + max(len(left) for _label, left, _right in list_rows + timeline_rows))

    def emit(rows: list[tuple[str, str, str]]) -> None:
        for label, left, right in rows:
            out.append(f"  {label:<{label_width}}{left:<{column}}{right}".rstrip())

    emit(list_rows)
    out.append("")
    emit(timeline_rows)
    closers = outside["closed_no_human_comment_by"]
    if closers:
        parts = ", ".join(f"{n} {_CLOSER_WORDS.get(kind, kind)}" for kind, n in closers.items())
        lead = f"  {'  of these, closed':<{label_width}}"
        pieces = textwrap.wrap(parts, width=max(24, width - len(lead)))
        out.append(lead + pieces[0])
        out.extend(" " * len(lead) + more for more in pieces[1:])
    for note in _sampling_notes(report):
        out.extend(_wrap(note, "  ", width - 2))
    out.append("")

    out.append("Gates")
    for gate in report["gates"].values():
        summary = textwrap.wrap(gate["summary"], width=max(30, width - 32)) or [""]
        out.append(f"  {gate['title']:<30}{summary[0]}")
        out.extend(f"  {'':<30}{more}" for more in summary[1:])
        for item in gate["evidence"][:TEXT_EVIDENCE]:
            out.extend(_wrap(f"{item['where']}: {item['quote']}", "      ", width - 6))
            if item.get("url"):
                out.append(f"      {item['url']}")
        hidden = len(gate["evidence"]) - TEXT_EVIDENCE
        if hidden > 0:
            out.append(
                f"      and {hidden} more matched line{'s' if hidden != 1 else ''} in --json"
            )
        if gate["key"] == "ai_policy" and gate["checked"]:
            out.extend(_wrap("read: " + ", ".join(gate["checked"]), "      ", width - 6))
        if gate.get("note"):
            out.extend(_wrap(gate["note"], "      ", width - 6))
    out.append("")
    out.extend(_footer(report, width))
    return "\n".join(out) + "\n"


def _sampling_notes(report: dict[str, Any]) -> list[str]:
    notes = []
    info = report["sampling"][OUTSIDE]
    api = report["api"]
    if info["of"] and not info["complete"]:
        if info["stopped_by"] == "rate_limit":
            notes.append(
                f"The rate limit stopped the reading after {info['inspected']} of {info['of']} "
                "outside pull requests. Run again after the reset to continue. What was read "
                "is cached."
            )
        elif info["stopped_by"] == "offline":
            notes.append(
                f"The reading stopped after {info['inspected']} of {info['of']} outside pull "
                "requests, at the first one that is not in the cache (--offline)."
            )
        elif info["stopped_by"] == "sample_cap":
            notes.append(
                f"{info['inspected']} of {info['of']} outside pull requests were read, in a fixed "
                "random order (--sample). The timeline numbers describe that sample."
            )
        elif info["stopped_by"] == "not_requested":
            notes.append("Timelines were not read (--sample 0).")
        elif info["stopped_by"] != "timeline_cap":
            notes.append(f"{info['inspected']} of {info['of']} outside pull requests were read.")
        if info.get("no_timeline"):
            notes.append(
                f"GitHub returned no timeline for {info['no_timeline']} of the pull requests "
                "that were chosen."
            )
        if not api["authenticated"] and info["stopped_by"] in ("rate_limit", "sample_cap"):
            notes.append("Set GITHUB_TOKEN to read all of them.")
    cut = sum(report["sampling"][name]["cut_timelines"] for name in (OUTSIDE, INSIDE))
    if cut:
        notes.append(
            f"{_count(cut, 'timeline')} {'was' if cut == 1 else 'were'} cut after "
            f"{TIMELINE_EVENTS} events, the most that are read. No person had commented up to "
            "there, so whether somebody did later is not known."
        )
    return notes


def _footer(report: dict[str, Any], width: int) -> list[str]:
    api = report["api"]
    parts = [
        f"{_count(api['requests'], 'API request')} and "
        f"{_count(api['file_requests'], 'file download')}, "
        f"{_count(api['served_from_cache'], 'answer')} from the cache"
    ]
    if api["rate_limit_remaining"] is not None:
        left = f"{_count(api['rate_limit_remaining'], 'request')} left"
        if api.get("rate_limit_resets_at"):
            left += f" until {api['rate_limit_resets_at'][11:16]} UTC"
        parts.append(left)
    parts.append("with a token" if api["authenticated"] else "no token")
    lines = _wrap(", ".join(parts) + ".", "", width)
    if api.get("served_stale"):
        lines.extend(
            _wrap(
                f"{_count(api['served_stale'], 'answer')} came from an expired cache entry "
                "because the rate limit was reached.",
                "",
                width,
            )
        )
    lines.extend(
        _wrap(
            "These numbers describe the past and say nothing certain about your pull request. "
            "Small counts move a lot. Read the linked sources before you rely on a gate.",
            "",
            width,
        )
    )
    return lines


# -------------------------------------------------------------------- compare

_GATE_WORDS = {
    FOUND: "yes",
    NOT_FOUND: "not found",
    NOT_REQUIRED: "says no",
    MENTIONED: "mentioned",
}
_CI_WORDS = {"observed": "held runs seen", "not_observed": "none seen", "unknown": "not checked"}
_OPEN_WORDS = {"open": "anyone", "restricted": "limited", "disabled": "PRs off", "unknown": "?"}

COMPARE_COLUMNS = (
    "repository",
    "outside PRs",
    "merged",
    "of decided",
    "to merge",
    "first response",
    "closed, no comment",
    "open",
    "AI policy",
    "DCO",
    "CLA",
    "CI approval",
    "who can open",
)


def compare_row(report: dict[str, Any]) -> list[str]:
    """One table row. Timeline cells carry the sample size they come from.

    The first-response median covers only the pull requests that were answered,
    so the cell also says how many of those read that is: a project that leaves
    many unanswered would look quick by the median alone.
    """
    if report.get("error"):
        return [report["repo"], report["error"]] + [""] * (len(COMPARE_COLUMNS) - 2)
    stats = report["groups"][OUTSIDE]
    gates = report["gates"]
    inspected = stats["inspected"]

    def timeline_cell(value: str, unknown: int, count: str) -> str:
        """``count`` has a {} for the number of pull requests where the answer is known."""
        if not inspected:
            return "–"
        if unknown == inspected:
            return "not known"
        cut = f", {unknown} not known" if unknown else ""
        return f"{value} ({count.format(inspected - unknown)}{cut})"

    first = timeline_cell(
        fmt_hours(stats["median_hours_to_first_response"]),
        stats["response_unknown"],
        f"{stats['responded']}/{{}} answered",
    )
    silent = timeline_cell(
        fmt_share(stats["share_closed_no_human_comment"]),
        stats["closed_human_comment_unknown"],
        "n={}",
    )
    verdict = gates["ai_policy"]["status"]
    return [
        report["repo"],
        f"{stats['prs']:,}",
        fmt_share(stats["merge_rate"]),
        fmt_share(stats["merge_rate_decided"]),
        fmt_hours(stats["median_hours_to_merge"]),
        first,
        silent,
        fmt_share(stats["share_open"]),
        policy.LABELS.get(verdict, verdict).split(",")[0],
        _GATE_WORDS.get(gates["dco"]["status"], gates["dco"]["status"]),
        _GATE_WORDS.get(gates["cla"]["status"], gates["cla"]["status"]),
        _CI_WORDS.get(gates["ci_approval"]["status"], gates["ci_approval"]["status"]),
        _OPEN_WORDS.get(gates["pr_creation"]["status"], gates["pr_creation"]["status"]),
    ]


def render_compare(reports: list[dict[str, Any]], markdown: bool = False) -> str:
    """One table for several repositories, as aligned text or as a Markdown table."""
    rows = [compare_row(report) for report in reports]
    header = list(COMPARE_COLUMNS)
    if markdown:
        lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
        lines += ["| " + " | ".join(cell or " " for cell in row) + " |" for row in rows]
        return "\n".join(lines) + "\n"
    widths = [max(len(header[i]), *(len(row[i]) for row in rows)) for i in range(len(header))]
    lines = ["  ".join(header[i].ljust(widths[i]) for i in range(len(header))).rstrip()]
    lines.append("  ".join("-" * widths[i] for i in range(len(header))))
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(header))).rstrip())
    window = next((r["window"] for r in reports if r.get("window")), None)
    if window:
        lines.append("")
        lines.append(
            f"Pull requests opened {_day(window['since'])} to {_day(window['until'])}, bots left "
            "out. n is the number of pull requests a timeline cell is based on. The first-response "
            "median covers the answered ones."
        )
        if any(r["sampling"][OUTSIDE]["cut_timelines"] for r in reports if r.get("sampling")):
            lines.append(
                f"Not known: the timeline was cut after {TIMELINE_EVENTS} events, the most that "
                "are read, before a person had commented."
            )
    return "\n".join(lines) + "\n"
