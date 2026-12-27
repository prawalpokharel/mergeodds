"""Gates a newcomer has to pass, each with the evidence it was read from.

Nothing here is inferred from silence. A gate is reported as found only when a
setting, a check, a file or a sentence says so, and that source is quoted and
linked. "Not found" lists what was looked at.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from . import agreements, policy
from .collect import (
    BOT_COMMENT_CHARACTERS,
    KIND_CLA_FILE,
    KIND_DCO_FILE,
    KIND_WORKFLOW,
    RepoData,
    SourceFile,
    classify_path,
)
from .github import parse_time
from .metrics import OUTSIDE, Detail, group_of

FOUND = "found"
NOT_FOUND = "not_found"
NOT_REQUIRED = "stated_not_required"
MENTIONED = "mentioned"
UNKNOWN = "unknown"

_QUOTE_LIMIT = 240


@dataclass
class Evidence:
    where: str
    quote: str
    url: str | None = None
    rule: str | None = None


@dataclass
class Gate:
    key: str
    title: str
    status: str
    summary: str
    evidence: list[Evidence] = field(default_factory=list)
    checked: list[str] = field(default_factory=list)
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def _quote(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _QUOTE_LIMIT else text[: _QUOTE_LIMIT - 1].rstrip() + "…"


_MENTION = re.compile(r"(?<![\w/])@[A-Za-z0-9][A-Za-z0-9-]*(?:\[bot\])?")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")


def _bot_quote(text: str) -> str:
    """A bot comment as evidence: collapsed sections cut, tags removed, mentions masked.

    The evidence is what the bot says, so the person it addresses is left out.
    """
    text = text.split("<details", 1)[0]
    text = _HTML_TAG.sub(" ", text)
    return _quote(_MENTION.sub("@…", text))


def line_url(source: SourceFile, line: int, end_line: int | None = None) -> str:
    """Link to a line of a file. ``plain=1`` makes GitHub show Markdown as source."""
    anchor = f"#L{line}" if not end_line or end_line == line else f"#L{line}-L{end_line}"
    return f"{source.url}?plain=1{anchor}"


def _display_path(source: SourceFile, owner: str) -> str:
    return source.path if source.scope == "repo" else f"{owner}/.github: {source.path}"


def _policy_kinds() -> set[str]:
    return {
        policy.KIND_CONTRIBUTING,
        policy.KIND_AI_POLICY,
        policy.KIND_AGENTS,
        policy.KIND_PR_TEMPLATE,
    }


# ------------------------------------------------------------- who may open


def pr_creation_gate(data: RepoData) -> Gate:
    repo = data.repo
    api_url = f"https://api.github.com/repos/{data.full_name}"
    gate = Gate("pr_creation", "Who can open pull requests", UNKNOWN, "")
    gate.checked = ["repository fields has_pull_requests and pull_request_creation_policy"]
    notes = []
    if repo.get("archived"):
        notes.append("The repository is archived, so it is read-only.")
    if repo.get("has_pull_requests") is False:
        gate.status = "disabled"
        gate.summary = "pull requests are turned off"
        gate.evidence.append(Evidence("repository field", "has_pull_requests: false", api_url))
    elif "pull_request_creation_policy" in repo and repo["pull_request_creation_policy"]:
        value = repo["pull_request_creation_policy"]
        quote = f'pull_request_creation_policy: "{value}"'
        gate.evidence.append(Evidence("repository field", quote, api_url))
        if value == "all":
            gate.status = "open"
            gate.summary = "anyone"
        else:
            gate.status = "restricted"
            gate.summary = f'limited ("{value}")'
            notes.append(_limit_note(data, gate))
    else:
        gate.summary = "the API response does not say"
    gate.note = " ".join(notes) or None
    return gate


def _limit_note(data: RepoData, gate: Gate) -> str:
    """What the listed pull requests show about a limit, since GitHub gives no date for it."""
    outside = [pr for pr in data.pulls if group_of(pr, data.options.extra_bots) == OUTSIDE]
    if not outside:
        return "No outside pull request was opened in the window."
    newest = max(outside, key=lambda pr: pr.created_at)
    day = newest.created_at.strftime("%Y-%m-%d")
    gate.extra["newest_outside_pr"] = {"number": newest.number, "created": day, "url": newest.url}
    return (
        f"GitHub does not say when this limit was set. The newest outside pull request in the "
        f"window is #{newest.number}, opened on {day}, so the outside numbers can come from "
        "before the limit."
    )


def bot_closure_gate(data: RepoData, details: dict[int, Detail]) -> Gate:
    """Outside pull requests that automation closed, with what the bot wrote.

    A repository can leave pull requests open to everyone in its settings and
    still close some of them with a workflow, for example when the author is not
    assigned to an issue. That shows up only in the timelines that were read. A
    long timeline is not read to its end, so its close can be missing.
    """
    gate = Gate("bot_closures", "Closed by a bot", UNKNOWN, "")
    outside = {
        pr.number: pr for pr in data.pulls if group_of(pr, data.options.extra_bots) == OUTSIDE
    }
    inspected = sorted((n for n in details if n in outside), reverse=True)
    gate.checked = [f"close events on {len(inspected)} inspected outside pull requests"]
    if not inspected:
        gate.summary = "not checked (no timeline was read)"
        return gate
    closers = {n: details[n].closed_by_kind for n in inspected if outside[n].state == "closed"}
    closed = [n for n, kind in closers.items() if kind == "bot"]
    unread = sum(1 for kind in closers.values() if kind == "unread")
    known = len(inspected) - unread
    if unread:
        gate.note = (
            f"{unread} of the inspected pull requests {'was' if unread == 1 else 'were'} closed "
            "after the part of the timeline that was read, so who closed "
            f"{'it' if unread == 1 else 'them'} is not known."
        )
    bots: dict[str, int] = {}
    for number in closed:
        name = details[number].closed_by or "unknown"
        bots[name] = bots.get(name, 0) + 1
    gate.extra = {
        "inspected": len(inspected),
        "closed_by_bot": sorted(closed),
        "bots": bots,
        "close_not_read": unread,
    }
    if not known:
        gate.summary = "not known"
        return gate
    not_known = f", {unread} not known" if unread else ""
    if not closed:
        gate.status = "not_observed"
        gate.summary = f"none of the {known} inspected outside PRs{not_known}"
        return gate
    gate.status = "observed"
    gate.summary = f"{len(closed)} of the {known} inspected outside PRs{not_known}"
    quoted: set[str] = set()
    for number in closed:
        detail = details[number]
        said = [e for e in detail.bot_comments if e.get("login") == detail.closed_by]
        said = said or detail.bot_comments
        if said:
            quote = _bot_quote(said[-1].get("body") or "")
            where = f"comment by {said[-1].get('login')} on pull request #{number}"
            url = said[-1].get("url") or outside[number].url
        else:
            quote = "closed without a comment"
            where = f"{detail.closed_by} on pull request #{number}"
            url = outside[number].url
        key = re.sub(r"[#\d]+", "", quote)
        if key in quoted:
            continue
        quoted.add(key)
        gate.evidence.append(Evidence(where, quote, url))
        if len(gate.evidence) >= 3:
            break
    return gate


# ------------------------------------------------------------ sign-off, CLA

_DCO_CHECK = re.compile(r"\bDCO\b|developer certificate|sign-?off|signed-off", re.IGNORECASE)
_CLA_CHECK = re.compile(
    r"\bCLA\b|license/cla|contributor licen[cs]e|easycla|cla-?assistant|cla-?bot|cla-?check"
    r"|cla-signed",
    re.IGNORECASE,
)
# "cla" has to stand alone in the login: "claude[bot]" and "github-classroom[bot]" are not CLA bots.
_CLA_BOT = re.compile(
    r"(?:^|[^a-z])cla(?:[^a-z]|$)|claassistant|clabot|easycla|googlebot|policy-service",
    re.IGNORECASE,
)
_CLA_ACTION = re.compile(
    r"contributor-assistant/github-action|cla-assistant/github-action|cla-assistant", re.IGNORECASE
)
_DCO_ACTION = re.compile(r"\bdco\b|signoff|sign-off", re.IGNORECASE)


def _text_evidence(data: RepoData, term: agreements.Term) -> dict[str, list[Evidence]]:
    """Sentences in the contribution documents about the agreement, by how they read."""
    found: dict[str, list[Evidence]] = {
        reading: []
        for reading in (
            agreements.REQUIRED,
            agreements.IN_USE,
            agreements.DENIED,
            agreements.NAMED,
        )
    }
    for source in data.files:
        if source.kind not in (policy.KIND_CONTRIBUTING, policy.KIND_PR_TEMPLATE):
            continue
        for said in agreements.lines_about(source.text, term, source.kind, (data.owner, data.name)):
            where = f"{_display_path(source, data.owner)} line {said.line}"
            url = line_url(source, said.line, said.end_line)
            found[said.reading].append(Evidence(where, _quote(said.quote), url))
    return found


def _check_evidence(data: RepoData, pattern: re.Pattern[str]) -> list[Evidence]:
    """Required status checks, and checks that ran on one outside pull request."""
    found: list[Evidence] = []
    branch = (data.branch or {}).get("name") or data.repo.get("default_branch") or "default"
    rules_url = f"https://github.com/{data.full_name}/rules"
    contexts = list((data.branch or {}).get("required_contexts") or [])
    for rule in data.rules or []:
        if rule.get("type") == "required_status_checks":
            contexts.extend(rule.get("contexts") or [])
    for context in dict.fromkeys(contexts):
        if pattern.search(context):
            where = f"required status check on branch {branch}"
            found.append(Evidence(where, context, rules_url))
    checks = data.checks or {}
    number = checks.get("number")
    for run in checks.get("check_runs") or []:
        label = f"{run.get('name') or ''} {run.get('app') or ''}"
        if pattern.search(label):
            quote = f"{run.get('name')} ({run.get('conclusion') or 'no conclusion yet'})"
            where = f"check run on pull request #{number}"
            found.append(Evidence(where, quote, run.get("html_url")))
    for status in checks.get("statuses") or []:
        if pattern.search(status.get("context") or ""):
            quote = f"{status.get('context')}: {status.get('description') or status.get('state')}"
            where = f"commit status on pull request #{number}"
            found.append(Evidence(where, _quote(quote), checks.get("url")))
    return found


def _file_evidence(data: RepoData, kind: str, action: re.Pattern[str]) -> list[Evidence]:
    """A DCO or CLA file in the repository, or a workflow that runs such a check."""
    found: list[Evidence] = []
    for source in data.files:
        if source.kind == kind:
            found.append(Evidence("file in the repository", source.path, source.url))
        elif source.kind == KIND_WORKFLOW:
            for number, line in enumerate(policy.numbered_lines(source.text), start=1):
                if action.search(line) and ("uses:" in line or "name:" in line):
                    where = f"{source.path} line {number}"
                    found.append(Evidence(where, _quote(line.strip()), line_url(source, number)))
                    break
    return found


def _bot_comment_evidence(
    details: dict[int, Detail], body: re.Pattern[str], login: re.Pattern[str] | None
) -> list[Evidence]:
    for number in sorted(details, reverse=True):
        for event in details[number].bot_comments:
            text = event.get("body") or ""
            name = event.get("login") or ""
            if body.search(text) or (login is not None and login.search(name) and text):
                where = f"comment by {name} on pull request #{number}"
                return [Evidence(where, _bot_quote(text), event.get("url"))]
    return []


def _checked_sources(data: RepoData, extra: list[str]) -> list[str]:
    checked = list(extra)
    if data.rules is not None or data.branch is not None:
        checked.append("required status checks on the default branch")
    if data.checks:
        checked.append(f"checks and statuses of pull request #{data.checks.get('number')}")
    documents = [
        _display_path(f, data.owner)
        for f in data.files
        if f.kind in (policy.KIND_CONTRIBUTING, policy.KIND_PR_TEMPLATE)
    ]
    checked.extend(documents)
    if data.timelines:
        looked = (
            f"the first {BOT_COMMENT_CHARACTERS} characters of bot comments on "
            f"{len(data.timelines)} inspected pull requests"
        )
        if data.partial:
            looked += f", {len(data.partial)} of them read in part"
        checked.append(looked)
    return checked


_LIST_CUT_BY_GITHUB = (
    "The repository is too large for one file listing, so some files were not seen."
)


def _requirement_gate(
    key: str,
    title: str,
    data: RepoData,
    evidence: list[Evidence],
    text: dict[str, list[Evidence]],
    checked: list[str],
) -> Gate:
    """``evidence`` shows that the agreement is asked for. ``text`` is what the documents say."""
    gate = Gate(key, title, NOT_FOUND, "not found", checked=checked)
    in_use, denied = text[agreements.IN_USE], text[agreements.DENIED]
    if evidence or (in_use and not denied):
        # "We follow the DCO" counts, unless the project also says that a sign-off
        # is not required. A line that says the opposite comes second, so that a
        # reader sees that the documents disagree.
        asked = evidence + in_use
        gate.status = FOUND
        gate.summary = "found"
        gate.evidence = asked[:1] + denied + asked[1:]
    elif denied:
        gate.status = NOT_REQUIRED
        gate.summary = "the project says it is not required"
        gate.evidence = denied + in_use
    elif text[agreements.NAMED]:
        gate.status = MENTIONED
        gate.summary = "mentioned, and the line states no requirement"
        gate.evidence = text[agreements.NAMED]
    sources = ("branch", "branch rules", "check runs", "commit statuses", "file list", "files")
    missing = [f"{name} ({data.unavailable[name]})" for name in sources if name in data.unavailable]
    notes = []
    if missing:
        notes.append(f"Not read: {', '.join(missing)}.")
    if (data.tree or {}).get("truncated"):
        notes.append(_LIST_CUT_BY_GITHUB)
    if notes and gate.status != FOUND:
        gate.note = " ".join(notes)
    return gate


def signoff_gate(data: RepoData, details: dict[int, Detail]) -> Gate:
    evidence: list[Evidence] = []
    if data.repo.get("web_commit_signoff_required"):
        api_url = f"https://api.github.com/repos/{data.full_name}"
        evidence.append(Evidence("repository field", "web_commit_signoff_required: true", api_url))
    evidence += _check_evidence(data, _DCO_CHECK)
    evidence += _file_evidence(data, KIND_DCO_FILE, _DCO_ACTION)
    text = _text_evidence(data, agreements.DCO)
    evidence += text[agreements.REQUIRED]
    evidence += _bot_comment_evidence(details, re.compile(r"Signed-off-by|\bDCO\b"), None)
    checked = _checked_sources(data, ["repository field web_commit_signoff_required"])
    return _requirement_gate("dco", "DCO sign-off", data, evidence, text, checked)


def cla_gate(data: RepoData, details: dict[int, Detail]) -> Gate:
    evidence = _check_evidence(data, _CLA_CHECK)
    evidence += _file_evidence(data, KIND_CLA_FILE, _CLA_ACTION)
    text = _text_evidence(data, agreements.CLA)
    evidence += text[agreements.REQUIRED]
    evidence += _bot_comment_evidence(details, agreements.CLA.name, _CLA_BOT)
    checked = _checked_sources(data, [])
    return _requirement_gate("cla", "CLA", data, evidence, text, checked)


# ------------------------------------------------------------- CI approval


def _held_in_window(run: dict[str, Any], data: RepoData) -> bool:
    """False for a run that was created after the end of the window."""
    created = run.get("created_at")
    try:
        return created is None or parse_time(created) < data.options.until
    except ValueError:
        return True


def _on_own_branch(run: dict[str, Any], data: RepoData) -> bool:
    """True for a run on a branch of the repository itself. Its author is not an outsider."""
    head = run.get("head_repository")
    return bool(head) and head.lower() == data.full_name.lower()


def ci_approval_gate(data: RepoData) -> Gate:
    """Workflow runs on fork pull requests that are held until a maintainer approves them.

    GitHub lists such runs with the conclusion ``action_required``. A run leaves
    that state once it is approved, so the count covers runs that are waiting
    now or were never approved. It is a lower bound on how often approval is
    needed, and zero does not show that approval is off.

    Runs on a branch of the repository itself are left out, because they do not
    come from outside contributors, and so are runs created after the window.
    """
    since = data.options.since.strftime("%Y-%m-%d")
    until = data.options.until.strftime("%Y-%m-%d")
    gate = Gate("ci_approval", "CI approval for outside PRs", UNKNOWN, "")
    gate.checked = [f"workflow runs with status action_required created from {since} to {until}"]
    if data.runs is None:
        reason = data.unavailable.get("workflow runs", "GitHub Actions data is not available")
        gate.summary = f"not checked ({reason})"
        return gate
    listed = [
        run
        for run in data.runs.get("runs") or []
        if "action_required" in (run.get("conclusion"), run.get("status"))
    ]
    in_window = [run for run in listed if _held_in_window(run, data)]
    own = [run for run in in_window if _on_own_branch(run, data)]
    held = [run for run in in_window if not _on_own_branch(run, data)]
    own_note = ""
    if own:
        runs = "1 held run is" if len(own) == 1 else f"{len(own)} held runs are"
        own_note = f" {runs} on a branch of the repository itself and not counted."
    # GitHub's total can be larger than the runs it lists, and it is not limited
    # to forks or to the window. It is shown only when the first page was full.
    total = max(data.runs.get("total_count") or 0, len(listed))
    page_full = len(listed) >= 100
    if not held:
        gate.status = "not_observed"
        gate.summary = "no run is waiting for approval"
        older_note = ""
        if own:
            gate.extra = {"own_branch_runs": len(own)}
        if page_full and total > len(listed):
            gate.summary = (
                f"none of the newest {len(listed)} held runs is on a fork commit in the window"
            )
            older_note = (
                f" GitHub lists {total:,} held runs since {since}. The older ones were not read."
            )
            gate.extra["held_runs"] = total
        gate.note = (
            "This does not show that approval is off. An approved run leaves this state, and "
            "GitHub's default for public repositories is to hold runs from first-time "
            "contributors." + own_note + older_note
        )
        return gate
    commits = {run.get("head_sha") for run in held if run.get("head_sha")}
    outside = [pr for pr in data.pulls if group_of(pr, data.options.extra_bots) == OUTSIDE]
    affected = sorted(pr.number for pr in outside if pr.head_sha in commits)
    gate.status = "observed"
    fork_commits = "1 fork commit" if len(commits) == 1 else f"{len(commits)} fork commits"
    if page_full:
        gate.summary = (
            f"GitHub lists {total:,} workflow runs held for maintainer approval since {since}. "
            f"Of the newest {len(listed)}, {len(held)} are on {fork_commits} in the window"
        )
    else:
        runs = "1 workflow run" if len(held) == 1 else f"{len(held)} workflow runs"
        verb = "was" if len(held) == 1 else "were"
        gate.summary = f"{runs} on {fork_commits} {verb} held for maintainer approval"
    if outside:
        gate.summary += (
            f". Outside PRs with such a run on their latest commit: {len(affected)} of "
            f"{len(outside)}"
        )
    gate.extra = {
        "held_runs": total,  # GitHub's own count since the start of the window
        "held_runs_listed": len(held),
        "own_branch_runs": len(own),
        "commits": len(commits),
        "outside_prs_with_held_run": affected,
    }
    seen: set[str] = set()
    for run in held:
        sha = run.get("head_sha") or ""
        if sha in seen:
            continue
        seen.add(sha)
        day = (run.get("created_at") or "")[:10]
        quote = f'workflow "{run.get("name")}" on commit {sha[:7]}, created {day}'
        gate.evidence.append(Evidence("workflow run awaiting approval", quote, run.get("html_url")))
        if len(gate.evidence) >= 3:
            break
    gate.note = (
        "A run leaves this state when a maintainer approves it, so this counts runs that are "
        "waiting now or were never approved." + own_note
    )
    return gate


# ------------------------------------------------------------ branch rules


def branch_rules_gate(data: RepoData) -> Gate:
    branch = (data.branch or {}).get("name") or data.repo.get("default_branch") or "default"
    gate = Gate("branch_rules", f"Rules on branch {branch}", UNKNOWN, "")
    gate.checked = ["branch rules visible to the public API"]
    if data.rules is None and data.branch is None:
        reason = data.unavailable.get("branch rules") or data.unavailable.get("branch")
        gate.summary = f"not checked ({reason})" if reason else "not available"
        return gate
    approvals = 0
    code_owners = False
    signatures = False
    contexts = list((data.branch or {}).get("required_contexts") or [])
    for rule in data.rules or []:
        if rule.get("type") == "pull_request":
            approvals = max(approvals, rule.get("required_approving_review_count") or 0)
            code_owners = code_owners or bool(rule.get("require_code_owner_review"))
        elif rule.get("type") == "required_status_checks":
            contexts.extend(rule.get("contexts") or [])
        elif rule.get("type") == "required_signatures":
            signatures = True
    contexts = list(dict.fromkeys(contexts))
    parts = []
    if approvals:
        parts.append(f"{approvals} approving review{'s' if approvals != 1 else ''} required")
    if code_owners:
        parts.append("code owner review required")
    if signatures:
        parts.append("signed commits required")
    if contexts:
        parts.append(f"{len(contexts)} required status check{'s' if len(contexts) != 1 else ''}")
    gate.status = FOUND if parts else NOT_FOUND
    gate.summary = "; ".join(parts) if parts else "none visible"
    gate.extra = {
        "required_approving_review_count": approvals,
        "require_code_owner_review": code_owners,
        "required_signatures": signatures,
        "required_status_checks": contexts,
    }
    if parts:
        url = f"https://github.com/{data.full_name}/rules"
        gate.evidence.append(Evidence("branch rules", gate.summary, url))
    return gate


# --------------------------------------------------------------- AI policy


def ai_policy_gate(data: RepoData) -> Gate:
    sources = [f for f in data.files if f.kind in _policy_kinds()]
    by_name = {_display_path(f, data.owner): f for f in sources}
    files = [(name, f.text, f.kind) for name, f in by_name.items()]
    result = policy.classify(files, names=(data.owner, data.name))
    verdict, label, reason = result.verdict, result.label, result.reason
    unread = _unread_ai_policy(data)
    if unread and verdict in (policy.NONE_FOUND, policy.ALLOWED):
        # Both say that no rule or condition is there, and this file may hold one.
        verdict, label = policy.UNCLEAR, f"unclear, {unread} was not read"
        reason = f"{unread} may be an AI policy by its name, and it was not read"
    gate = Gate("ai_policy", "AI contribution policy", verdict, label)
    gate.checked = list(by_name)
    gate.extra = {"reason": reason, "matches": len(result.matches)}
    for match in result.matches:
        source = by_name[match.path]
        gate.evidence.append(
            Evidence(
                f"{match.path} line {match.line}",
                match.quote,
                line_url(source, match.line, match.end_line),
                match.rule,
            )
        )
    notes = []
    if not sources and not data.left_out:
        notes.append(
            "No CONTRIBUTING file, AI policy file, agent instructions or pull request template "
            "was found to read."
        )
    if "file list" in data.unavailable:
        notes.append(f"The file list could not be read ({data.unavailable['file list']}).")
    if "files" in data.unavailable:
        notes.append(f"Some of the files were not read ({data.unavailable['files']}).")
    if data.left_out:
        gate.extra["files_left_out"] = list(data.left_out)
    if (data.tree or {}).get("truncated"):
        notes.append(_LIST_CUT_BY_GITHUB)
    if verdict == policy.NONE_FOUND and sources:
        notes.append("A policy on a website, a wiki or in another repository is not read.")
    if verdict in (policy.NONE_FOUND, policy.UNCLEAR):
        links = _unread_policy_links(data, sources)
        if links:
            gate.extra["linked_not_read"] = links
            named = ", ".join(links[:_MAX_LINKS])
            if len(links) > _MAX_LINKS:
                named += f" and {len(links) - _MAX_LINKS} more"
            notes.append(f"Linked from these files and not read: {named}.")
    gate.note = " ".join(notes) or None
    return gate


def _unread_ai_policy(data: RepoData) -> str | None:
    """A file of the repository that is an AI policy by its name and was not read."""
    read = {f.path for f in data.files if f.scope == "repo"}
    listed = [c["path"] for c in (data.tree or {}).get("candidates") or []]
    policies = [path for path in listed if classify_path(path) == policy.KIND_AI_POLICY]
    return next((path for path in policies if path not in read), None)


_LINK = re.compile(r"https?://[^\s<>()\[\]\"'`]+", re.IGNORECASE)
_POLICY_PATH = re.compile(r"contribut|polic|guideline|(?<![a-z])(?:ai|llm)(?![a-z])", re.IGNORECASE)
# Pages that explain contributing in general and hold no rule of this project.
_GENERAL_HOSTS = (
    "docs.github.com",
    "help.github.com",
    "opensource.guide",
    "opensource.org",
    "contributor-covenant.org",
    "www.contributor-covenant.org",
    "choosealicense.com",
    "developercertificate.org",
)
# Links that the note names. The JSON output has all of them.
_MAX_LINKS = 3


def _unread_policy_links(data: RepoData, sources: list[SourceFile]) -> list[str]:
    """Links in the files read that point to a contributing or policy page elsewhere.

    The page is not fetched. It is named so that "none found" does not hide a
    policy that lives on the project's website.
    """
    own = f"github.com/{data.full_name}/".lower()
    links: list[str] = []
    for source in sources:
        for match in _LINK.finditer(source.text):
            url = match.group(0).rstrip(".,;:!?*_")
            host, _, path = url.split("://", 1)[1].partition("/")
            if host.lower() in _GENERAL_HOSTS or (f"{host}/{path}/").lower().startswith(own):
                continue
            if _POLICY_PATH.search(path) and url not in links:
                links.append(url)
    return links


def evaluate(data: RepoData, details: dict[int, Detail]) -> dict[str, Gate]:
    """All gates, in the order the report prints them."""
    gates = [
        pr_creation_gate(data),
        bot_closure_gate(data, details),
        ci_approval_gate(data),
        signoff_gate(data, details),
        cla_gate(data, details),
        branch_rules_gate(data),
        ai_policy_gate(data),
    ]
    return {gate.key: gate for gate in gates}
