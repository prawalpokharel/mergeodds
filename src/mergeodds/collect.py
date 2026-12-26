"""Fetch what a report needs from GitHub and keep only the fields that are used."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import quote

from . import policy
from .github import (
    LONG_MAX_AGE,
    GitHub,
    GitHubError,
    NotFound,
    OfflineMiss,
    RateLimited,
    UnexpectedAnswer,
    format_time,
    parse_time,
)
from .metrics import (
    INSIDE,
    OUTSIDE,
    PullRequest,
    detail_from_timeline,
    group_of,
    is_bot,
    sample_order,
)

Progress = Callable[[str], None]

# ----------------------------------------------------------------- one answer


class _Object:
    """One JSON object of an answer, read field by field.

    A value of another type than GitHub documents raises UnexpectedAnswer:
    reading on with it would end in a traceback, or in a number that is wrong and
    does not look wrong. A missing field and null both read as None, unless the
    field is ``needed``.
    """

    def __init__(self, data: Any, name: str):
        if not isinstance(data, dict):
            raise UnexpectedAnswer(f"{name} is not a JSON object")
        self._data = data
        self._name = name

    def has(self, key: str) -> bool:
        return key in self._data

    def read(self, key: str, kind: type, needed: bool = False) -> Any:
        value = self._data.get(key)
        if value is None:
            if needed:
                raise UnexpectedAnswer(f"{self._name} has no '{key}'")
            return None
        # Not isinstance(): for that, the JSON value true is a number as well.
        if type(value) is not kind:
            raise UnexpectedAnswer(f"'{key}' of {self._name} has an unexpected type")
        return value

    def text(self, key: str, needed: bool = False) -> str | None:
        return self.read(key, str, needed)

    def number(self, key: str, needed: bool = False) -> int | None:
        return self.read(key, int, needed)

    def flag(self, key: str) -> bool:
        return bool(self.read(key, bool))

    def time(self, key: str, needed: bool = False) -> str | None:
        value = self.text(key, needed)
        if value is not None:
            try:
                complete = parse_time(value).tzinfo is not None
            except ValueError:
                complete = False
            if not complete:
                raise UnexpectedAnswer(f"'{key}' of {self._name} is not a time")
        return value

    def part(self, key: str) -> _Object:
        """The object in a field. An empty one when the field is missing."""
        return _Object(self.read(key, dict) or {}, f"'{key}' of {self._name}")

    def parts(self, key: str, item: str, needed: bool = False) -> list[_Object]:
        """The list of objects in a field, each called ``item`` in a message."""
        return _objects(self.read(key, list, needed) or [], f"'{key}' of {self._name}", item)

    def texts(self, key: str) -> list[str]:
        values = self.read(key, list) or []
        if not all(type(value) is str for value in values):
            raise UnexpectedAnswer(f"'{key}' of {self._name} has an unexpected type")
        return list(values)


def _objects(data: Any, name: str, item: str) -> list[_Object]:
    if not isinstance(data, list):
        raise UnexpectedAnswer(f"{name} is not a JSON list")
    return [_Object(entry, item) for entry in data]


# ------------------------------------------------------------------ slimmers
# Each function reduces one API response to the fields the report reads. The
# reduced form is what the cache stores, and what the test fixtures contain.

_REPO_FIELDS: dict[str, type] = {
    "full_name": str,
    "html_url": str,
    "description": str,
    "default_branch": str,
    "archived": bool,
    "disabled": bool,
    "fork": bool,
    "private": bool,
    "visibility": str,
    "has_issues": bool,
    "has_pull_requests": bool,
    "pull_request_creation_policy": str,
    "web_commit_signoff_required": bool,
    "stargazers_count": int,
    "pushed_at": str,
    "created_at": str,
}


def slim_repo(data: Any) -> dict[str, Any]:
    repo = _Object(data, "the repository")
    if repo.text("full_name", needed=True).count("/") != 1:
        raise UnexpectedAnswer("'full_name' of the repository is not of the form owner/name")
    slim = {key: repo.read(key, kind) for key, kind in _REPO_FIELDS.items() if repo.has(key)}
    slim["owner"] = _person(repo.part("owner"))
    return slim


def _person(account: _Object) -> dict[str, Any]:
    return {"login": account.text("login"), "type": account.text("type")}


def slim_pull(data: Any) -> dict[str, Any]:
    return _slim_pull(_Object(data, "a pull request"))


def _slim_pull(pull: _Object) -> dict[str, Any]:
    head = pull.part("head")
    return {
        "number": pull.number("number", needed=True),
        "title": (pull.text("title") or "")[:160],
        "html_url": pull.text("html_url"),
        "state": pull.text("state"),
        "draft": pull.flag("draft"),
        "created_at": pull.time("created_at", needed=True),
        "closed_at": pull.time("closed_at"),
        "merged_at": pull.time("merged_at"),
        "user": _person(pull.part("user")),
        "author_association": pull.text("author_association"),
        "head": {"sha": head.text("sha"), "repo": head.part("repo").text("full_name")},
        "base": {"ref": pull.part("base").text("ref")},
    }


def slim_pulls(data: Any) -> list[dict[str, Any]]:
    return [_slim_pull(item) for item in _objects(data, "the pull request list", "a pull request")]


_TIMELINE_EVENTS = {
    "commented",
    "reviewed",
    "line-commented",
    "commit-commented",
    "closed",
    "merged",
    "reopened",
}


# How much of a bot's comment is kept. No text of a person's comment is.
BOT_COMMENT_CHARACTERS = 300


def slim_timeline(data: Any) -> list[dict[str, Any]]:
    """Keep comments, reviews and close, merge and reopen events.

    Commit events are dropped, and with them the names and email addresses they
    carry. Comment text is kept only for bot accounts, where it can be evidence
    of a CLA check, and only its first BOT_COMMENT_CHARACTERS characters.
    """
    events = []
    for item in _objects(data, "the timeline", "a timeline event"):
        kind = item.text("event")
        if kind not in _TIMELINE_EVENTS:
            continue
        who = item.part("user") if item.read("user", dict) else item.part("actor")
        when = item.time("submitted_at") or item.time("created_at")
        person = _person(who)
        # Comments on a line come as a list. The first one says who and when.
        if person["login"] is None and (comments := item.parts("comments", "a comment")):
            person = _person(comments[0].part("user"))
            when = when or comments[0].time("created_at")
        event: dict[str, Any] = {
            "event": kind,
            "at": when,
            "login": person["login"],
            "type": person["type"],
        }
        if association := item.text("author_association"):
            event["association"] = association
        if kind == "reviewed":
            event["state"] = (item.text("state") or "").lower()
        if kind == "closed" and (reason := item.text("state_reason")):
            event["state_reason"] = reason
        if url := item.text("html_url"):
            event["url"] = url
        if (body := item.text("body")) and is_bot(person["login"], person["type"]):
            event["body"] = " ".join(body.split())[:BOT_COMMENT_CHARACTERS]
        events.append(event)
    return events


def slim_branch(data: Any) -> dict[str, Any]:
    branch = _Object(data, "the branch")
    checks = branch.part("protection").part("required_status_checks")
    return {
        "name": branch.text("name"),
        "sha": branch.part("commit").text("sha", needed=True),
        "protected": branch.flag("protected"),
        "required_contexts": checks.texts("contexts"),
    }


_RULE_TYPES = {"pull_request", "required_status_checks", "required_signatures"}


def slim_rules(data: Any) -> list[dict[str, Any]]:
    rules = []
    for item in _objects(data, "the list of branch rules", "a branch rule"):
        kind = item.text("type", needed=True)
        if kind not in _RULE_TYPES:
            continue
        params = item.part("parameters")
        rule: dict[str, Any] = {"type": kind}
        if kind == "pull_request":
            rule["required_approving_review_count"] = params.number(
                "required_approving_review_count"
            )
            rule["require_code_owner_review"] = params.read("require_code_owner_review", bool)
        elif kind == "required_status_checks":
            checks = params.parts("required_status_checks", "a required check")
            rule["contexts"] = [name for check in checks if (name := check.text("context"))]
        rules.append(rule)
    return rules


_SKIP_DIRS = re.compile(
    r"(?:^|/)(?:node_modules|vendor|third[-_]party|site-packages|tests?|testdata|fixtures|examples?"
    r"|dist|build)/",
    re.IGNORECASE,
)
_TEXT_FILE = re.compile(r"(?:\.(?:md|rst|txt|markdown|adoc)|/[A-Z_]+)$|^[A-Z_]+$")
# "CONTRIBUTE.md" is a less common name for the same guide (curl has docs/CONTRIBUTE.md).
_CONTRIBUTING = re.compile(r"^(?:\.github/|docs?/)?contribut(?:ing|e)(?:\.[a-z]+)?$", re.IGNORECASE)
_AGENTS = re.compile(
    r"^(?:\.github/)?(?:agents|claude|gemini)\.md$|^\.github/copilot-instructions\.md$",
    re.IGNORECASE,
)
_PR_TEMPLATE = re.compile(
    r"^(?:\.github/|docs?/)?pull_request_template(?:\.md|\.txt)?$"
    r"|^(?:\.github/|docs?/)?pull_request_template/[^/]+\.md$",
    re.IGNORECASE,
)
_DCO_FILE = re.compile(r"^(?:\.github/)?dco(?:\.txt|\.md|\.yml|\.yaml)?$", re.IGNORECASE)
_CLA_FILE = re.compile(
    r"^(?:\.github/)?(?:\.clabot|i?cla(?:\.md|\.txt|\.rst)?|contributor[-_]license[-_]agreement"
    r"(?:\.md|\.txt)?)$",
    re.IGNORECASE,
)
_SIGNING_WORKFLOW = re.compile(
    r"^\.github/workflows/[^/]*(?:cla|dco|sign-?off|contributor)[^/]*\.ya?ml$", re.IGNORECASE
)

KIND_DCO_FILE = "dco_file"
KIND_CLA_FILE = "cla_file"
KIND_WORKFLOW = "workflow"


def classify_path(path: str) -> str | None:
    """Which kind of evidence a repository path can hold, or None when it is not read."""
    if _CONTRIBUTING.match(path):
        return policy.KIND_CONTRIBUTING
    if _AGENTS.match(path):
        return policy.KIND_AGENTS
    if _PR_TEMPLATE.match(path):
        return policy.KIND_PR_TEMPLATE
    if _DCO_FILE.match(path):
        return KIND_DCO_FILE
    if _CLA_FILE.match(path):
        return KIND_CLA_FILE
    if _SIGNING_WORKFLOW.match(path):
        return KIND_WORKFLOW
    if (
        path.count("/") <= 3
        and _TEXT_FILE.search(path)
        and not _SKIP_DIRS.search(path)
        and policy.is_dedicated_policy_path(path)
    ):
        return policy.KIND_AI_POLICY
    return None


def slim_tree(data: Any) -> dict[str, Any]:
    tree = _Object(data, "the file list")
    files = [
        (entry.text("path", needed=True), entry.number("size"))
        for entry in tree.parts("tree", "a file", needed=True)
        if entry.text("type") == "blob"
    ]
    return {
        "sha": tree.text("sha"),
        "truncated": tree.flag("truncated"),
        "files": len(files),
        "candidates": [
            {"path": path, "kind": kind, "size": size}
            for path, size in files
            if (kind := classify_path(path)) is not None
        ],
    }


def slim_runs(data: Any) -> dict[str, Any]:
    answer = _Object(data, "the list of workflow runs")
    return {
        "total_count": answer.number("total_count"),
        "runs": [
            {
                "id": run.number("id"),
                "name": run.text("name"),
                "event": run.text("event"),
                "status": run.text("status"),
                "conclusion": run.text("conclusion"),
                "created_at": run.time("created_at"),
                "actor": run.part("actor").text("login"),
                "head_sha": run.text("head_sha"),
                "head_repository": run.part("head_repository").text("full_name"),
                "html_url": run.text("html_url"),
            }
            for run in answer.parts("workflow_runs", "a workflow run", needed=True)
        ],
    }


def slim_check_runs(data: Any) -> dict[str, Any]:
    answer = _Object(data, "the list of checks")
    return {
        "total_count": answer.number("total_count"),
        "check_runs": [
            {
                "name": check.text("name"),
                "app": check.part("app").text("slug"),
                "conclusion": check.text("conclusion"),
                "html_url": check.text("html_url"),
            }
            for check in answer.parts("check_runs", "a check", needed=True)
        ],
    }


def slim_status(data: Any) -> dict[str, Any]:
    answer = _Object(data, "the commit status")
    return {
        "state": answer.text("state"),
        "total_count": answer.number("total_count"),
        "statuses": [
            {
                "context": status.text("context"),
                "state": status.text("state"),
                "description": status.text("description"),
                "target_url": status.text("target_url"),
            }
            for status in answer.parts("statuses", "a commit status", needed=True)
        ],
    }


def slim_search_count(data: Any) -> dict[str, Any]:
    answer = _Object(data, "the search result")
    return {
        "total_count": answer.number("total_count"),
        "incomplete_results": answer.read("incomplete_results", bool),
    }


_SLIMMERS: tuple[tuple[re.Pattern[str], Callable[[Any], Any]], ...] = (
    (re.compile(r"/repos/[^/]+/[^/]+$"), slim_repo),
    (re.compile(r"/(?:repos/[^/]+/[^/]+|repositories/\d+)/pulls$"), slim_pulls),
    (re.compile(r"/issues/\d+/timeline$"), slim_timeline),
    (re.compile(r"/rules/branches/.+$"), slim_rules),
    (re.compile(r"/repos/[^/]+/[^/]+/branches/.+$"), slim_branch),
    (re.compile(r"/git/trees/[^/]+$"), slim_tree),
    (re.compile(r"/actions/runs$"), slim_runs),
    (re.compile(r"/commits/[^/]+/check-runs$"), slim_check_runs),
    (re.compile(r"/commits/[^/]+/status$"), slim_status),
    (re.compile(r"/search/issues$"), slim_search_count),
)


def slimmer_for(url: str) -> Callable[[Any], Any] | None:
    """The slimmer that applies to an API URL. Used when importing recorded responses."""
    path = url.split("?", 1)[0]
    for pattern, slimmer in _SLIMMERS:
        if pattern.search(path):
            return slimmer
    return None


# ------------------------------------------------------------------- records


def pull_from_json(data: Any) -> PullRequest:
    """A pull request in the form that slim_pull stores."""
    pull = _Object(data, "a pull request")
    user, head = pull.part("user"), pull.part("head")

    def when(key: str) -> datetime | None:
        value = pull.time(key)
        return parse_time(value) if value else None

    return PullRequest(
        number=pull.number("number", needed=True),
        title=pull.text("title") or "",
        url=pull.text("html_url") or "",
        author=user.text("login"),
        author_type=user.text("type"),
        association=pull.text("author_association") or "NONE",
        created_at=parse_time(pull.time("created_at", needed=True)),
        closed_at=when("closed_at"),
        merged_at=when("merged_at"),
        draft=pull.flag("draft"),
        head_sha=head.text("sha"),
        head_repo=head.text("repo"),
        base_ref=pull.part("base").text("ref"),
    )


@dataclass
class SourceFile:
    path: str
    kind: str
    text: str
    url: str  # link to the file, without a line anchor
    scope: str = "repo"  # "repo", or "owner" for the owner's .github repository


@dataclass
class Options:
    since: datetime
    until: datetime
    sample: int | None = 40  # outside pull requests to inspect; None means all
    inside_sample: int | None = 0  # maintainer pull requests to inspect
    extra_bots: tuple[str, ...] = ()


@dataclass
class RepoData:
    owner: str
    name: str
    repo: dict[str, Any]
    options: Options
    pulls: list[PullRequest] = field(default_factory=list)
    timelines: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    partial: set[int] = field(default_factory=set)  # timelines that go on after the part read
    no_timeline: set[int] = field(default_factory=set)  # chosen, and GitHub answered 404
    wanted: dict[str, int] = field(default_factory=dict)  # group -> PRs that could be inspected
    stopped_by: str | None = None  # "rate_limit" or "offline" when reading had to stop early
    branch: dict[str, Any] | None = None
    rules: list[dict[str, Any]] | None = None
    tree: dict[str, Any] | None = None
    files: list[SourceFile] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)  # files over one of the two limits below
    runs: dict[str, Any] | None = None
    checks: dict[str, Any] | None = None
    unavailable: dict[str, str] = field(default_factory=dict)

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    def not_read(self, source: str, reason: str) -> None:
        """Note why a source, or a part of it, is missing from the report."""
        said = self.unavailable.get(source)
        if said is None:
            self.unavailable[source] = reason
        elif reason not in said.split("; "):
            self.unavailable[source] = f"{said}; {reason}"


class ListingIncomplete(GitHubError):
    """The pull request list could not be read to the start of the window."""

    def __init__(self, pages_read: int, cause: RateLimited):
        super().__init__(str(cause))
        self.pages_read = pages_read
        self.cause = cause


class ListingTooLarge(GitHubError):
    """Without a token, the window holds more pull requests than the rate limit allows."""

    def __init__(self, estimated: int, pages: int, remaining: int | None):
        super().__init__(
            f"about {estimated} pull requests in the window need {pages} requests to list"
        )
        self.estimated = estimated
        self.pages = pages
        self.remaining = remaining


# ------------------------------------------------------------------ fetching


def _quiet(_message: str) -> None:
    return None


def fetch_repo(gh: GitHub, owner: str, name: str) -> dict[str, Any]:
    return gh.get(f"/repos/{owner}/{name}", slim=slim_repo).data


def estimate_pull_count(gh: GitHub, full_name: str, since: datetime) -> int | None:
    """Ask the search API how many pull requests the window holds.

    Search has its own rate limit, so this does not use up core requests.
    Returns None when the estimate is not available.
    """
    query = f"repo:{full_name} is:pr created:>={since.strftime('%Y-%m-%d')}"
    try:
        found = gh.get("/search/issues", {"q": query, "per_page": 1}, slim=slim_search_count)
    except GitHubError:
        return None
    count = (found.data or {}).get("total_count")
    return count if isinstance(count, int) else None


# The most that GitHub sends in one answer.
_PER_PAGE = 100
_LIST_PARAMS = {"state": "all", "sort": "created", "direction": "desc", "per_page": _PER_PAGE}
# API requests one report makes besides the pull request list and the timelines.
_GATE_REQUESTS = 7
# A long thread is read up to this many pages. The report counts the threads that go on.
_TIMELINE_PAGES = 5
TIMELINE_EVENTS = _TIMELINE_PAGES * _PER_PAGE


def fetch_pulls(
    gh: GitHub, full_name: str, since: datetime, until: datetime, progress: Progress = _quiet
) -> list[PullRequest]:
    """Every pull request created in the window, newest first.

    There is no limit on the number of pages: the shares in a report are over the
    whole window, and a part of the list would hold the newest pull requests only.
    """
    params = dict(_LIST_PARAMS)
    pulls: dict[int, PullRequest] = {}
    pages = 0
    try:
        for page in gh.paginate(f"/repos/{full_name}/pulls", params, slim=slim_pulls):
            pages += 1
            progress(f"listing pull requests, page {pages}")
            items = page.data or []
            for item in items:
                pr = pull_from_json(item)
                if since <= pr.created_at < until:
                    pulls[pr.number] = pr
            if not items or parse_time(items[-1]["created_at"]) < since:
                break
    except RateLimited as err:
        raise ListingIncomplete(pages, err) from err
    return sorted(pulls.values(), key=lambda pr: pr.created_at, reverse=True)


_SETTLED_AFTER = timedelta(days=2)


def _timeline_cache_rule(
    pr: PullRequest, now: datetime
) -> tuple[timedelta | None, datetime | None]:
    """How long a cached timeline may be used: ``(max_age, fetched_after)`` for the client.

    A pull request that was closed more than two days ago rarely changes, so its
    timeline is kept long. That holds only for a copy that was fetched after
    those two days. A copy from the time the pull request was still open, or had
    just been closed, misses the answer and the close, and keeps the usual lifetime.
    """
    if pr.closed_at is None or now - pr.closed_at <= _SETTLED_AFTER:
        return None, None
    return LONG_MAX_AGE, pr.closed_at + _SETTLED_AFTER


def fetch_timeline(
    gh: GitHub,
    full_name: str,
    pr: PullRequest,
    now: datetime,
    extra_bots: Iterable[str] = (),
) -> tuple[list[dict[str, Any]], bool]:
    """Comments, reviews and close events of one pull request, and whether more follow.

    Long threads span several pages. The first response is at the start, so
    later pages are read only while no person has responded yet, and at most
    ``_TIMELINE_PAGES`` in all. The second value is True when the thread goes on
    after the part that was read.
    """
    events: list[dict[str, Any]] = []
    more = False
    path = f"/repos/{full_name}/issues/{pr.number}/timeline"
    max_age, fetched_after = _timeline_cache_rule(pr, now)
    pages = gh.paginate(
        path,
        {"per_page": _PER_PAGE},
        slim=slim_timeline,
        max_age=max_age,
        fetched_after=fetched_after,
        max_pages=_TIMELINE_PAGES,
    )
    for page in pages:
        events.extend(page.data or [])
        more = page.next_url is not None
        if detail_from_timeline(pr, events, extra_bots).human_feedback:
            break
    return events, more


_OWNER_FALLBACKS = (
    ("CONTRIBUTING.md", policy.KIND_CONTRIBUTING),
    (".github/CONTRIBUTING.md", policy.KIND_CONTRIBUTING),
    ("docs/CONTRIBUTING.md", policy.KIND_CONTRIBUTING),
    (".github/PULL_REQUEST_TEMPLATE.md", policy.KIND_PR_TEMPLATE),
    (".github/pull_request_template.md", policy.KIND_PR_TEMPLATE),
    # GitHub also takes a template file with no extension.
    (".github/PULL_REQUEST_TEMPLATE", policy.KIND_PR_TEMPLATE),
    (".github/pull_request_template", policy.KIND_PR_TEMPLATE),
    ("AI_POLICY.md", policy.KIND_AI_POLICY),
    (".github/AI_POLICY.md", policy.KIND_AI_POLICY),
)
_MAX_FILE_BYTES = 400_000
_MAX_FILES = 16


def _read_file(gh: GitHub, data: RepoData, repo: str, ref: str, path: str) -> str | None:
    """One file from the raw file host, or None when it is absent.

    In offline mode a file that is not in the cache is noted and skipped, so a
    cache written before a version that reads one more place still gives the
    files it has.
    """
    try:
        return gh.raw_file(data.owner, repo, ref, path)
    except OfflineMiss:
        data.not_read("files", "not in the cache")
        return None


def fetch_files(gh: GitHub, data: RepoData, progress: Progress = _quiet) -> None:
    """Read the files that can hold contribution rules, at the commit that was listed."""
    sha = (data.branch or {}).get("sha")
    # A cached file list was classified when it was fetched. Classifying again
    # keeps an older cache in step with the current rules.
    candidates = [
        {**c, "kind": kind}
        for c in (data.tree or {}).get("candidates") or []
        if (kind := classify_path(c["path"])) is not None
    ]
    kinds_present = {c["kind"] for c in candidates}
    if sha:
        ordered = sorted(candidates, key=lambda c: (c["path"].count("/"), c["path"]))
        for candidate in ordered[:_MAX_FILES]:
            if (candidate.get("size") or 0) > _MAX_FILE_BYTES:
                data.left_out.append(candidate["path"])
                size = f"{_MAX_FILE_BYTES // 1000} KB"
                data.not_read("files", f"{candidate['path']} is above {size}")
                continue
            progress(f"reading {candidate['path']}")
            text = _read_file(gh, data, data.name, sha, candidate["path"])
            if text is None:
                continue
            url = f"https://github.com/{data.full_name}/blob/{sha}/{candidate['path']}"
            data.files.append(SourceFile(candidate["path"], candidate["kind"], text, url))
        if more := [candidate["path"] for candidate in ordered[_MAX_FILES:]]:
            data.left_out.extend(more)
            data.not_read("files", f"{len(more)} past the first {_MAX_FILES}")
    # GitHub falls back to the owner's ".github" repository for a missing
    # CONTRIBUTING file or pull request template. A pull request template there
    # is replaced by the repository's own. A CONTRIBUTING file or an AI policy
    # there is written for every repository of the owner, so it is always read.
    if data.name.lower() == ".github":
        return
    for path, kind in _OWNER_FALLBACKS:
        if kind == policy.KIND_PR_TEMPLATE and kind in kinds_present:
            continue
        if any(f.scope == "owner" and f.kind == kind for f in data.files):
            continue
        text = _read_file(gh, data, ".github", "HEAD", path)
        if text is None:
            continue
        url = f"https://github.com/{data.owner}/.github/blob/HEAD/{path}"
        data.files.append(SourceFile(path, kind, text, url, scope="owner"))


def _pick_checked_pull(
    pulls: Iterable[PullRequest], extra_bots: tuple[str, ...]
) -> PullRequest | None:
    """The newest outside pull request that was merged, else closed, else any."""
    outside = [p for p in pulls if group_of(p, extra_bots) == OUTSIDE and p.head_sha]
    for state in ("merged", "closed", "open"):
        for pr in outside:
            if pr.state == state:
                return pr
    return None


def fetch_gate_sources(gh: GitHub, data: RepoData, progress: Progress = _quiet) -> None:
    """Branch rules, the file list, workflow runs awaiting approval and one pull request's checks.

    Each source is optional. When one cannot be read, its name and the reason
    go to ``data.unavailable`` and the report says so.
    """
    full_name = data.full_name
    branch_name = quote(data.repo.get("default_branch") or "", safe="/")

    def attempt(label: str, call: Callable[[], Any]) -> Any:
        try:
            return call()
        except RateLimited:
            data.not_read(label, "rate limit reached")
            data.stopped_by = "rate_limit"
        except OfflineMiss:
            data.not_read(label, "not in the cache")
        except UnexpectedAnswer:
            data.not_read(label, "GitHub sent an unexpected answer")
        except GitHubError as err:
            data.not_read(label, f"HTTP {err.status}" if err.status else str(err))
        return None

    def listed(label: str, answer: Any, key: str) -> list[dict[str, Any]]:
        """One page of a list, with a note when GitHub has more than it sent."""
        body = (answer.data if answer else None) or {}
        items = body.get(key) or []
        if (body.get("total_count") or 0) > len(items) >= _PER_PAGE:
            data.not_read(label, f"all after the first {len(items)} of {body['total_count']:,}")
        return items

    if branch_name:
        progress("reading branch rules")
        branch = attempt(
            "branch",
            lambda: gh.get(
                f"/repos/{full_name}/branches/{branch_name}", slim=slim_branch, allow_404=True
            ),
        )
        data.branch = branch.data if branch else None
        rules = attempt(
            "branch rules",
            lambda: gh.get(
                f"/repos/{full_name}/rules/branches/{branch_name}", slim=slim_rules, allow_404=True
            ),
        )
        data.rules = rules.data if rules else None
    sha = (data.branch or {}).get("sha")
    if sha:
        progress("reading the file list")
        tree = attempt(
            "file list",
            lambda: gh.get(
                f"/repos/{full_name}/git/trees/{sha}",
                {"recursive": 1},
                slim=slim_tree,
                max_age=LONG_MAX_AGE,
                allow_404=True,
            ),
        )
        data.tree = tree.data if tree else None
    elif "branch" not in data.unavailable:
        data.not_read("file list", "the default branch has no commit")
    attempt("files", lambda: fetch_files(gh, data, progress))

    progress("reading workflow runs that wait for approval")
    runs = attempt(
        "workflow runs",
        lambda: gh.get(
            f"/repos/{full_name}/actions/runs",
            {
                "status": "action_required",
                "created": f">={data.options.since.strftime('%Y-%m-%d')}",
                "per_page": _PER_PAGE,
            },
            slim=slim_runs,
            allow_404=True,
        ),
    )
    data.runs = runs.data if runs else None

    checked = _pick_checked_pull(data.pulls, data.options.extra_bots)
    if checked is not None:
        progress(f"reading the checks of pull request #{checked.number}")
        check_runs = attempt(
            "check runs",
            lambda: gh.get(
                f"/repos/{full_name}/commits/{checked.head_sha}/check-runs",
                {"per_page": _PER_PAGE},
                slim=slim_check_runs,
                max_age=LONG_MAX_AGE,
                allow_404=True,
            ),
        )
        statuses = attempt(
            "commit statuses",
            lambda: gh.get(
                f"/repos/{full_name}/commits/{checked.head_sha}/status",
                {"per_page": _PER_PAGE},
                slim=slim_status,
                max_age=LONG_MAX_AGE,
                allow_404=True,
            ),
        )
        data.checks = {
            "number": checked.number,
            "url": checked.url,
            "sha": checked.head_sha,
            "check_runs": listed("check runs", check_runs, "check_runs"),
            "statuses": listed("commit statuses", statuses, "statuses"),
        }


def fetch_details(gh: GitHub, data: RepoData, now: datetime, progress: Progress = _quiet) -> None:
    """Read timelines in sample order, outside contributors first, until a cap or the rate limit."""
    options = data.options
    by_number = {pr.number: pr for pr in data.pulls}
    plan = ((OUTSIDE, options.sample), (INSIDE, options.inside_sample))
    for group, cap in plan:
        numbers = [pr.number for pr in data.pulls if group_of(pr, options.extra_bots) == group]
        data.wanted[group] = len(numbers)
        order = sample_order(numbers)
        if cap is not None:
            order = order[: max(0, cap)]
        for index, number in enumerate(order, start=1):
            if data.stopped_by:
                return
            progress(f"reading {group} pull request {index} of {len(order)}")
            try:
                events, more = fetch_timeline(
                    gh, data.full_name, by_number[number], now, options.extra_bots
                )
                data.timelines[number] = events
                if more:
                    data.partial.add(number)
            except RateLimited:
                data.stopped_by = "rate_limit"
                return
            except OfflineMiss:
                data.stopped_by = "offline"
                return
            except NotFound:
                # GitHub lists the pull request and has no timeline for it, for
                # example after its author's account was removed.
                data.no_timeline.add(number)


def collect(
    gh: GitHub,
    owner: str,
    name: str,
    options: Options,
    now: datetime,
    progress: Progress = _quiet,
) -> RepoData:
    """Everything one report needs. Raises when the pull request list cannot be completed."""
    progress(f"reading {owner}/{name}")
    repo = fetch_repo(gh, owner, name)
    canonical = repo.get("full_name") or f"{owner}/{name}"
    owner, name = canonical.split("/", 1)
    data = RepoData(owner=owner, name=name, repo=repo, options=options)

    listed_before = gh.is_cached(f"/repos/{data.full_name}/pulls", _LIST_PARAMS)
    if not gh.authenticated and not gh.offline and not listed_before:
        _refuse_oversized_listing(gh, data)
    data.pulls = fetch_pulls(gh, data.full_name, options.since, options.until, progress)
    fetch_gate_sources(gh, data, progress)
    if data.stopped_by is None:
        fetch_details(gh, data, now, progress)
    else:
        for group in (OUTSIDE, INSIDE):
            data.wanted[group] = sum(
                1 for pr in data.pulls if group_of(pr, options.extra_bots) == group
            )
    return data


def _refuse_oversized_listing(gh: GitHub, data: RepoData) -> None:
    """Without a token, stop before spending the whole rate limit on a list that cannot finish."""
    estimated = estimate_pull_count(gh, data.full_name, data.options.since)
    if estimated is None or estimated <= 300:
        return
    pages = -(-estimated // 100)
    remaining = gh.remaining()
    if remaining is None:
        remaining = gh.check_rate_limit()
    if remaining is not None and pages + _GATE_REQUESTS > remaining:
        raise ListingTooLarge(estimated, pages, remaining)


def describe_window(options: Options) -> dict[str, Any]:
    days = (options.until - options.since).total_seconds() / 86400.0
    return {
        "since": format_time(options.since),
        "until": format_time(options.until),
        "days": round(days, 1),
    }
